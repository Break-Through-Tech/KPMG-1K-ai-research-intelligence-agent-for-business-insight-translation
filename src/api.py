"""HTTP interface for the RAG engine.

    .venv/bin/uvicorn src.api:app --reload --port 8000

The engine loads once at startup (~13s), so the first request is not penalised.
The Groq key stays server-side; the browser only ever talks to this API.
"""
import logging  # standard Python logging, so startup/errors print to the terminal
from contextlib import asynccontextmanager  # needed to build the startup/shutdown handler below
from pathlib import Path  # safe way to build file paths instead of gluing strings together

from fastapi import FastAPI, HTTPException  # FastAPI = the web server; HTTPException = send an error code
from fastapi.responses import HTMLResponse  # tells FastAPI to send HTML instead of JSON
from pydantic import BaseModel, Field  # checks incoming/outgoing data has the right shape

from . import rag  # our own library file rag.py, for its settings like VARIANTS and GROQ_MODEL
from .rag import RagEngine  # the class in rag.py that does retrieval + calls Groq

logger = logging.getLogger(__name__)  # one named logger for this file, so messages say where they came from

STATIC_DIR = Path(__file__).resolve().parent / "static"  # folder holding index.html, found relative to this file

engine: RagEngine | None = None  # holds the one loaded engine; starts empty until startup finishes


@asynccontextmanager  # marks the function below as FastAPI's startup/shutdown handler
async def lifespan(_: FastAPI):  # runs once when the server boots and once when it stops
    global engine  # we are assigning to the module-level `engine` above, not making a new local one
    logger.info("Loading RAG engine...")  # tells you loading started, since it takes ~13 seconds
    engine = RagEngine()  # builds the engine from rag.py: loads models, attaches to the index
    logger.info("Engine ready in %ss", engine.load_seconds)  # reports how long loading actually took
    yield  # everything before this runs at startup; the server now handles requests
    engine = None  # runs at shutdown, releasing the engine and its models from memory


app = FastAPI(title="KPMG-1K Research Intelligence Agent", lifespan=lifespan)  # creates the web app and wires in the loader above


class QueryRequest(BaseModel):  # describes the JSON the browser must send to /query
    question: str = Field(min_length=3, max_length=2000)  # rejects empty or absurdly long questions before any work is done
    variant: str = "refined"  # which prompt to use; defaults to the refined one if the browser omits it


class Source(BaseModel):  # describes one cited passage returned to the browser
    label: str  # the citation tag like "S1", which the answer text refers to
    arxiv_id: str  # the paper's arXiv ID, used by index.html to build a clickable link
    title: str  # the paper title, shown under the answer
    page: int | str | None = None  # page number of the passage; optional because some metadata is missing


class QueryResponse(BaseModel):  # describes the full JSON we send back, so the shape stays predictable
    question: str  # echoes the question back, useful for the frontend and for debugging
    variant: str  # echoes which prompt was used, so you can tell the A/B results apart
    answer: str  # the text Groq generated
    sources: list[Source]  # the passages the answer is based on, each shaped like Source above
    stats: dict  # timing and counts (passages, unique papers, seconds)


def _engine() -> RagEngine:  # small helper so every endpoint gets the engine the same safe way
    if engine is None:  # true only if a request arrives during the ~13s startup
        raise HTTPException(status_code=503, detail="Engine is still loading")  # 503 means "try again shortly", not a crash
    return engine  # hand back the loaded engine


@app.get("/health")  # registers this function at GET /health
def health() -> dict:  # diagnostic only; the chat page does not call it. Visit it or curl it to confirm the server is up and see which corpus is loaded
    if engine is None:  # still booting, so there are no numbers to report yet
        return {"status": "loading"}  # means the ~13 second startup has not finished
    manifest = engine.manifest  # the corpus description written by ingest.py (papers, chunks, embed model)
    return {  # everything below is returned as JSON
        "status": "ready",  # the server is accepting questions
        "vectors": engine.vector_count,  # how many embeddings are in the Chroma database
        "chunks": engine.chunk_count,  # how many text chunks the keyword search covers
        "load_seconds": engine.load_seconds,  # how long startup took, handy for spotting slowdowns
        "variants": list(rag.VARIANTS),  # the prompt options, read from rag.py so the list never drifts
        "groq_model": rag.GROQ_MODEL,  # which Groq model is answering, also from rag.py
        "corpus": manifest.__dict__ if manifest else None,  # turns the manifest into plain JSON, or None if missing
    }


@app.post("/query", response_model=QueryResponse)  # registers POST /query and forces the reply to match QueryResponse
def query(request: QueryRequest) -> QueryResponse:  # runs when someone asks a question; `request` is already validated
    if request.variant not in rag.VARIANTS:  # guards against a typo like "refine" reaching the engine
        raise HTTPException(  # stop here and tell the caller what went wrong
            status_code=422,  # 422 means "your input was the problem", not ours
            detail=f"variant must be one of {list(rag.VARIANTS)}",  # names the valid options so the fix is obvious
        )
    try:  # the real work can fail (bad input, Groq outage), so it is wrapped
        result = _engine().answer(request.question, variant=request.variant)  # calls RagEngine.answer in rag.py: retrieve, build prompt, ask Groq
    except ValueError as exc:  # rag.py raises ValueError for things like an empty question
        raise HTTPException(status_code=422, detail=str(exc)) from exc  # report it as a caller mistake, keeping the original error attached
    except Exception as exc:  # anything else, most likely Groq or the network failing
        logger.exception("Query failed")  # writes the full traceback to the terminal so you can debug it
        raise HTTPException(status_code=502, detail=f"Upstream failure: {exc}") from exc  # 502 means an upstream service broke, not your request
    return QueryResponse(**result)  # unpacks the dict from rag.py into the response shape defined above


@app.get("/", response_class=HTMLResponse)  # registers the homepage, sending HTML rather than JSON
def index() -> str:  # serves the chat page; because it comes from this same server, the page's fetch("/query") is a same-origin call
    page = STATIC_DIR / "index.html"  # the chat UI file sitting next to this one in src/static/
    if not page.exists():  # the API still works even if the UI file was deleted
        return "<p>No UI bundled. The API is at <code>/docs</code>.</p>"  # points you to FastAPI's auto-generated docs instead
    return page.read_text(encoding="utf-8")  # reads the file fresh each time, so edits appear on refresh
