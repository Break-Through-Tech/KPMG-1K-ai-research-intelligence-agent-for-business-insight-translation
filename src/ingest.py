"""One-time corpus ingestion: arXiv -> cleaned chunks -> persisted vector index.
Use flag --reindex-only to only rebuild the vector index from existng chunks.
"""
import argparse  # reads command-line flags such as --reindex-only
import io  # wraps downloaded PDF bytes so pypdf can read them without saving a file first
import json  # writes each chunk as one JSON line in chunks.jsonl
import logging  # prints progress, since a full run takes 30+ minutes
import re  # pattern matching used by clean_text to tidy PDF text
import time  # used to pause between arXiv requests
import unicodedata  # normalises odd characters that PDFs produce
from datetime import datetime, timezone  # timestamps the manifest so you know when the corpus was built

import feedparser  # reads arXiv's Atom XML reply and turns it into Python objects
import pandas as pd  # holds pages and chunks as tables, and writes the parquet file
import requests  # downloads arXiv metadata and the PDFs themselves
from pypdf import PdfReader  # pulls text out of each PDF page

from . import rag  # our library file rag.py, used here only for shared settings and Manifest

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")  # show timestamped progress in the terminal
logger = logging.getLogger("ingest")  # a logger named "ingest" so its messages are identifiable

ARXIV_API_URL = "http://export.arxiv.org/api/query"  # the public arXiv search endpoint we fetch paper lists from


def sanitize(text):  # strips characters that would later break JSON or parquet writing
    if not isinstance(text, str):  # some PDF fields come back as None or numbers
        return text  # leave non-text values exactly as they are
    return text.encode("utf-8", errors="ignore").decode("utf-8")  # drop any bytes that are not valid UTF-8


def fetch_metadata(query: str, total: int, batch_size: int = 100) -> list[dict]:  # gets the paper list (titles, authors, PDF links)
    papers: list[dict] = []  # collects every paper found across all batches
    for start in range(0, total, batch_size):  # arXiv caps results per request, so we page through in batches of 100
        response = requests.get(  # ask arXiv for one batch
            ARXIV_API_URL,  # the endpoint defined at the top of this file
            params={  # the search settings sent with the request
                "search_query": query,  # which category to search, e.g. "cat:cs.AI"
                "start": start,  # how far into the result list this batch begins
                "max_results": min(batch_size, total - start),  # never request more than what is left to fetch
                "sortBy": "submittedDate",  # order by submission date
                "sortOrder": "descending",  # newest first, so we get the most recent papers
            },
            timeout=30,  # give up after 30 seconds rather than hanging forever
        )
        response.raise_for_status()  # turn an HTTP error (like 500) into a crash instead of silently continuing
        for entry in feedparser.parse(response.text).entries:  # loop over each paper in arXiv's XML reply
            pdf_url = next(  # find the direct PDF download link among the entry's links
                (l.href for l in entry.links if l.get("title") == "pdf"), None  # arXiv labels that link "pdf"; None if absent
            )
            papers.append(  # record what we need about this paper
                {
                    "arxiv_id": entry.id.split("/abs/")[-1],  # pull the ID (e.g. 2611.07689v1) out of the full URL
                    "title": entry.title.replace("\n", " ").strip(),  # flatten line breaks arXiv puts in long titles
                    "author": "; ".join(a.name for a in entry.authors),  # join all author names into one string
                    "published": entry.published,  # submission date, kept as metadata on every chunk
                    "pdf_url": pdf_url,  # where to download the PDF, or None if there is no PDF
                }
            )
        logger.info("Fetched metadata for %s/%s papers", len(papers), total)  # progress line so you can see it working
        time.sleep(rag.ARXIV_REQUEST_DELAY_SECONDS)  # wait 3s (set in rag.py) to respect arXiv's rate-limit policy
    return papers  # hand the full paper list back to main()


def extract_pages(paper: dict) -> list[dict]:  # downloads one PDF and returns one record per page
    response = requests.get(paper["pdf_url"], timeout=30)  # fetch the PDF bytes
    response.raise_for_status()  # fail loudly if the download did not succeed
    reader = PdfReader(io.BytesIO(response.content))  # open the downloaded bytes as a PDF, with no temp file
    return [  # build one dictionary per page
        {
            "arxiv_id": paper["arxiv_id"],  # repeated on every page so chunks can be traced to their paper
            "title": sanitize(paper["title"]),  # cleaned title, carried through to citations in the UI
            "author": sanitize(paper["author"]),  # cleaned author list
            "published": paper["published"],  # submission date
            "page_number": page_number,  # which page this text came from, needed for citing a page
            "num_pages": len(reader.pages),  # total pages in the paper, useful for quality checks
            "raw_text": sanitize(page.extract_text() or ""),  # the page's text; `or ""` covers pages with no text layer
        }
        for page_number, page in enumerate(reader.pages, start=1)  # walk every page, numbering from 1 like a human would
    ]


def clean_text(text: str) -> str:  # fixes the messy artefacts PDF extraction leaves behind
    if not text or not text.strip():  # page was blank or image-only
        return ""  # nothing worth keeping
    text = unicodedata.normalize("NFKC", text)  # convert lookalike/odd characters into standard ones
    text = re.sub(r"-\s*\n\s*", "", text)  # rejoin words split across lines by a hyphen ("retrie-\nval" -> "retrieval")
    text = re.sub(r"(\w)-\s+(\w)", r"\1-\2", text)  # close up hyphens that gained stray spaces
    text = re.sub(r"\s[\*†‡]\s", " ", text)  # delete floating footnote symbols that add noise
    text = re.sub(r"\n+", " ", text)  # collapse line breaks into spaces so sentences read continuously
    text = re.sub(r"[ \t]+", " ", text)  # squash runs of spaces or tabs into one space
    return text.strip()  # trim leading/trailing whitespace


def chunk_text(  # splits one page of text into overlapping word windows
    text: str,  # the cleaned page text
    chunk_size: int = rag.CHUNK_SIZE_WORDS,  # 250 words per chunk, set in rag.py
    overlap: int = rag.CHUNK_OVERLAP_WORDS,  # 40 shared words between neighbours, also from rag.py
) -> list[str]:
    words = text.split()  # work in words rather than characters, so chunks end sensibly
    if not words:  # nothing on this page
        return []  # produce no chunks
    if len(words) <= chunk_size:  # page is already short enough
        return [text]  # keep it whole instead of splitting it
    step = chunk_size - overlap  # move forward 210 words each time, so 40 words repeat and context is not cut mid-idea
    return [
        " ".join(words[start : start + chunk_size])  # glue this window's words back into a string
        for start in range(0, len(words), step)  # start a new window every `step` words
        if words[start : start + chunk_size]  # skip an empty trailing window at the very end
    ]


def build_chunks(pages: pd.DataFrame) -> pd.DataFrame:  # turns the page table into the final chunk table
    records = []  # collects every chunk from every page
    for row in pages.itertuples(index=False):  # itertuples is much faster than iterating rows normally
        cleaned = clean_text(row.raw_text)  # tidy this page's text first
        for i, chunk in enumerate(chunk_text(cleaned)):  # split it and number the pieces
            records.append(
                {
                    "chunk_id": f"{row.arxiv_id}_p{row.page_number}_c{i}",  # unique ID combining paper, page and chunk number
                    "arxiv_id": row.arxiv_id,  # lets the app say which paper an answer came from
                    "title": row.title,  # shown in the UI's source list
                    "author": row.author,  # kept for completeness
                    "published": row.published,  # kept for completeness
                    "page_number": row.page_number,  # lets a citation point at an exact page
                    "chunk_index": i,  # position of this chunk within its page
                    "text": chunk,  # the actual text that gets embedded and searched
                    "word_count": len(chunk.split()),  # used by validate() to catch empty or oversized chunks
                }
            )
    return pd.DataFrame(records)  # one table holding every chunk in the corpus


def validate(chunks: pd.DataFrame) -> None:  # fails fast if the chunk table is broken, before we spend time embedding
    assert not chunks.empty, "No chunks were produced"  # catches a failed download or extraction run
    assert chunks["chunk_id"].is_unique, "Duplicate chunk IDs"  # duplicates would mean the same text indexed twice
    assert (chunks["word_count"] > 0).all(), "Empty chunks found"  # empty chunks waste index space and return nothing useful
    assert chunks["title"].notna().all(), "Chunks missing title metadata"  # without a title the UI cannot cite the source
    assert chunks["arxiv_id"].notna().all(), "Chunks missing arxiv_id"  # without an ID we cannot link back to the paper
    logger.info("Validation passed for %s chunks", len(chunks))  # confirms the corpus is sound


def save_chunks(chunks: pd.DataFrame) -> None:  # writes the corpus to disk in two formats
    rag.PROCESSED_DIR.mkdir(parents=True, exist_ok=True)  # create data_processed/ if this is a first run
    with open(rag.CHUNKS_JSONL, "w", encoding="utf-8") as handle:  # "w" overwrites, so reruns replace rather than append
        for record in chunks.to_dict(orient="records"):  # one dictionary per chunk
            handle.write(json.dumps(record) + "\n")  # one JSON object per line, easy to read or grep by hand
    chunks.to_parquet(rag.CHUNKS_PARQUET, index=False)  # the compact format rag.py loads at startup for keyword search
    logger.info("Saved chunks to %s", rag.PROCESSED_DIR)  # tells you where the output landed


def build_index(chunks: pd.DataFrame) -> int:
    """Embed chunks into a freshly recreated Chroma collection.

    The collection is dropped first because node IDs are regenerated on every
    run: re-adding to an existing collection accumulates duplicate vectors
    instead of replacing them.
    """
    import chromadb  # the vector database that stores embeddings on disk
    from llama_index.core import Settings, StorageContext, VectorStoreIndex  # glue for building the index
    from llama_index.core.schema import TextNode  # LlamaIndex's unit of text-plus-metadata
    from llama_index.embeddings.huggingface import HuggingFaceEmbedding  # turns text into number vectors locally
    from llama_index.vector_stores.chroma import ChromaVectorStore  # adapter letting LlamaIndex write into Chroma

    Settings.embed_model = HuggingFaceEmbedding(model_name=rag.EMBED_MODEL)  # must match rag.py's model or searches break silently
    Settings.llm = None  # no language model is needed just to embed text, so skip loading one

    client = chromadb.PersistentClient(path=str(rag.CHROMA_DIR))  # opens (or creates) the database folder on disk
    if rag.COLLECTION_NAME in {c.name for c in client.list_collections()}:  # check whether a previous run left a collection behind
        logger.info("Dropping existing collection %r", rag.COLLECTION_NAME)  # say so, since this deletes old vectors
        client.delete_collection(rag.COLLECTION_NAME)  # remove it, which is what prevents duplicate vectors piling up
    collection = client.create_collection(rag.COLLECTION_NAME)  # start from an empty collection every time

    nodes = [  # convert each table row into the object LlamaIndex expects
        TextNode(
            text=row.text,  # the chunk text that will be embedded
            metadata={  # travels with the chunk, so answers can cite it later
                "arxiv_id": row.arxiv_id,  # which paper
                "title": row.title,  # paper title
                "author": row.author,  # authors
                "page_number": row.page_number,  # which page
            },
        )
        for row in chunks.itertuples(index=False)  # fast row-by-row pass over the chunk table
    ]
    VectorStoreIndex(  # this call does the actual embedding and writes it into Chroma
        nodes,  # all ~38,000 chunks
        storage_context=StorageContext.from_defaults(  # tells LlamaIndex where to put the vectors
            vector_store=ChromaVectorStore(chroma_collection=collection)  # the empty collection created above
        ),
        show_progress=True,  # prints a progress bar, as embedding takes several minutes
    )
    logger.info("Indexed %s vectors", collection.count())  # report how many vectors were stored
    return collection.count()  # returned so main() can record it in the manifest


def main() -> None:  # the function that runs when you execute this file
    parser = argparse.ArgumentParser(description=__doc__)  # sets up flag parsing, using this file's docstring as help text
    parser.add_argument("--query", default=rag.ARXIV_QUERY)  # which arXiv category to pull, defaulting to cs.AI from rag.py
    parser.add_argument("--total", type=int, default=rag.ARXIV_TOTAL_RESULTS)  # how many papers to fetch, default 500
    parser.add_argument(
        "--reindex-only",  # flag for rebuilding the index without re-downloading anything
        action="store_true",  # presence of the flag means True; absence means False
        help="Skip the arXiv fetch and rebuild the index from existing chunks.",  # shown by --help
    )
    args = parser.parse_args()  # read what the user actually typed on the command line

    if args.reindex_only:  # the fast path: reuse the corpus already on disk
        if not rag.CHUNKS_PARQUET.exists():  # cannot reindex what was never built
            parser.error(f"{rag.CHUNKS_PARQUET} not found; run a full ingestion first.")  # exit with a clear instruction
        chunks = pd.read_parquet(rag.CHUNKS_PARQUET)  # load the existing chunks, which takes about a second
        logger.info("Reusing %s existing chunks", len(chunks))  # confirm nothing was re-downloaded
    else:  # the slow path: fetch everything from arXiv
        metadata = fetch_metadata(args.query, args.total)  # get the paper list first
        pages: list[dict] = []  # collects page records from every PDF
        for i, paper in enumerate(metadata, start=1):  # download and read one paper at a time
            if not paper["pdf_url"]:  # a few arXiv entries have no PDF link
                continue  # skip them rather than crashing
            try:  # one bad PDF should not end a 30-minute run
                pages.extend(extract_pages(paper))  # add this paper's pages to the pile
            except Exception as exc:  # download failed, or the PDF is corrupt
                logger.warning("Failed to extract %s: %s", paper["arxiv_id"], exc)  # note which paper failed and carry on
            if i % 25 == 0:  # avoid printing on every single paper
                logger.info("Processed %s/%s papers", i, len(metadata))  # periodic progress update
            time.sleep(rag.ARXIV_REQUEST_DELAY_SECONDS)  # pause between downloads to stay within arXiv's policy
        chunks = build_chunks(pd.DataFrame(pages))  # clean and split every page into chunks
        validate(chunks)  # check the result before spending minutes on embedding
        save_chunks(chunks)  # write chunks.jsonl and chunks.parquet

    vectors = build_index(chunks)  # embed the chunks and store them in Chroma
    rag.Manifest(  # record what this corpus is, using the class defined in rag.py
        built_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),  # when it was built, in UTC
        arxiv_query=args.query,  # which category was fetched
        papers=int(chunks["arxiv_id"].nunique()),  # how many distinct papers ended up in the corpus
        chunks=int(len(chunks)),  # how many chunks in total
        embed_model=rag.EMBED_MODEL,  # the critical one: rag.py refuses to query an index built with a different model
        chunk_size_words=rag.CHUNK_SIZE_WORDS,  # the chunk settings used, for reproducibility
        chunk_overlap_words=rag.CHUNK_OVERLAP_WORDS,  # the overlap used
        extra={"vectors": vectors, "reindex_only": args.reindex_only},  # extra detail: vector count and which path was taken
    ).write()  # save it as data_processed/manifest.json
    logger.info("Wrote manifest to %s", rag.MANIFEST_PATH)  # confirm the run finished cleanly


if __name__ == "__main__":  # true only when run directly, not when imported by another file
    main()  # start the ingestion
