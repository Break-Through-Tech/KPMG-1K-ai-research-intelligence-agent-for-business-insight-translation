# Business Insight Intelligence Agent: AI Research in an Instant

### 👥 **Team Members**

**Example:**

| Name             | GitHub Handle | Contribution                                                             |
|------------------|-----------------|---------------------------------------------------------------------------------------------------------------------------------------------|
| Anya Vasetskaya  | [@AnyaVasetskaya](https://github.com/AnyaVasetskaya) | Retrieval-Augmented Generation (RAG) architecture, baseline prototyping, research retrieval through arXiv API, chunk retrieval pipeline improvements, and summarization integration                   |
| Eiman Sherzada   | [@chimaevv](https://github.com/chimaevv)       | Research data assessment and preparation; end-to-end retrieval and summarisation workflow development and testing                           |
| Fidel Torres     | [@Ochoa667](https://github.com/Ochoa667)       | Research text extraction and preprocessing; prompt engineering for accessible, business-oriented insights                                   |
| Janhavi Beley    | [@JanhaviBeley](https://github.com/JanhaviBeley)   | Retrieval evaluation, benchmark design, assessment of relevance, accuracy and completeness, and documentation of improvement opportunities. |

---

## 🎯 **Project Highlights**

- Achieved a working chatbot that outputs accurate responses to user queries, demonstrating its value for providing relevant information for client conversations in KPMG.
- Developed a RAG-based workflow to retrieve relevant AI research from arXiv in response to natural-language questions.
- Used a large language model to turn complex academic findings into concise, business-relevant explanations.
- Preserved paper metadata and provide citations so users can verify claims against original sources.
- Assessed retrieval relevance, citation correctness, summary fidelity and stakeholder usefulness.
- Treated generated insights as a research support rather than a replacement for professional judgement.

---

## 👩🏽‍💻 **Setup and Installation**

### Requirements:

Python 3.10 or newer (developed on 3.13) and a free Groq API key.

### 1. Clone the repository

```bash
git clone <repo-url>
cd KPMG-1K-ai-research-intelligence-agent-for-business-insight-translation

python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Add your API key

```bash
cp .env.example .env
```
Open .env and paste your Groq key after GROQ_API_KEY= with no quotes (i.e. just the key).

### 3. Build the research library

```bash
python -m src.ingest
```
This downloads the 500 most recent arXiv cs.AI papers, extracts and cleans the text, splits it into passages, and builds the search index. It may take 30–40 minutes, as arXiv asks for a 3-second pause between requests.

### 4. Start the assistant

```bash
uvicorn src.api:app --port 8000
```
Wait for this line before opening anything, as the first ~15 seconds load the models and keyword index:
```bash
INFO:     Uvicorn running on http://127.0.0.1:8000 (Press CTRL+C to quit)
```


---

## 🏗️ **Project Overview**

**Describe:**

This project is being developed through the **Break Through Tech AI Studio**, in collaboration with **KPMG**, a global professional services organisation. It addresses the challenge of keeping pace with a growing volume of AI research and understanding its relevance to real-world business decisions.

Academic papers often contain valuable advances, but translating technical methods, results and limitations into accessible business implications require substantial time and domain expertise. The proposed agent aims to shorten that process without losing the link to the original evidence.

(Pointers that were originally present in the section to help us write this bit)
- How this project is connected to the Break Through Tech AI Program
- Your AI Studio host company and the project objective and scope
- The real-world significance of the problem and the potential impact of your work

### Proposed workflow

```mermaid
flowchart TD
    A[AI research papers and metadata from arXiv] --> B[Text extraction and preprocessing]
    B --> C[Chunking and metadata preservation]
    C --> D[Embedding and retrieval index]
    Q[Business question] --> E[Relevant research retrieval]
    D --> E
    E --> F[LLM-based summarisation and insight translation]
    F --> G[Business-oriented response with citations]
    G --> H[Evaluation and human review]
```

### Project milestones

| Phase | Target | Focus |
| --- | --- | --- |
| Foundation and baseline RAG | 30 September 2026 | Research exploration, preprocessing, benchmark queries and baseline retrieval. |
| Pipeline development and evaluation | 31 October 2026 | Retrieval and summarisation integration, business-focused prompting and initial quality assessment. |
| Refinement and final delivery | 30 November 2026 | Improve relevance and outputs, develop a lightweight interaction layer, document findings and prepare final presentation. |



---

## 📊 **Data Exploration**


**Primary Source:** [arXiv](https://arxiv.org/), specifically the Artificial Intelligence research category (cs.AI).

### Dataset Overview

The project uses academic AI research papers and their associated metadata to support a Retrieval-Augmented Generation (RAG) system.

- **Research papers:** 499
- **Research passages:** 38,008
- **Original format:** PDF documents and arXiv metadata
- **Processed formats:** JSONL and Parquet
- **Data type:** Unstructured research text and structured metadata
- **Metadata:** Paper titles, authors, arXiv identifiers, and page numbers

### Data Exploration and Preprocessing

- Automated the collection and downloading of AI research papers from arXiv.
- Examined document formats, available metadata, and overall data quality.
- Cleaned extracted text by removing unnecessary symbols and correcting formatting issues.
- Checked for duplicate entries, empty passages, and missing information.
- Divided research papers into 250-word passages with a 40-word overlap to preserve context.
- Generated text embeddings using the BAAI/bge-small-en-v1.5 embedding model.
- Stored processed research in JSONL and Parquet formats and indexed embeddings in ChromaDB for efficient retrieval.

### Key Insights

- Dividing large research papers into smaller passages made the information easier to retrieve.
- Preserving source metadata allowed the system to provide research citations, page numbers, and links to original papers.
- Semantic similarity alone did not always guarantee that retrieved information supported the user's question.
- Combining different retrieval methods and refining prompts helped produce more relevant and structured responses.

### Challenges and Limitations

- Extracting clean text from academic PDFs containing mathematical notation, tables, and complex formatting.
- Distinguishing relevant research evidence from passages that only appeared related to the question.
- Maintaining accurate source references throughout the retrieval and response generation process.
- Ensuring AI-generated business insights were supported by the available research rather than unsupported assumptions.

---

## 🧠 **Model Development**

The proposed approach combines **Retrieval-Augmented Generation (RAG)** with **large language model summarisation**. Rather than asking an LLM to answer solely from its internal knowledge, the system is intended to retrieve relevant source material and use that evidence to construct its response.

### Core components

1. **Ingestion and preprocessing:** Acquire research content, clean extracted text and retain paper metadata.
2. **Document representation:** Divide papers into meaningful chunks and generate embeddings for semantic retrieval.
3. **Research retrieval:** Match natural-language questions to relevant passages and source documents.
4. **Insight generation:** Summarise findings and explain their possible business significance using evidence-grounded prompts.
5. **Citation handling:** Connect claims to identifiable papers or passages.
6. **Evaluation:** Compare outputs with benchmark questions and original research to identify errors, omissions and improvement opportunities.


---

## 📈 **Results & Key Findings**

We evaluated our RAG pipeline to understand how effectively it retrieves relevant AI research and transforms it into reliable, business-focused insights.

### Retrieval Performance

Our evidence-aware ranking refinement improved the ordering of retrieved research passages.

| Evaluation Metric | Original | Refined |
|---|---:|---:|
| Mean nDCG@5 | 0.669 | **0.907** |
| Retrieval relevance | 9/10 | **10/10** |
| Answer correctness | 4/10 | **6/10** |
| Answer completeness | **9/10** | 7/10 |
| Source support | 4/10 | 4/10 |

**Ranking quality improved by 35.6%** in our offline evaluation using preliminary relevance labels. The answer-quality scores come from a separate six-question live assessment.

```mermaid
xychart-beta
    title "Research Ranking Improvement (nDCG@5)"
    x-axis ["Original", "Refined"]
    y-axis "nDCG@5" 0 --> 1
    bar [0.669, 0.907]
```

### Key Findings

- **Better ranking, better evidence prioritisation:** Refinement increased mean nDCG@5 from 0.669 to 0.907 across five evaluation questions.
- **Relevance goes beyond similarity:** Only 8 of 25 initially evaluated passages provided directly useful evidence, highlighting the limitations of semantic matching alone.
- **Improved retrieval does not guarantee better answers:** Correctness improved, but completeness declined, demonstrating the need to evaluate retrieval and generation separately.
- **Source verification matters:** Both versions correctly withheld an unsupported financial-savings figure. However, source-support scores remained unchanged, showing that citations still require careful verification.

### Evaluation Limitations

These results come from small, exploratory evaluations using AI-assisted judgements. The ranking improvement was measured by reranking existing candidate passages rather than retrieving new documents.

For detailed methodology, experiments and evaluation outputs, see our [Evaluation Report](data_processed/rag_final_evaluation/evaluation_report.md) and [Retrieval Refinement Report](KPMG_1K_Refinement/REFINEMENT_REPORT.md).

---

## 🚀 **Next Steps**

While the current prototype successfully retrieves relevant AI research, generates summaries, and provides source-backed business insights, there are still several areas that could be improved with more time and resources.

- **Improve multi-turn conversations:** The current system treats each question as a separate query. A future version could preserve conversation context so users can ask follow-up questions without having to restate the full topic each time.

- **Add user accounts and chat history:** KPMG users could have individual accounts that allow them to save, revisit, and continue previous research conversations and results.

- **Automate data ingestion:** The current prototype works from a fixed set of recently collected arXiv papers stored locally. A production version could use a centralized database and automatically ingest, process, and index newly published research on a regular schedule so the system stays up to date.

- **Improve retrieval for broader questions:** More specific questions generally returned stronger and more focused sources, while broader queries sometimes retrieved less directly relevant results. Additional work on query handling, reranking, and retrieval tuning could improve consistency.

- **Expand evaluation:** The system could be tested on a larger and more diverse benchmark set using retrieval relevance, faithfulness, answer relevance, citation accuracy, and stakeholder feedback to better measure reliability.

- **Expand the research corpus:** Future versions could incorporate additional research repositories or trusted sources beyond arXiv to provide broader coverage and support more comprehensive research synthesis.

- **Continue improving the user experience:** Further testing with KPMG stakeholders could help refine the interface, make citations and source information easier to review, and ensure the final product is useful for non-technical users in real business settings.

---

## 📝 **License**

Specify how your project can be used by others. Choose an appropriate license and link it here (e.g., MIT, Apache 2.0). Make sure your Challenge Advisor approves of the selected license type. 

**Example:**
This project is licensed under the MIT License.

---

## 📄 **References** (Optional but encouraged)

Cite relevant papers, articles, or resources that supported your project.


- [Break Through Tech](https://www.breakthroughtech.org/) — AI Studio programme.
- [KPMG](https://kpmg.com/) — industry challenge host.
- [arXiv](https://arxiv.org/) — research-paper repository.
- [arXiv API documentation](https://info.arxiv.org/help/api/index.html) — programme interface for research metadata and discovery.
- [Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks](https://arxiv.org/abs/2005.11401) — foundational RAG research.
- [Project challenge overview](Challenge-Project-Overview.md) — repository-specific challenge context.

---

## 🙏 **Acknowledgements**

We thank **KPMG** and **Break Through Tech AI Studio** for the opportunity to work on an applied AI research challenge. We are grateful to **Lauren Fang**, our KPMG Challenge Advisor, and **Deanna DiMonte**, our AI Studio Coach, for their guidance and support throughout the project.

*Developed as part of Break Through Tech AI Studio, Fall 2026.*
