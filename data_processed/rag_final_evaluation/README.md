# KPMG-1K RAG evaluation

Retrieval-augmented generation (RAG) finds relevant passages and gives them to the model as context for its answer.

We ran the same six questions with the baseline and refined versions of the research assistant. The refined version scored higher for retrieval relevance and correctness. It scored lower for completeness, and source support stayed the same.

## What’s in this folder

| File | What it contains |
| --- | --- |
| [`questions.csv`](questions.csv) | The six test questions. Five are answerable from research evidence. The sixth asks for a KPMG savings figure that the retrieved passages do not provide. |
| [`human_review.csv`](human_review.csv) | Scores and notes for all 12 live answers, with one row per question and version. An assistant scored the answers against the passages used in each run. |
| [`reference_review.csv`](reference_review.csv) | What a well-supported answer should say for each question, with paper IDs, pages, and notes on which excerpts were checked. |
| [`retrieved_passages.csv`](retrieved_passages.csv) | The 30 passages saved for the earlier retrieval evaluation, five per question. Each row includes the passage text, rank, paper, page, and retrieval score. |
| [`evaluation_report.md`](evaluation_report.md) | The method, findings, and limitations of the earlier evaluation of those 30 saved passages. |
| [`known_paper_hits.csv`](known_paper_hits.csv) | A table for recording whether a known relevant paper appeared in the top five results. It currently contains only the header. |
| [`summary.csv`](summary.csv) | The earlier summary table for review counts and average scores. It still shows zero reviews and blank averages. Use the table below for the live comparison. |

## Live results

Each answer received 0 points if it missed the criterion, 1 if it partly met it, or 2 if it met it. The totals below are out of 10 points across the five answerable questions. Both versions correctly withheld a savings figure on the sixth question.

| Metric | Baseline | Refined |
| --- | ---: | ---: |
| Retrieval relevance | 9/10 | 10/10 |
| Correctness | 4/10 | 6/10 |
| Completeness | 9/10 | 7/10 |
| Source support | 4/10 | 4/10 |

Correctness improved from 4/10 to 6/10 and fell short of the 8/10 target.

The refined version correctly distinguished keyword search from embedding-based search on Q2. On Q5, it retrieved a passage explaining how peer outages reduced recall, but the answer left that finding out and relied on bibliography fragments. These scores describe one run on six questions.
