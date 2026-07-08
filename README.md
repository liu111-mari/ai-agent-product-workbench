# AI Agent Product Workbench

A local AI Agent workbench for product requirement analysis and engineering efficiency. It turns user feedback or rough requirement drafts into structured requirement cards, RAG evidence, tool-call traces, product tasks, engineering tasks, QA test cases, PRD drafts, weekly summaries, and evaluation records.

## Why This Project Exists

Generic customer-service RAG demos are too shallow for big-company AI application, AI product, AI Agent, RAG, and evaluation roles. This project focuses on a realistic internal workflow: product requirements move through understanding, retrieval, planning, writing, and evaluation.

## Quick Start

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[dev]"
python scripts/seed_data.py
streamlit run app/Home.py
```

## Architecture

- Requirement analyzer: classifies demand type and extracts role, scenario, pain point, metric, acceptance criteria, and open questions.
- RAG retriever: uses local TF-IDF retrieval over seeded PRD, API, metric, postmortem, and FAQ documents.
- Tool catalog: models search and generation tools as traceable Python functions.
- Workflow: runs router, retriever, planner, writer, and evaluation-ready output stages.
- Evaluation: scores requirement understanding, retrieval relevance, task decomposition, risk identification, test-case completeness, and PRD usefulness.

## Demo Flow

1. Open the Streamlit workbench.
2. Run the seeded coupon checkout feedback example.
3. Inspect the structured requirement card, retrieved evidence, task breakdown, tool-call trace, and generated artifacts.
4. Open the evaluation page and score a seeded case with bad-case labels.
5. Use the reports page for resume bullets and interview narrative.
