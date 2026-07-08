from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from workbench.core.models import EvaluationScore
from workbench.evaluation.scoring import BAD_CASE_LABELS, summarize_scores


ROOT = Path(__file__).resolve().parents[2]
cases = json.loads((ROOT / "data" / "seed" / "evaluation_cases.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Evaluation")
case = st.selectbox("Evaluation case", cases, format_func=lambda item: item["title"])
st.caption(case["expected_focus"])

scores = {
    "requirement_understanding": st.slider("Requirement understanding", 1, 5, 4),
    "retrieval_relevance": st.slider("Retrieval relevance", 1, 5, 4),
    "task_decomposition_quality": st.slider("Task decomposition quality", 1, 5, 4),
    "risk_identification": st.slider("Risk identification", 1, 5, 4),
    "test_case_completeness": st.slider("Test-case completeness", 1, 5, 4),
    "prd_usefulness": st.slider("PRD usefulness", 1, 5, 4),
}
bad_cases = st.multiselect("Bad-case labels", BAD_CASE_LABELS)
notes = st.text_area("Evaluation notes", value="Record one concrete improvement for the next workflow version.")

if st.button("Preview score"):
    score = EvaluationScore(
        case_id=case["case_id"],
        workflow_version="v1",
        bad_case_labels=bad_cases,
        notes=notes,
        **scores,
    )
    st.json(score.model_dump())
    st.json(summarize_scores([score]))
