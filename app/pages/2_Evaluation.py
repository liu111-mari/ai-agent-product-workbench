from __future__ import annotations

import json
from pathlib import Path

import streamlit as st

from workbench.core.models import EvaluationScore
from workbench.evaluation.scoring import (
    BAD_CASE_LABEL_NAMES,
    BAD_CASE_LABELS,
    summarize_scores,
)


ROOT = Path(__file__).resolve().parents[2]
cases = json.loads((ROOT / "data" / "seed" / "evaluation_cases.json").read_text(encoding="utf-8"))

st.set_page_config(page_title="Agent 评测", layout="wide")
st.title("Agent 评测")
case = st.selectbox(
    "评测案例",
    cases,
    format_func=lambda item: item["title"],
)
st.caption(case["expected_focus"])

scores = {
    "requirement_understanding": st.slider("需求理解", 1, 5, 4),
    "retrieval_relevance": st.slider("检索相关性", 1, 5, 4),
    "task_decomposition_quality": st.slider("任务拆解质量", 1, 5, 4),
    "risk_identification": st.slider("风险识别", 1, 5, 4),
    "test_case_completeness": st.slider("测试用例完整性", 1, 5, 4),
    "prd_usefulness": st.slider("PRD 可用性", 1, 5, 4),
}
bad_cases = st.multiselect(
    "Bad Case 标签",
    BAD_CASE_LABELS,
    format_func=lambda label: BAD_CASE_LABEL_NAMES[label],
)
notes = st.text_area(
    "评测备注",
    value="记录下一版本需要完成的一项具体改进。",
)

if st.button("预览评分"):
    score = EvaluationScore(
        case_id=case["case_id"],
        workflow_version="v1",
        bad_case_labels=bad_cases,
        notes=notes,
        **scores,
    )
    st.json(score.model_dump())
    st.json(summarize_scores([score]))
