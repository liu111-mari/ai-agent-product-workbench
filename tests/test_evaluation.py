from workbench.core.models import EvaluationScore
from workbench.evaluation.scoring import (
    BAD_CASE_LABEL_NAMES,
    BAD_CASE_LABELS,
    summarize_scores,
)


def test_summarize_scores_returns_average_and_bad_case_counts():
    scores = [
        EvaluationScore(
            case_id="case-001",
            workflow_version="v1",
            requirement_understanding=4,
            retrieval_relevance=3,
            task_decomposition_quality=4,
            risk_identification=3,
            test_case_completeness=4,
            prd_usefulness=4,
            bad_case_labels=["weak_success_metric"],
            notes="Metric needs baseline.",
        ),
        EvaluationScore(
            case_id="case-002",
            workflow_version="v1",
            requirement_understanding=5,
            retrieval_relevance=4,
            task_decomposition_quality=4,
            risk_identification=4,
            test_case_completeness=3,
            prd_usefulness=4,
            bad_case_labels=["missing_boundary_case"],
            notes="Needs more QA detail.",
        ),
    ]

    summary = summarize_scores(scores)

    assert summary["case_count"] == 2
    assert summary["average_score"] == 3.83
    assert summary["bad_case_counts"]["weak_success_metric"] == 1
    assert "hallucinated_interface" in BAD_CASE_LABELS


def test_all_bad_case_labels_have_chinese_names():
    assert set(BAD_CASE_LABEL_NAMES) == set(BAD_CASE_LABELS)
    assert BAD_CASE_LABEL_NAMES["hallucinated_interface"] == "接口幻觉"
