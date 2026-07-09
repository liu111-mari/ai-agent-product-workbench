from __future__ import annotations

from collections import Counter

from workbench.core.models import EvaluationScore


BAD_CASE_LABELS = [
    "retrieval_miss",
    "wrong_requirement_classification",
    "hallucinated_interface",
    "missing_boundary_case",
    "overly_coarse_task_breakdown",
    "weak_success_metric",
    "unsupported_assumption",
]
BAD_CASE_LABEL_NAMES = {
    "retrieval_miss": "检索遗漏",
    "wrong_requirement_classification": "需求分类错误",
    "hallucinated_interface": "接口幻觉",
    "missing_boundary_case": "遗漏边界场景",
    "overly_coarse_task_breakdown": "任务拆解过粗",
    "weak_success_metric": "成功指标薄弱",
    "unsupported_assumption": "无依据假设",
}


def summarize_scores(scores: list[EvaluationScore]) -> dict[str, object]:
    if not scores:
        return {"case_count": 0, "average_score": 0.0, "bad_case_counts": {}}
    average = round(sum(score.average_score for score in scores) / len(scores), 2)
    bad_cases = Counter(label for score in scores for label in score.bad_case_labels)
    return {
        "case_count": len(scores),
        "average_score": average,
        "bad_case_counts": dict(sorted(bad_cases.items())),
    }
