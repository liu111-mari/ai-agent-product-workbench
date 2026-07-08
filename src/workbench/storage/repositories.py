from __future__ import annotations

import json
import uuid
from pathlib import Path

from workbench.core.models import Artifact, EvaluationScore, RequirementInput, ToolCall
from workbench.storage.database import connect


class WorkbenchRepository:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = db_path

    def save_requirement(self, requirement: RequirementInput) -> str:
        requirement_id = f"req-{uuid.uuid4().hex[:8]}"
        with connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO requirements (id, title, source_type, content) VALUES (?, ?, ?, ?)",
                (requirement_id, requirement.title, requirement.source_type, requirement.content),
            )
        return requirement_id

    def list_requirements(self) -> list[dict[str, str]]:
        with connect(self.db_path) as connection:
            rows = connection.execute("SELECT * FROM requirements ORDER BY created_at DESC").fetchall()
        return [dict(row) for row in rows]

    def save_tool_call(self, workflow_run_id: str, tool_call: ToolCall) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO tool_calls
                (workflow_run_id, tool_name, input_summary, output_summary, status, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    workflow_run_id,
                    tool_call.tool_name,
                    tool_call.input_summary,
                    tool_call.output_summary,
                    tool_call.status,
                    tool_call.created_at.isoformat(),
                ),
            )

    def list_tool_calls(self, workflow_run_id: str) -> list[dict[str, str]]:
        with connect(self.db_path) as connection:
            rows = connection.execute(
                "SELECT * FROM tool_calls WHERE workflow_run_id = ? ORDER BY id",
                (workflow_run_id,),
            ).fetchall()
        return [dict(row) for row in rows]

    def save_artifact(self, workflow_run_id: str, artifact: Artifact) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                "INSERT INTO generated_artifacts (workflow_run_id, kind, title, content) VALUES (?, ?, ?, ?)",
                (workflow_run_id, artifact.kind, artifact.title, artifact.content),
            )

    def save_evaluation_score(self, score: EvaluationScore) -> None:
        with connect(self.db_path) as connection:
            connection.execute(
                """
                INSERT INTO evaluation_scores
                (case_id, workflow_version, requirement_understanding, retrieval_relevance,
                 task_decomposition_quality, risk_identification, test_case_completeness,
                 prd_usefulness, bad_case_labels, notes)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    score.case_id,
                    score.workflow_version,
                    score.requirement_understanding,
                    score.retrieval_relevance,
                    score.task_decomposition_quality,
                    score.risk_identification,
                    score.test_case_completeness,
                    score.prd_usefulness,
                    json.dumps(score.bad_case_labels),
                    score.notes,
                ),
            )
