from pathlib import Path

from workbench.core.models import RequirementInput, ToolCall
from workbench.storage.database import initialize_database
from workbench.storage.repositories import WorkbenchRepository


def test_repository_persists_requirement_and_tool_call(tmp_path: Path):
    db_path = tmp_path / "workbench.db"
    initialize_database(db_path)
    repo = WorkbenchRepository(db_path)

    requirement_id = repo.save_requirement(
        RequirementInput(
            title="Coupon issue",
            source_type="user_feedback",
            content="Checkout coupon expired copy is unclear.",
        )
    )
    repo.save_tool_call(
        workflow_run_id="run-001",
        tool_call=ToolCall(
            tool_name="search_api_documents",
            input_summary="coupon",
            output_summary="Coupon Validation API",
            status="success",
        ),
    )

    assert requirement_id.startswith("req-")
    assert repo.list_requirements()[0]["title"] == "Coupon issue"
    assert repo.list_tool_calls("run-001")[0]["tool_name"] == "search_api_documents"
