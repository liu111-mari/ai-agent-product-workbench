from workbench.core.models import RequirementInput


def test_requirement_input_requires_title_and_content():
    item = RequirementInput(
        title="Checkout conversion feedback",
        source_type="user_feedback",
        content="Users say coupon errors are unclear during checkout.",
    )

    assert item.title == "Checkout conversion feedback"
    assert item.source_type == "user_feedback"
    assert "coupon" in item.content
