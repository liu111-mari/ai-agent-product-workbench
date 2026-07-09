from workbench.rag.retriever import LocalTfidfRetriever
from workbench.tools.catalog import WorkbenchTools


def test_tools_search_api_documents_and_return_logged_call():
    retriever = LocalTfidfRetriever(
        [
            {
                "document_id": "doc-api-coupon",
                "title": "Coupon API",
                "doc_type": "api",
                "content": "POST /coupons/validate returns coupon validation errors.",
            }
        ]
    )
    tools = WorkbenchTools(retriever)

    results, call = tools.search_api_documents("coupon validation")

    assert results[0].document_id == "doc-api-coupon"
    assert call.tool_name == "search_api_documents"
    assert call.status == "success"

    test_cases, _ = tools.generate_test_cases(
        "需求整理",
        ["需核对接口错误码"],
    )
    prd, _ = tools.generate_prd_draft(
        "需求材料整理",
        "需求整理",
        "平均处理耗时下降",
    )

    assert "测试用例" in test_cases.title
    assert "正常流程" in test_cases.content
    assert "PRD 草稿" in prd.title
