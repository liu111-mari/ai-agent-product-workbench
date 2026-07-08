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
