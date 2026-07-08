from workbench.rag.retriever import LocalTfidfRetriever


def test_retriever_returns_coupon_api_for_checkout_coupon_query():
    documents = [
        {
            "document_id": "doc-api-coupon",
            "title": "Coupon Validation API",
            "doc_type": "api",
            "content": "POST /coupons/validate returns COUPON_EXPIRED and COUPON_LIMIT_REACHED for checkout coupon validation.",
        },
        {
            "document_id": "doc-metric-search",
            "title": "Search Conversion Metrics",
            "doc_type": "metric",
            "content": "Search result click-through rate and search conversion are tracked by query.",
        },
    ]
    retriever = LocalTfidfRetriever(documents)

    results = retriever.search("checkout coupon error", top_k=1)

    assert results[0].document_id == "doc-api-coupon"
    assert results[0].doc_type == "api"
    assert results[0].score > 0
