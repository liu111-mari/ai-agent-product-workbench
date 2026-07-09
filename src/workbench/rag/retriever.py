from __future__ import annotations

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from workbench.core.models import RetrievedDocument


class LocalTfidfRetriever:
    def __init__(self, documents: list[dict[str, str]]) -> None:
        self.documents = documents
        self.vectorizer = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 4),
            lowercase=True,
        )
        self.matrix = self.vectorizer.fit_transform([doc["content"] for doc in documents])

    def search(self, query: str, top_k: int = 3, doc_type: str | None = None) -> list[RetrievedDocument]:
        query_vector = self.vectorizer.transform([query])
        scores = cosine_similarity(query_vector, self.matrix).flatten()
        ranked_indexes = scores.argsort()[::-1]
        results: list[RetrievedDocument] = []
        for index in ranked_indexes:
            doc = self.documents[int(index)]
            if doc_type is not None and doc["doc_type"] != doc_type:
                continue
            if scores[index] <= 0:
                continue
            results.append(
                RetrievedDocument(
                    document_id=doc["document_id"],
                    title=doc["title"],
                    doc_type=doc["doc_type"],
                    snippet=doc["content"][:240],
                    score=round(float(scores[index]), 4),
                )
            )
            if len(results) >= top_k:
                break
        return results
