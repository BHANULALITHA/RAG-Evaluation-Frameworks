# rag/bm25_retriever.py
from rank_bm25 import BM25Okapi


class BM25Retriever:

    def __init__(self, docs):
        self.docs = docs
        self.texts = [doc.page_content for doc in docs]
        self.tokenized = [text.split() for text in self.texts]

        self.bm25 = BM25Okapi(self.tokenized)

    def get_top_k(self, query, k=10):
        tokenized_query = query.split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(self.docs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc for doc, _ in ranked[:k]]