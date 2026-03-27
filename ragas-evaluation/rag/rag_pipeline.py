from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from rag.retriever import get_retriever
from config import Config

from sentence_transformers import CrossEncoder
from rank_bm25 import BM25Okapi
import time


class RAGPipeline:

    def __init__(self):

        # Vector retriever (FAISS)
        self.retriever = get_retriever()

        # Load documents from vector store (needed for BM25)
        self.all_docs = self.retriever.vectorstore.docstore._dict.values()
        self.all_docs = list(self.all_docs)

        # Prepare BM25
        self.texts = [doc.page_content for doc in self.all_docs]
        self.tokenized_texts = [text.split() for text in self.texts]
        self.bm25 = BM25Okapi(self.tokenized_texts)

        # Reranker (strong model)
        self.reranker = CrossEncoder("BAAI/bge-reranker-large")

        # LLM
        self.llm = ChatOpenAI(
            model=Config.GENERATION_MODEL,
            temperature=0,
            api_key=Config.OPENAI_API_KEY,
            base_url=Config.OPENAI_BASE_URL
        )

        # Prompt
        self.prompt = PromptTemplate(
            template="""
Use the context to answer the question.

Context:
{context}

Question:
{question}

Answer:
""",
            input_variables=["context", "question"]
        )

    def bm25_retrieve(self, question, k=8):
        tokenized_query = question.split()
        scores = self.bm25.get_scores(tokenized_query)

        ranked = sorted(
            zip(self.all_docs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        return [doc for doc, _ in ranked[:k]]

    def run(self, question):

        # ---- Query for BGE ----
        query = f"""
Represent this sentence for searching relevant passages:
{question}

Also consider related terms and explanations.
"""

        # ---- VECTOR RETRIEVAL ----
        vector_docs = self.retriever.invoke(query)

        # ---- BM25 RETRIEVAL ----
        bm25_docs = self.bm25_retrieve(question, k=8)

        # ---- MERGE + DEDUP ----
        all_docs = list({
            doc.page_content: doc
            for doc in (vector_docs + bm25_docs)
        }.values())

        # ---- RERANK ----
        pairs = [[question, doc.page_content] for doc in all_docs]
        scores = self.reranker.predict(pairs)

        ranked_docs = sorted(
            zip(all_docs, scores),
            key=lambda x: x[1],
            reverse=True
        )

        # ---- SELECT TOP ----
        top_docs = [doc for doc, _ in ranked_docs[:4]]

        # ---- CONTEXT ----
        context = "\n\n".join([d.page_content for d in top_docs])

        prompt = self.prompt.format(
            context=context,
            question=question
        )

        # Retry logic for rate limits
        max_retries = 5
        for attempt in range(max_retries):
            try:
                answer = self.llm.invoke(prompt)
                break
            except Exception as e:
                if "429" in str(e) and attempt < max_retries - 1:
                    wait_time = 15 + (attempt * 10)  # 15s, 25s, 35s, 45s
                    print(f"Rate limited. Waiting {wait_time}s...")
                    time.sleep(wait_time)
                else:
                    raise

        return {
            "question": question,
            "answer": answer.content,
            "contexts": [d.page_content for d in top_docs]
        }