from config import Config
from rag.vector_store import load_vector_store


def get_retriever():

    vector_store = load_vector_store()

    retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={
        "k": 12,
        "fetch_k": 30
    }
)

    return retriever