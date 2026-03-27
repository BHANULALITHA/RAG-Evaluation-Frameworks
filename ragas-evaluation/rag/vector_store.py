# from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from config import Config


def create_vector_store(docs):
    """
    Create and save a FAISS vector database
    """

    if len(docs) == 0:
        raise ValueError("No documents provided for indexing")

    embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True}
)

    print("Generating embeddings...")

    vector_store = FAISS.from_documents(docs, embeddings)

    print("Saving FAISS index...")

    vector_store.save_local(Config.VECTOR_DB_PATH)

    return vector_store


def load_vector_store():
    """
    Load existing FAISS vector database
    """

    embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True}
)

    print("Loading FAISS index...")

    return FAISS.load_local(
        Config.VECTOR_DB_PATH,
        embeddings,
        allow_dangerous_deserialization=True
    )