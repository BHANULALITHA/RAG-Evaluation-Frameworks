import os
from dotenv import load_dotenv

load_dotenv()

class Config:

    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    OPENAI_BASE_URL = os.getenv("OPENAI_BASE_URL")

    EMBEDDING_MODEL = "BAAI/bge-base-en-v1.5"
    GENERATION_MODEL = "liquid/lfm-2.5-1.2b-instruct:free"

    VECTOR_DB_PATH = "vector_store"
    DOCS_PATH = "data/documents"
    CHUNK_SIZE = 180
    CHUNK_OVERLAP = 40

    TOP_K = 8