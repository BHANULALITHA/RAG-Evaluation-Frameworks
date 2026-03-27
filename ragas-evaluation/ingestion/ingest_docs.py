from langchain_community.document_loaders import (
    DirectoryLoader,
    TextLoader,
    PyPDFLoader
)

from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import Config


def load_documents():

    # Load TXT files
    txt_loader = DirectoryLoader(
        Config.DOCS_PATH,
        glob="**/*.txt",
        loader_cls=TextLoader
    )

    # Load PDF files
    pdf_loader = DirectoryLoader(
        Config.DOCS_PATH,
        glob="**/*.pdf",
        loader_cls=PyPDFLoader
    )

    txt_docs = txt_loader.load()
    pdf_docs = pdf_loader.load()

    docs = txt_docs + pdf_docs

    print(f"Loaded {len(docs)} documents")

    if len(docs) == 0:
        raise ValueError("No documents found in data/documents")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=Config.CHUNK_SIZE,
        chunk_overlap=Config.CHUNK_OVERLAP
    )

    chunks = splitter.split_documents(docs)

    print(f"Created {len(chunks)} chunks")

    return chunks