from ingestion.ingest_docs import load_documents
from rag.vector_store import create_vector_store
from rag.rag_pipeline import RAGPipeline
from evaluation.dataset_builder import build_dataset
from evaluation.evaluate_ragas import evaluate_rag
import time

questions = [
    {
        "question": "What is Retrieval Augmented Generation?",
        "ground_truth": "Retrieval Augmented Generation combines information retrieval with language models to answer questions using external documents."
    },
    {
        "question": "Why does RAG reduce hallucinations?",
        "ground_truth": "RAG reduces hallucinations because the language model uses retrieved documents as evidence when generating answers."
    },
    # {
    #     "question": "What are embeddings used for?",
    #     "ground_truth": "Embeddings convert text into numerical vectors that represent semantic meaning and enable similarity search."
    # },
    # {
    #     "question": "What architecture do modern LLMs use?",
    #     "ground_truth": "Modern large language models are based on the transformer architecture introduced in the Attention Is All You Need paper."
    # }
]


def main():

    print("Loading documents...")
    docs = load_documents()

    print("Creating vector store...")
    # create_vector_store(docs)
    import os
    from config import Config

    if not os.path.exists(Config.VECTOR_DB_PATH):
        create_vector_store(docs)

    rag = RAGPipeline()

    # print("Waiting 60 seconds to avoid rate limits...")
    # time.sleep(60)  # Initial wait to clear any previous rate limits

    results = []

    for i, q in enumerate(questions):
        if i > 0:
            print(f"Waiting 15 seconds before next question...")
            time.sleep(15)  # Wait 15 seconds between requests (safer than 8/min limit)

        print(f"Processing question {i+1}/{len(questions)}: {q['question']}")
        result = rag.run(q["question"])

        result["ground_truth"] = q["ground_truth"]

        results.append(result)

    dataset = build_dataset(results)

    print("Running RAGAS evaluation...")
    score = evaluate_rag(dataset)

    print(score)


if __name__ == "__main__":
    main()