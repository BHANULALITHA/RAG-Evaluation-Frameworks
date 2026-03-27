from ragas import evaluate
from ragas.metrics import (
    faithfulness,
    answer_relevancy,
    context_precision,
    context_recall
)

from datasets import Dataset
from langchain_huggingface import HuggingFaceEmbeddings


def evaluate_rag(dataset_df):

    dataset = Dataset.from_pandas(dataset_df)

    # Use the same embeddings used in your vector DB
    embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-base-en-v1.5",
    encode_kwargs={"normalize_embeddings": True}
)


    metrics = [
        faithfulness,
        answer_relevancy,
        context_precision,
        context_recall
    ]

    result = evaluate(
        dataset=dataset,
        metrics=metrics,
        embeddings=embeddings
    )

    return result