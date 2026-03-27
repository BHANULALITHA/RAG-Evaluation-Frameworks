import os

structure = {
    "ragas-evaluation": {
        "ingestion": ["ingest_docs.py"],
        "rag": [
            "vector_store.py",
            "retriever.py",
            "rag_pipeline.py"
        ],
        "evaluation": [
            "dataset_builder.py",
            "evaluate_ragas.py"
        ],
        "utils": ["logger.py"],
        "data": {
            "documents": []
        },
        "": [
            "config.py",
            "main.py",
            "requirements.txt",
            ".env"
        ]
    }
}


def create_structure(base_path, tree):

    for name, content in tree.items():

        if name:
            path = os.path.join(base_path, name)
            os.makedirs(path, exist_ok=True)
        else:
            path = base_path

        if isinstance(content, dict):
            create_structure(path, content)

        elif isinstance(content, list):
            for file in content:
                file_path = os.path.join(path, file)
                open(file_path, "w").close()


if __name__ == "__main__":

    create_structure(".", structure)

    print("✔️ Project structure created successfully!")