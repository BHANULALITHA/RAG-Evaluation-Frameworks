import pandas as pd

def build_dataset(results):

    rows = []

    for r in results:

        rows.append({
            "question": r["question"],
            "answer": r["answer"],
            "contexts": r["contexts"],
            "ground_truth": r.get("ground_truth", "")
        })

    return pd.DataFrame(rows)