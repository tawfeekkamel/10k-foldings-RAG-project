"""Agentic evaluation runner for the Financial 10-K Hybrid RAG pipeline."""

import json
import time
from pathlib import Path
import pandas as pd

from backend.rag_pipeline import run_agentic_rag

EVAL_DIR = Path(__file__).resolve().parent
DATASET_PATH = EVAL_DIR / "rag_evaluation_dataset.json"
RESULTS_PATH = EVAL_DIR / "rag_evaluation_results.csv"


def main():
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    df = pd.DataFrame(dataset)
    df["response"] = ""
    df["context"] = ""
    df["tool_calls"] = ""
    df["total_s"] = 0.0

    total = len(df)
    for idx, row in df.iterrows():
        q_id = row["id"]
        question = row["question"]
        print(f"[{idx + 1}/{total}] {q_id} ({row['category_name']}): {question}", flush=True)

        t0 = time.perf_counter()
        try:
            answer, sources, tool_log = run_agentic_rag(
                query=question,
                llm_provider="Google",
                model_name="gemma-4-26b-a4b-it",
                k_semantic=25,
                k_bm25=25,
                top_n=5,
                rrf_k=60,
                use_rerank=True,
                rerank_model="cross-encoder/ms-marco-MiniLM-L-6-v2",
                expand_neighbors=1,
            )
        except Exception as e:
            answer, sources, tool_log = f"[ERROR: {e}]", [], []
        elapsed = time.perf_counter() - t0

        df.at[idx, "response"] = answer
        df.at[idx, "context"] = json.dumps(sources)
        df.at[idx, "tool_calls"] = json.dumps(tool_log)
        df.at[idx, "total_s"] = round(elapsed, 2)

        print(
            f"  -> {elapsed:.2f}s | tools={len(tool_log)} | sources={len(sources)} | len={len(answer)} chars",
            flush=True,
        )
        df.to_csv(RESULTS_PATH, index=False)

    print(f"\nCompleted {total} agentic evaluations. Saved to {RESULTS_PATH}.", flush=True)


if __name__ == "__main__":
    main()
