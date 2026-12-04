"""LLM-as-a-Judge semantic scorer for rag_evaluation_results.csv (RAGAS-style metrics)."""

import json
import os
import re
import time
from pathlib import Path
import pandas as pd
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import SystemMessage, HumanMessage
from tenacity import retry, stop_after_attempt, wait_exponential

from backend.rag_pipeline import extract_text_content

EVAL_DIR = Path(__file__).resolve().parent
RESULTS_PATH = EVAL_DIR / "rag_evaluation_results.csv"
SCORED_PATH = EVAL_DIR / "rag_evaluation_scored.csv"

load_dotenv()

JUDGE_SYSTEM_PROMPT = """You are a strict, objective RAG evaluation judge.
You will be given a question, its category, the ground_truth answer, the retrieved context chunks, and the RAG system's response.

Score the following metrics on a 0.0 to 1.0 scale (use 2 decimal places):
1. context_precision: Fraction of retrieved chunks that are genuinely useful for answering the question, weighted toward relevant chunks appearing first. (For Adversarial unanswerable questions where the answer is not in the filings, return null.)
2. context_recall: Fraction of key facts in ground_truth that are supported by the retrieved context. (For Adversarial unanswerable questions, return null.)
3. faithfulness: Fraction of claims in the response that are strictly supported by the retrieved context (or valid abstention when context lacks the answer). 1.0 means zero hallucinations.
4. answer_relevancy: How directly, clearly, and completely the response addresses the user's question (for Adversarial questions, a clear refusal stating the 2025 10-K does not contain the info scores 1.0).
5. correctness: Semantic agreement between the response and ground_truth (1.0 = fully accurate match, 0.5 = partially right, 0.0 = wrong or missed).

Return ONLY a valid JSON object with keys:
{"context_precision": float|null, "context_recall": float|null, "faithfulness": float, "answer_relevancy": float, "correctness": float, "reason": "one concise sentence"}
"""


@retry(stop=stop_after_attempt(4), wait=wait_exponential(multiplier=1, min=2, max=12), reraise=True)
def judge_row(llm, payload_text: str) -> dict:
    resp = llm.invoke([
        SystemMessage(content=JUDGE_SYSTEM_PROMPT),
        HumanMessage(content=payload_text),
    ])
    raw = extract_text_content(resp.content).strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        raise ValueError(f"Judge did not return JSON: {raw[:200]}")
    return json.loads(match.group(0))


def main():
    g_key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
    llm = ChatGoogleGenerativeAI(
        model="gemma-4-26b-a4b-it",
        google_api_key=g_key,
        temperature=0.0,
    )

    df = pd.read_csv(RESULTS_PATH)
    for col in ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "correctness", "judge_reason"]:
        df[col] = None

    total = len(df)
    for idx, row in df.iterrows():
        q_id = row["id"]
        cat = row["category_name"]
        sources = json.loads(row["context"]) if pd.notna(row["context"]) and str(row["context"]).startswith("[") else []
        ctx_preview = "\n---\n".join(
            f"[Chunk {i+1} | {s.get('company')} | {s.get('context')}]\n{s.get('content', '')[:1200]}"
            for i, s in enumerate(sources)
        ) or "(No chunks retrieved)"

        prompt = (
            f"Category: {cat}\n"
            f"Question: {row['question']}\n\n"
            f"Ground Truth:\n{row['ground_truth']}\n\n"
            f"Retrieved Context:\n{ctx_preview}\n\n"
            f"RAG Response:\n{row['response']}"
        )

        t0 = time.perf_counter()
        try:
            scores = judge_row(llm, prompt)
            df.at[idx, "context_precision"] = scores.get("context_precision")
            df.at[idx, "context_recall"] = scores.get("context_recall")
            df.at[idx, "faithfulness"] = scores.get("faithfulness")
            df.at[idx, "answer_relevancy"] = scores.get("answer_relevancy")
            df.at[idx, "correctness"] = scores.get("correctness")
            df.at[idx, "judge_reason"] = scores.get("reason", "")
            print(
                f"[{idx+1}/{total}] {q_id} ({cat}) | "
                f"CP={scores.get('context_precision')} CR={scores.get('context_recall')} "
                f"F={scores.get('faithfulness')} AR={scores.get('answer_relevancy')} "
                f"Corr={scores.get('correctness')} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )
        except Exception as e:
            df.at[idx, "judge_reason"] = f"ERROR: {e}"
            print(f"[{idx+1}/{total}] {q_id} ERROR: {e}", flush=True)

        df.to_csv(SCORED_PATH, index=False)

    metrics = ["context_precision", "context_recall", "faithfulness", "answer_relevancy", "correctness"]
    for m in metrics:
        df[m] = pd.to_numeric(df[m], errors="coerce")

    print("\n=== OVERALL SEMANTIC RAG METRICS ===")
    for m in metrics:
        print(f"{m:20s}: {df[m].mean():.3f}")

    print("\n=== BY CATEGORY ===")
    print(df.groupby("category_name")[metrics].mean().round(3))
    print(f"\nSaved full scored dataset to {SCORED_PATH}.")


if __name__ == "__main__":
    main()
