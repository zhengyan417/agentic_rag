import argparse
import json
import itertools
import os
import time
from datetime import datetime
from pathlib import Path

import pandas as pd
from datasets import Dataset

from ragas import evaluate
from ragas.metrics import answer_relevancy, context_precision, faithfulness

from openai import AuthenticationError

from src.agentic_rag import AgenticRAG, bootstrap
from src.data_ingestion import IngestionConfig, ingest, load_bm25, load_children, load_vector_store

PROJECT_ROOT = Path(__file__).resolve().parent
CHECKPOINT_PATH = PROJECT_ROOT / "eval_checkpoint.json"
LOG_PATH = PROJECT_ROOT / "eval_run.log"


def load_checkpoint():
    if CHECKPOINT_PATH.exists():
        try:
            return json.loads(CHECKPOINT_PATH.read_text(encoding="utf-8"))
        except Exception:
            return {}
    return {}


def save_checkpoint(state: dict):
    CHECKPOINT_PATH.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")


def build_agent(base_cfg_path: Path, chunk_size: int, rerank_enabled: bool):
    # Derive a dedicated index dir per chunk size to avoid collisions
    artifacts_dir = PROJECT_ROOT / "artifacts"
    index_dir = artifacts_dir / f"eval_{chunk_size}"

    # Rebuild index if absent
    ingest_cfg = IngestionConfig(
        data_dir=PROJECT_ROOT / "data",
        index_dir=index_dir,
        embedding_model="BAAI/bge-m3",
        parent_chunk_size=chunk_size * 3,
        parent_chunk_overlap=chunk_size // 2,
        child_chunk_size=chunk_size,
        child_chunk_overlap=chunk_size // 4,
    )
    if not (index_dir / "faiss_index").exists():
        ingest(ingest_cfg)

    agent = bootstrap(str(base_cfg_path.resolve()))
    # overwrite stores to the per-run index
    agent.vector_store = load_vector_store(ingest_cfg)
    agent.bm25, agent.cleaned_texts = load_bm25(index_dir)
    agent.children = load_children(index_dir)
    if rerank_enabled:
        # HybridRetriever already uses cross-encoder; nothing to change
        pass
    else:
        # still reuse retriever; disable rerank later via flag
        pass
    return agent


def run_single(agent: AgenticRAG, dataset_path: Path, params: dict, combo_key: str, ckpt: dict):
    with dataset_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    metrics = [context_precision, faithfulness, answer_relevancy]
    per_item = []
    t0 = time.time()

    start_idx = ckpt.get(combo_key, {}).get("next_idx", 0)

    for idx, item in enumerate(data):
        if idx < start_idx:
            continue  # already processed
        q = item["question"]
        start = time.time()
        res = agent.run(
            q,
            use_rewrite=params["query_rewrite"],
            search_mode=params["search_type"],
            enable_rerank=params["rerank_enabled"],
        )
        answer = res["answer"]
        ctxs = [doc.page_content for doc in res["contexts"]]

        ragas_ds = Dataset.from_dict(
            {
                "question": [str(q)],
                "answer": [str(answer)],
                "contexts": [[str(c) for c in ctxs]],
                "ground_truth": [str(item.get("answer", ""))],
            }
        )
        try:
            ragas_scores = evaluate(dataset=ragas_ds, metrics=metrics, raise_exceptions=False)
        except AuthenticationError as e:
            msg = f"Auth error while scoring idx={idx}: {e}"
            print(msg)
            LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
            with LOG_PATH.open("a", encoding="utf-8") as lf:
                lf.write(msg + "\n")
            # abort this combo early
            return {"context_precision": 0, "faithfulness": 0, "answer_relevancy": 0}, time.time() - t0
        elapsed = time.time() - start

        record = {
            "idx": idx,
            "question": q,
            "scores": ragas_scores,
            "latency": elapsed,
            "params": params,
        }
        per_item.append(record)

        line = f"{datetime.now().isoformat()} | idx={idx} | params={params} | scores={ragas_scores} | latency={elapsed:.2f}s\n"
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open("a", encoding="utf-8") as lf:
            lf.write(line)
        print(line.strip())

        # update checkpoint per sample
        ckpt.setdefault(combo_key, {})["next_idx"] = idx + 1
        save_checkpoint(ckpt)

    # aggregate mean scores
    agg = {k: 0.0 for k in ["context_precision", "faithfulness", "answer_relevancy"]}
    for r in per_item:
        for k, v in r["scores"].items():
            agg[k] = agg.get(k, 0) + float(v)
    if per_item:
        for k in agg:
            agg[k] /= len(per_item)

    latency_avg = sum(r["latency"] for r in per_item) / len(per_item) if per_item else 0.0
    return agg, latency_avg


def append_csv(row: dict, path: Path):
    exists = path.exists()
    df = pd.DataFrame([row])
    df.to_csv(path, mode="a", header=not exists, index=False)


def format_table(rows):
    headers = ["Config", "Faithfulness", "AnswerRel", "CtxPrecision", "AvgLatency"]
    lines = ["| " + " | ".join(headers) + " |", "|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            "| {conf} | {f:.3f} | {a:.3f} | {c:.3f} | {lat:.2f}s |".format(
                conf=r["desc"],
                f=r["scores"].get("faithfulness", 0),
                a=r["scores"].get("answer_relevancy", 0),
                c=r["scores"].get("context_precision", 0),
                lat=r["latency"],
            )
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Grid search RAG evaluation")
    parser.add_argument(
        "--config",
        default=str(PROJECT_ROOT / "config" / "config.yaml"),
    )
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "eval_dataset.json"))
    parser.add_argument("--out", default=str(PROJECT_ROOT / "eval_results.csv"))
    args = parser.parse_args()

    # Reduced combinations per request
    chunk_sizes = [512, 1024]
    search_types = ["vector", "hybrid"]
    rerank_flags = [True]      # fixed on
    rewrite_flags = [True]     # fixed on

    base_cfg_path = Path(args.config).resolve()
    results_for_table = []
    checkpoint = load_checkpoint()

    for chunk, search_type, rerank_enabled, query_rewrite in itertools.product(
        chunk_sizes, search_types, rerank_flags, rewrite_flags
    ):
        params = {
            "chunk_size": chunk,
            "search_type": search_type,
            "rerank_enabled": rerank_enabled,
            "query_rewrite": query_rewrite,
        }
        combo_key = f"chunk={chunk}|search={search_type}|rerank={rerank_enabled}|rewrite={query_rewrite}"
        # skip finished combo
        if checkpoint.get(combo_key, {}).get("done"):
            continue
        agent = build_agent(base_cfg_path, chunk, rerank_enabled)
        ragas_scores, latency = run_single(agent, Path(args.dataset), params, combo_key, checkpoint)
        row = {
            "Timestamp": datetime.now().isoformat(),
            "Model_Config": base_cfg_path.name,
            "Parameters": json.dumps(params, ensure_ascii=False),
            "RAGAS_Scores": json.dumps(ragas_scores, ensure_ascii=False),
            "Avg_Latency": latency,
        }
        append_csv(row, Path(args.out))
        checkpoint.setdefault(combo_key, {})["done"] = True
        checkpoint[combo_key]["next_idx"] = 0
        save_checkpoint(checkpoint)
        results_for_table.append(
            {
                "desc": f"chunk={chunk},search={search_type},rerank={rerank_enabled},rewrite={query_rewrite}",
                "scores": ragas_scores,
                "latency": latency,
            }
        )

    print("\nGrid Search Summary:\n")
    print(format_table(results_for_table))


if __name__ == "__main__":
    main()
