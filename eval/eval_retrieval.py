#!/usr/bin/env python3
from datetime import datetime
import ijson
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.logging_config import setup_logging, get_logger
from app.retriever import get_retriever
from eval.retrieval_metrics import calculate_metrics_for_question, aggregate_metrics

setup_logging()
logger = get_logger(__name__)


def stream_source_data(json_path: str):
    """Stream source data using ijson - yields (question_id, question_text, relevant_question_ids).
    
    relevant_question_ids: set containing only the question_id itself (to check match with payload.question_id)
    """
    with open(json_path, 'rb') as f:
        for item in ijson.items(f, 'item'):
            question_id = item.get("question_ID", "")
            question_text = item.get("question", "")
            web_snippets = item.get("web_snippets", [])

            if web_snippets and question_id and question_text:
                # Relevant if retrieved question_id matches this question_id
                relevant_question_ids = {question_id}
                yield question_id, question_text, relevant_question_ids


def write_metrics_table(metrics_results: dict, k_values: list, log_file: str):
    """Write metrics as table with | delimiter."""
    log_path = Path(log_file)
    log_path.parent.mkdir(parents=True, exist_ok=True)

    with open(log_file, 'w') as f:
        f.write("Retrieval Metrics Evaluation\n")
        f.write("=" * 50 + "\n")
        f.write(f"Timestamp: {datetime.now().isoformat()}\n\n")

        for k in k_values:
            f.write(f"K={k}\n")
            f.write("-" * 30 + "\n")
            f.write(f"| {'Metric':<20} | {'Value':<10} |\n")
            f.write(f"|{'-' * 21}|{'-' * 12}|\n")

            for metric in ["recall", "precision", "f1", "mrr", "hit"]:
                key = f"mean_{metric}@{k}"
                value = metrics_results.get(key, 0.0)
                f.write(f"| {metric.upper():<19} | {value:<10.4f} |\n")

            f.write("\n")


def run_evaluation(limit: int = 0, search_mode: str | None = None, rerank: bool = False):
    config = get_config()
    retriever = get_retriever()
    retriever.reset_cache()  # Clear cached state
    k_values = config.retrieval.k_values

    start_time = time.time()
    logger.info(f"Retrieval Metrics Evaluation (k={k_values})")
    logger.info(f"Search mode: {search_mode or 'config_default'}, Rerank: {rerank}")

    all_metrics = {}
    for k in k_values:
        all_metrics[f"recall@{k}"] = []
        all_metrics[f"precision@{k}"] = []
        all_metrics[f"f1@{k}"] = []
        all_metrics[f"mrr@{k}"] = []
        all_metrics[f"hit@{k}"] = []

    all_details = []
    count = 0
    for question_id, question_text, relevant_question_ids in stream_source_data(config.retrieval.source_json):
        if limit > 0 and count >= limit:
            break

        docs = retriever.search(question_text, top_k=max(k_values), mode=search_mode, rerank=rerank)
        retrieved = []
        for d in docs:
            retrieved.append({
                "id": str(d.metadata.get("id", "")),
                "question_id": d.metadata.get("question_id", "")
            })

        metrics = calculate_metrics_for_question(retrieved, relevant_question_ids, k_values, question_id)

        for k in k_values:
            all_metrics[f"recall@{k}"].append(metrics[f"recall@{k}"])
            all_metrics[f"precision@{k}"].append(metrics[f"precision@{k}"])
            all_metrics[f"f1@{k}"].append(metrics[f"f1@{k}"])
            all_metrics[f"mrr@{k}"].append(metrics[f"mrr@{k}"])
            all_metrics[f"hit@{k}"].append(metrics[f"hit@{k}"])

        if config.retrieval.track_details:
            retrieved_with_qid = [
                {
                    "question_id": d.metadata.get("question_id", ""),
                    "retrieved_id": str(d.metadata.get("id", ""))
                }
                for d in docs
            ]

            # Check if question_id matches
            relevant_retrieved_ids_list = [
                {
                    "question_id": d.metadata.get("question_id", ""),
                    "retrieved_id": str(d.metadata.get("id", ""))
                }
                for d in docs
                if d.metadata.get("question_id", "") in relevant_question_ids
            ]

            detail = {
                "question_id": question_id,
                "relevant_count": metrics["relevant_count"],
                "recall@3": metrics.get("recall@3", 0),
                "precision@3": metrics.get("precision@3", 0),
                "f1@3": metrics.get("f1@3", 0),
                "mrr@3": metrics.get("mrr@3", 0),
                "hit@3": metrics.get("hit@3", 0),
                "retrieved_ids": retrieved_with_qid,
                "relevant_retrieved_ids": relevant_retrieved_ids_list,
                "retrieved_count": metrics["retrieved_count"],
            }
            all_details.append(detail)

        count += 1
        if count % 100 == 0:
            logger.info(f"Evaluated {count} questions")

    logger.info(f"Evaluated {count} questions total")

    elapsed = time.time() - start_time
    logger.info(f"Total runtime: {elapsed:.2f}s ({elapsed/60:.2f}m)")

    results = aggregate_metrics(all_metrics, k_values)

    write_metrics_table(results, k_values, config.retrieval.log_file)
    logger.info(f"Metrics written to: {config.retrieval.log_file}")

    if config.retrieval.track_details:
        details_path = Path(config.retrieval.details_file)
        details_path.parent.mkdir(parents=True, exist_ok=True)
        output = {"timestamp": datetime.now().isoformat(), "details": all_details}
        with open(config.retrieval.details_file, 'w') as f:
            json.dump(output, f, indent=2)
        logger.info(f"Details written to: {config.retrieval.details_file}")

    for k in k_values:
        logger.info(f"Recall@{k}: {results[f'mean_recall@{k}']:.4f}")
        logger.info(f"Precision@{k}: {results[f'mean_precision@{k}']:.4f}")
        logger.info(f"F1@{k}: {results[f'mean_f1@{k}']:.4f}")
        logger.info(f"MRR@{k}: {results[f'mean_mrr@{k}']:.4f}")
        logger.info(f"Hit@{k}: {results[f'mean_hit@{k}']:.4f}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate retrieval metrics")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of questions (0 = all)")
    parser.add_argument("--search", choices=["dense", "hybrid"], default=None,
                        help="Force search mode (default: use config)")
    parser.add_argument("--rerank", action="store_true", help="Apply reranking")
    args = parser.parse_args()

    run_evaluation(limit=args.limit, search_mode=args.search, rerank=args.rerank)