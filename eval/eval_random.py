#!/usr/bin/env python3
from datetime import datetime
import argparse
import json
import os
import random
import shutil
import sys
import time
from pathlib import Path

import ijson

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.logging_config import setup_logging, get_logger
from app.retriever import get_retriever
from eval.retrieval_metrics import calculate_metrics_for_question, aggregate_metrics

setup_logging()
logger = get_logger(__name__)


def load_eval_questions(questions_file: str):
    """Load evaluation questions from CWQ file."""
    with open(questions_file) as f:
        data = json.load(f)
    return {q.get("ID"): q.get("question", "") for q in data if q.get("ID")}


def build_source_lookup(source_json: str):
    """Build lookup of question_ID -> web_snippets from source."""
    lookup = {}
    with open(source_json, 'rb') as f:
        for item in ijson.items(f, 'item'):
            qid = item.get("question_ID", "")
            if qid:
                lookup[qid] = {
                    "question": item.get("question", ""),
                    "web_snippets": item.get("web_snippets", []),
                }
    return lookup


def select_random_questions(source_lookup: dict, eval_ids: list, n: int, m: int, seed: int):
    """Select N from eval set and M from source (not in eval)."""
    random.seed(seed)

    eval_ids_in_source = [eid for eid in eval_ids if eid in source_lookup]
    source_ids = list(source_lookup.keys())
    source_ids_not_eval = [sid for sid in source_ids if sid not in eval_ids]

    logger.info(f"Total eval questions: {len(eval_ids)}")
    logger.info(f"Eval questions in source: {len(eval_ids_in_source)}")
    logger.info(f"Source questions: {len(source_ids)}")
    logger.info(f"Source questions NOT in eval: {len(source_ids_not_eval)}")

    n_questions = random.sample(eval_ids_in_source, min(n, len(eval_ids_in_source)))
    m_questions = random.sample(source_ids_not_eval, min(m, len(source_ids_not_eval)))

    logger.info(f"Selected N={len(n_questions)} from eval, M={len(m_questions)} from source")

    return n_questions, m_questions


def save_selection(n_questions: list, m_questions: list, cache_dir: str, seed: int):
    """Save selection to cache file."""
    Path(cache_dir).mkdir(parents=True, exist_ok=True)
    cache_file = Path(cache_dir) / f"selection_{seed}.json"
    data = {
        "seed": seed,
        "timestamp": datetime.now().isoformat(),
        "n_question_ids": n_questions,
        "m_question_ids": m_questions,
    }
    with open(cache_file, 'w') as f:
        json.dump(data, f, indent=2)
    logger.info(f"Saved selection to {cache_file}")


def load_selection(cache_dir: str, seed: int):
    """Load selection from cache file."""
    cache_file = Path(cache_dir) / f"selection_{seed}.json"
    if cache_file.exists():
        with open(cache_file) as f:
            data = json.load(f)
        logger.info(f"Loaded selection from {cache_file}")
        return data.get("n_question_ids", []), data.get("m_question_ids", [])
    return None, None


def create_filtered_source(source_json: str, question_ids: list):
    """Create filtered source JSON with only the specified question IDs."""
    output_file = "/tmp/filtered_source.json"

    source_ids_set = set(question_ids)
    filtered_data = []

    with open(source_json, 'rb') as f:
        for item in ijson.items(f, 'item'):
            qid = item.get("question_ID", "")
            if qid in source_ids_set:
                filtered_data.append(item)

    with open(output_file, 'w') as f:
        json.dump(filtered_data, f)

    logger.info(f"Created filtered source with {len(filtered_data)} questions")
    return output_file


def eval_retrieval_on_questions(questions_file: str, n_question_ids: list, k_values: list, search_mode: str | None = None, rerank: bool = False):
    """Run retrieval evaluation on specific questions."""
    from app.config import get_config

    config = get_config()
    retriever = get_retriever()
    retriever.reset_cache()  # Clear cached state

    eval_start = time.time()
    logger.info(f"Evaluation started. Search: {search_mode or 'config'}, Rerank: {rerank}")

    if search_mode:
        retriever.search_mode = search_mode

    eval_data = json.load(open(questions_file))
    eval_lookup = {q.get("ID"): q for q in eval_data if q.get("ID") in n_question_ids}

    all_metrics = {}
    for k in k_values:
        all_metrics[f"recall@{k}"] = []
        all_metrics[f"precision@{k}"] = []
        all_metrics[f"f1@{k}"] = []
        all_metrics[f"mrr@{k}"] = []
        all_metrics[f"hit@{k}"] = []

    count = 0
    for qid in n_question_ids:
        if qid not in eval_lookup:
            continue

        q_data = eval_lookup[qid]
        question_text = q_data.get("question", "")

        docs = retriever.search(question_text, top_k=max(k_values), mode=search_mode, rerank=rerank)
        retrieved = [{"id": str(d.metadata.get("id", "")), "question_id": d.metadata.get("question_id", "")} for d in docs]

        relevant_question_ids = {qid}
        metrics = calculate_metrics_for_question(retrieved, relevant_question_ids, k_values, qid)

        for k in k_values:
            all_metrics[f"recall@{k}"].append(metrics[f"recall@{k}"])
            all_metrics[f"precision@{k}"].append(metrics[f"precision@{k}"])
            all_metrics[f"f1@{k}"].append(metrics[f"f1@{k}"])
            all_metrics[f"mrr@{k}"].append(metrics[f"mrr@{k}"])
            all_metrics[f"hit@{k}"].append(metrics[f"hit@{k}"])

        count += 1
        if count % 10 == 0:
            logger.info(f"Evaluated {count}/{len(n_question_ids)} questions")

    results = aggregate_metrics(all_metrics, k_values)
    
    logger.info(f"Search mode: {search_mode or 'config_default'}")
    logger.info(f"Hybrid search config: {config.hybrid_search.enabled}")
    logger.info(f"Sparse vectors detected: {retriever._has_sparse}")
    for k in k_values:
        logger.info(f"Recall@{k}: {results[f'mean_recall@{k}']:.4f}")
        logger.info(f"Precision@{k}: {results[f'mean_precision@{k}']:.4f}")
        logger.info(f"F1@{k}: {results[f'mean_f1@{k}']:.4f}")
        logger.info(f"MRR@{k}: {results[f'mean_mrr@{k}']:.4f}")
        logger.info(f"Hit@{k}: {results[f'mean_hit@{k}']:.4f}")


def run_random_eval(n: int, m: int, seed: int, rerun: bool, force_new: bool, search_mode: str | None, rerank: bool = False):
    """Main entry point for random evaluation."""
    config = get_config()
    eval_file = config.eval.questions_file
    source_file = config.retrieval.source_json
    k_values = config.retrieval.k_values

    cache_dir = config.eval_random.cache_dir
    cache_seed = seed

    start_time = time.time()

    if rerun and not force_new:
        n_question_ids, m_question_ids = load_selection(cache_dir, cache_seed)
        if n_question_ids is None:
            logger.warning("No cached selection found, creating new selection")
            rerun = False
            force_new = True

    if force_new or not rerun:
        logger.info("Loading data...")
        eval_ids = list(load_eval_questions(eval_file).keys())
        source_lookup = build_source_lookup(source_file)

        logger.info("Selecting random questions...")
        n_question_ids, m_question_ids = select_random_questions(
            source_lookup, eval_ids, n, m, seed
        )

        logger.info("Saving selection...")
        save_selection(n_question_ids, m_question_ids, cache_dir, seed)

        logger.info("Creating filtered source JSON...")
        all_question_ids = n_question_ids + m_question_ids
        filtered_source = create_filtered_source(source_file, all_question_ids)

        logger.info("Re-ingesting with filtered data...")
        os.system(f"python scripts/ingest.py --source {filtered_source}")
        logger.info("Re-ingest complete")

    logger.info(f"Running evaluation on {len(n_question_ids)} questions...")
    eval_retrieval_on_questions(eval_file, n_question_ids, k_values, search_mode, rerank)
    
    elapsed = time.time() - start_time
    logger.info(f"Evaluation complete. Total runtime: {elapsed:.2f}s ({elapsed/60:.2f}m)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Random selection evaluation")
    parser.add_argument("--n", type=int, default=10, help="Number of eval questions")
    parser.add_argument("--m", type=int, default=0, help="Number of source questions (not in eval)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed")
    parser.add_argument("--rerun", action="store_true", help="Reuse cached selection (no re-ingest)")
    parser.add_argument("--new", action="store_true", help="Fresh selection + re-ingest")
    parser.add_argument("--search", choices=["dense", "hybrid"], default=None,
                        help="Force search mode (default: use config)")
    parser.add_argument("--rerank", action="store_true", help="Apply reranking")
    args = parser.parse_args()

    m = args.m if args.m > 0 else args.n * 10

    run_random_eval(args.n, m, args.seed, args.rerun, args.new, args.search, args.rerank)
