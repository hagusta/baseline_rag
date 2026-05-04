#!/usr/bin/env python3
import atexit
import json
import os
import sys
import time
from pathlib import Path

from datetime import datetime
import pandas as pd
from ragas import EvaluationDataset, evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from langchain_huggingface import HuggingFaceEmbeddings

sys.path.insert(0, str(Path(__file__).parent.parent))

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Ensure OPENAI_API_KEY is set for ragas (uses OpenAI SDK internally)
if "OPENAI_API_KEY" not in os.environ and os.getenv("LLM_API_KEY"):
    os.environ["OPENAI_API_KEY"] = os.getenv("LLM_API_KEY")

from app.config import get_config
from app.llm import get_llm
from app.logging_config import setup_logging, get_logger
from app.retriever import get_retriever

setup_logging()
logger = get_logger(__name__)


def load_questions(questions_file: str, limit: int = 100, seed: int | None = None):
    path = Path(questions_file)
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_file}")

    with open(path) as f:
        data = json.load(f)

    if seed is not None:
        import random
        random.seed(seed)
        data = random.sample(data, min(limit, len(data)))
    else:
        data = data[:limit]

    questions = []
    for item in data:
        question = item.get("question", "")
        answers = item.get("answers", [])
        ground_truth = answers[0].get("answer", "") if answers else ""
        questions.append({
            "question": question,
            "ground_truth": ground_truth,
        })

    return questions


def evaluate_question(retriever, llm, question: str, ground_truth: str) -> dict:
    docs = retriever.search(question)
    context = "\n\n".join([doc.page_content for doc in docs])

    prompt = f"""Context:
{context}

Question: {question}

Based on the context above, provide a direct answer to the question. If the context doesn't contain enough information, say "I don't have enough information."

Answer:"""

    answer = llm.complete(prompt)

    return {
        "user_input": question,
        "response": answer,
        "ground_truth": ground_truth,
        "retrieved_contexts": [doc.page_content for doc in docs],
        "reference": ground_truth,
    }


def run_evaluation(limit: int = 100, search_mode: str | None = None, rerank: bool = False, seed: int | None = None):
    config = get_config()
    retriever = get_retriever()
    llm_instance = get_llm()

    retriever.reset_cache()

    atexit.register(lambda: llm_instance.log_usage())

    start_time = time.time()
    logger.info(f"RAGAs Evaluation (limit={limit})")
    logger.info(f"Search: {search_mode or 'config'}, Rerank: {rerank}, Seed: {seed}")

    logger.info(f"Loading questions from: {config.eval.questions_file}")
    questions = load_questions(config.eval.questions_file, limit, seed=seed)
    logger.info(f"Loaded {len(questions)} questions")

    logger.info("Running evaluation...")
    results = []
    for i, q in enumerate(questions):
        if i % 10 == 0:
            logger.info(f"Processing {i+1}/{len(questions)}...")
        result = evaluate_question(retriever, llm_instance, q["question"], q["ground_truth"])
        results.append(result)

    logger.info("Creating dataset...")
    df = pd.DataFrame(results)

    dataset = EvaluationDataset.from_pandas(df)

    logger.info("Evaluating with ragas metrics...")
    llm = llm_instance.get_langchain_llm()

    embeddings = HuggingFaceEmbeddings(
        model_name=config.embedding.model,
        model_kwargs={"device": config.embedding.device}
    )

    scores = evaluate(
        dataset,
        metrics=[
            faithfulness,
            answer_relevancy,
            context_precision,
            context_recall,
        ],
        llm=llm,
        embeddings=embeddings,
    )

    elapsed = time.time() - start_time
    logger.info(f"Total runtime: {elapsed:.2f}s ({elapsed/60:.2f}m)")

    results_path = Path("logs/eval_results.json")
    output = {"timestamp": datetime.now().isoformat(), "results": results}
    with open(results_path, "w") as f:
        json.dump(output, f, indent=2)
    logger.info(f"Results saved to: {results_path}")

    # Extract scores from RAGAs EvaluationResult
    scores_df = scores.to_pandas()
    
    logger.info("RAGAs Scores:")
    logger.info(f"Faithfulness: {scores_df['faithfulness'].mean():.4f}")
    logger.info(f"Answer Relevancy: {scores_df['answer_relevancy'].mean():.4f}")
    logger.info(f"Context Precision: {scores_df['context_precision'].mean():.4f}")
    logger.info(f"Context Recall: {scores_df['context_recall'].mean():.4f}")

    llm_instance.log_usage()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate RAG with RAGAs")
    parser.add_argument("--limit", type=int, default=100, help="Number of questions to evaluate")
    parser.add_argument("--search", choices=["dense", "hybrid"], default=None,
                        help="Force search mode")
    parser.add_argument("--rerank", action="store_true", help="Apply reranking")
    parser.add_argument("--seed", type=int, default=None, help="Random seed for question selection")
    args = parser.parse_args()

    run_evaluation(limit=args.limit, search_mode=args.search, rerank=args.rerank, seed=args.seed)