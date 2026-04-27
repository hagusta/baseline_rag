#!/usr/bin/env python3
import atexit
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.config import get_config
from app.llm import get_llm
from app.logging_config import setup_logging, get_logger
from app.retriever import get_retriever

setup_logging()
logger = get_logger(__name__)


def load_questions(questions_file: str, limit: int = 100):
    path = Path(questions_file)
    if not path.exists():
        raise FileNotFoundError(f"Questions file not found: {questions_file}")

    with open(path) as f:
        data = json.load(f)

    questions = []
    for item in data[:limit]:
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
        "question": question,
        "answer": answer,
        "ground_truth": ground_truth,
        "contexts": [doc.page_content for doc in docs],
    }


def run_evaluation(limit: int = 100):
    config = get_config()
    retriever = get_retriever()
    llm_instance = get_llm()

    atexit.register(lambda: llm_instance.log_usage())

    logger.info(f"Loading questions from: {config.eval.questions_file}")
    questions = load_questions(config.eval.questions_file, limit)
    logger.info(f"Loaded {len(questions)} questions")

    logger.info("Running evaluation...")
    results = []
    for i, q in enumerate(questions):
        logger.info(f"Processing {i+1}/{len(questions)}: {q['question'][:50]}...")
        result = evaluate_question(retriever, llm_instance, q["question"], q["ground_truth"])
        results.append(result)

    logger.info("Evaluation complete")

    output_path = Path("eval_results.json")
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    logger.info(f"Results saved to: {output_path}")

    llm_instance.log_usage()


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Evaluate RAG with RAGAs")
    parser.add_argument("--limit", type=int, default=100, help="Number of questions to evaluate")
    args = parser.parse_args()

    run_evaluation(limit=args.limit)