def get_relevant_question_ids(question_id: str, source_data: list) -> set:
    """Get all question_IDs that match the given question_id."""
    relevant = set()
    for item in source_data:
        if item.get("question_ID") == question_id:
            relevant.add(question_id)
    return relevant


def recall_at_k(retrieved: list, relevant_question_ids: set, k: int) -> float:
    top_k = retrieved[:k]
    relevant_retrieved = sum(1 for d in top_k if d["question_id"] in relevant_question_ids)
    if len(relevant_question_ids) == 1 and relevant_retrieved > 0 :
        return 1
    return relevant_retrieved / len(relevant_question_ids) if relevant_question_ids else 0.0


def precision_at_k(retrieved: list, relevant_question_ids: set, k: int) -> float:
    top_k = retrieved[:k]
    relevant_retrieved = sum(1 for d in top_k if d["question_id"] in relevant_question_ids)
    return relevant_retrieved / k if k > 0 else 0.0


def f1_at_k(retrieved: list, relevant_question_ids: set, k: int) -> float:
    precision = precision_at_k(retrieved, relevant_question_ids, k)
    recall = recall_at_k(retrieved, relevant_question_ids, k)
    if (precision + recall) == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def mrr(retrieved: list, relevant_question_ids: set, k: int) -> float:
    mrr_sum = 0.0
    for i, doc in enumerate(retrieved[:k]):
        if doc["question_id"] in relevant_question_ids:
            mrr_sum += 1.0 / (i + 1)
    return mrr_sum / k if k > 0 else 0.0


def hit_at_k(retrieved: list, relevant_question_ids: set, k: int) -> float:
    """H@K = 1 if any hit in top K, else 0"""
    top_k = retrieved[:k]
    for d in top_k:
        if d["question_id"] in relevant_question_ids:
            return 1.0
    return 0.0


def calculate_metrics_for_question(
    retrieved: list,
    relevant_question_ids: set,
    k_values: list,
    question_id: str = None
) -> dict:
    """Calculate all metrics for a single question."""
    metrics = {}
    k_max = max(k_values) if k_values else 0

    for k in k_values:
        metrics[f"recall@{k}"] = recall_at_k(retrieved, relevant_question_ids, k)
        metrics[f"precision@{k}"] = precision_at_k(retrieved, relevant_question_ids, k)
        metrics[f"f1@{k}"] = f1_at_k(retrieved, relevant_question_ids, k)
        metrics[f"mrr@{k}"] = mrr(retrieved, relevant_question_ids, k)
        metrics[f"hit@{k}"] = hit_at_k(retrieved, relevant_question_ids, k)

    metrics["question_id"] = question_id
    metrics["relevant_count"] = len(relevant_question_ids)
    metrics["retrieved_ids"] = [d["id"] for d in retrieved[:k_max]]
    metrics["retrieved_question_ids"] = [d["question_id"] for d in retrieved[:k_max]]
    metrics["relevant_retrieved_ids"] = [
        d["id"] for d in retrieved[:k_max]
        if d["question_id"] in relevant_question_ids
    ]
    metrics["retrieved_count"] = len(metrics["relevant_retrieved_ids"])

    return metrics


def aggregate_metrics(all_metrics: dict, k_values: list) -> dict:
    """Calculate mean metrics across all questions."""
    results = {}
    for k in k_values:
        values = all_metrics.get(f"recall@{k}", [])
        results[f"mean_recall@{k}"] = sum(values) / len(values) if values else 0.0

        values = all_metrics.get(f"precision@{k}", [])
        results[f"mean_precision@{k}"] = sum(values) / len(values) if values else 0.0

        values = all_metrics.get(f"f1@{k}", [])
        results[f"mean_f1@{k}"] = sum(values) / len(values) if values else 0.0

        values = all_metrics.get(f"mrr@{k}", [])
        results[f"mean_mrr@{k}"] = sum(values) / len(values) if values else 0.0

        values = all_metrics.get(f"hit@{k}", [])
        results[f"mean_hit@{k}"] = sum(values) / len(values) if values else 0.0

    return results
