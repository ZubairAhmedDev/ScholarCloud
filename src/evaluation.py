
def safe_divide(numerator, denominator):
    """Avoid division by zero."""

    if denominator == 0:
        return None

    return numerator / denominator


def evaluate_screening(results: list[dict]) -> dict:
    """Compare AI recommendations against human decisions."""

    reviewed = [
        result for result in results
        if result.get("human_decision") in (
            "Include", "Exclude"
        )
    ]

    comparable = [
        result for result in reviewed
        if result.get("decision") in (
            "Include", "Exclude"
        )
    ]

    tp = tn = fp = fn = 0

    for result in comparable:

        actual = result["human_decision"]
        predicted = result["decision"]

        if actual == "Include" and predicted == "Include":
            tp += 1

        elif actual == "Exclude" and predicted == "Exclude":
            tn += 1

        elif actual == "Exclude" and predicted == "Include":
            fp += 1

        elif actual == "Include" and predicted == "Exclude":
            fn += 1

    accuracy = safe_divide(
        tp + tn, tp + tn + fp + fn
    )

    precision = safe_divide(tp, tp + fp)

    recall = safe_divide(tp, tp + fn)

    f1 = safe_divide(
        2 * tp,
        2 * tp + fp + fn,
    )

    evidence_verified = sum(
        bool(result.get("evidence_verified", False))
        for result in results
    )

    times = [
        result["processing_seconds"]
        for result in results
        if result.get("processing_seconds") is not None
    ]

    overrides = sum(
        result["decision"] != result["human_decision"]
        for result in comparable
    )

    return {
        "total_papers": len(results),
        "human_labeled": len(reviewed),
        "comparable_papers": len(comparable),
        "ai_review_count": sum(
            result.get("decision") == "Review"
            for result in results
        ),
        "ai_abstentions_on_labeled": (
            len(reviewed) - len(comparable)
        ),
        "decision_coverage": safe_divide(
            len(comparable), len(reviewed)
        ),
        "true_positive": tp,
        "true_negative": tn,
        "false_positive": fp,
        "false_negative": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "evidence_verification_rate": safe_divide(
            evidence_verified, len(results)
        ),
        "human_override_rate": safe_divide(
            overrides, len(comparable)
        ),
        "average_processing_seconds": safe_divide(
            sum(times), len(times)
        ),
    }
