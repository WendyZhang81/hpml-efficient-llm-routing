"""Shared MMLU prompt, answer parsing, and accuracy evaluation."""

from collections import Counter
from model_api import format_question
from routing import parse_answer


# Exactly the same prompt function used by the official model API.
build_prompt = format_question


def evaluate_accuracy(questions, predictions):
    """Score baseline or routed predictions against the supplied question set.

    questions: list of MMLU items with id, subject, correct_answer.
    predictions: list with question_id and either raw_answer or raw_output.
    Every question must have exactly one prediction.
    """
    if not questions:
        raise ValueError("Question set is empty")

    questions_by_id = {}
    for item in questions:
        question_id = item["id"]
        if question_id in questions_by_id:
            raise ValueError(f"Duplicate question ID: {question_id}")
        if item["correct_answer"] not in {"A", "B", "C", "D"}:
            raise ValueError(f"Invalid reference answer: {question_id}")
        questions_by_id[question_id] = item

    seen = set()
    subject_total = Counter()
    subject_correct = Counter()
    records = []
    parsed_count = 0

    for prediction in predictions:
        question_id = prediction["question_id"]
        if question_id not in questions_by_id:
            raise ValueError(f"Unknown question ID: {question_id}")
        if question_id in seen:
            raise ValueError(f"Duplicate prediction: {question_id}")
        seen.add(question_id)

        item = questions_by_id[question_id]
        reference = item["correct_answer"]

        # Check any saved reference against the authoritative question file.
        for field in ("correct_answer", "reference_answer"):
            if field in prediction and prediction[field] != reference:
                raise ValueError(f"Reference mismatch: {question_id}")

        if "raw_answer" in prediction:
            raw = prediction["raw_answer"]
        elif "raw_output" in prediction:
            raw = prediction["raw_output"]
        else:
            raise ValueError(f"Missing raw model output: {question_id}")
        if not isinstance(raw, str):
            raise ValueError(f"Non-string model output: {question_id}")

        parsed = parse_answer(raw)
        correct = parsed == reference
        subject = item["subject"]

        parsed_count += parsed is not None
        subject_total[subject] += 1
        subject_correct[subject] += correct

        records.append({
            "question_id": question_id,
            "subject": subject,
            "raw_answer": raw,
            "parsed_answer": parsed,
            "correct_answer": reference,
            "correct": correct,
        })

    missing = set(questions_by_id) - seen
    if missing:
        raise ValueError(f"Missing {len(missing)} predictions")

    total = len(questions)
    correct_count = sum(subject_correct.values())
    by_subject = {
        subject: {
            "correct": subject_correct[subject],
            "total": count,
            "accuracy": subject_correct[subject] / count,
        }
        for subject, count in sorted(subject_total.items())
    }

    return {
        "correct": correct_count,
        "total": total,
        "accuracy": correct_count / total,
        "parsed": parsed_count,
        "parse_rate": parsed_count / total,
        "by_subject": by_subject,
        "records": records,
    }

def load_predictions(path):
    """Read routed JSONL, baseline JSON, or a plain JSON list."""
    import json
    from pathlib import Path

    path = Path(path)
    if path.suffix == ".jsonl":
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return payload
    if isinstance(payload, dict) and isinstance(payload.get("results"), list):
        return payload["results"]
    raise ValueError("Expected a JSON list or baseline JSON with 'results'")


def main():
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description="Evaluate MMLU predictions")
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    questions = json.loads(args.questions.read_text(encoding="utf-8"))
    predictions = load_predictions(args.predictions)
    report = evaluate_accuracy(questions, predictions)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"Accuracy: {report['correct']}/{report['total']} "
          f"= {report['accuracy']:.2%}")
    print(f"Parse rate: {report['parsed']}/{report['total']} "
          f"= {report['parse_rate']:.2%}")
    print(f"Saved: {args.output}")


if __name__ == "__main__":
    main()