"""TF-IDF + logistic correctness router; fitting accepts verified TRAIN labels only."""
import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

from routing import RouteDecision
from training_labels import load_labels, validate_training_labels


def _threshold(value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("threshold must be finite and in [0, 1]")
    return float(value)


class LearnedRouter:
    def __init__(self, pipeline, threshold, training_metadata):
        self.pipeline = pipeline
        self.threshold = _threshold(threshold)
        self.training_metadata = copy.deepcopy(training_metadata)

    @classmethod
    def fit(cls, labels, threshold=0.5, seed=42):
        """No split/text arrays argument: exact official TRAIN provenance is required."""
        threshold = _threshold(threshold)
        rows, provenance = validate_training_labels(labels)
        texts = [row["router_text"] for row in rows]
        targets = [row["small_correct"] for row in rows]
        if set(targets) != {0, 1}:
            raise ValueError("Logistic training requires both label classes; no fallback model")
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        import sklearn
        features = {"ngram_range": (1, 2), "max_features": 20000, "lowercase": True}
        classifier = {"random_state": seed, "solver": "liblinear", "max_iter": 1000, "C": 1.0}
        pipeline = Pipeline([("tfidf", TfidfVectorizer(**features)),
                             ("classifier", LogisticRegression(**classifier))])
        pipeline.fit(texts, targets)  # Only validated TRAIN texts and labels reach either fit.
        metadata = {**provenance, "training_seed": seed, "feature_settings": features,
                    "classifier_settings": classifier, "sklearn_version": sklearn.__version__,
                    "labels_sha256": hashlib.sha256(json.dumps(labels, sort_keys=True).encode()).hexdigest(),
                    "label_metadata": copy.deepcopy(labels["metadata"]),
                    "threshold_status": "configured_only_not_validation_selected"}
        return cls(pipeline, threshold, metadata)

    def route(self, prompt):
        start = perf_counter()
        probability = float(self.pipeline.predict_proba([prompt])[0, list(self.pipeline.classes_).index(1)])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError("Classifier returned an invalid probability")
        selected = "small" if probability >= self.threshold else "large"
        metadata = {"router_type": "tfidf_logistic", "small_correct_probability": probability,
                    "threshold": self.threshold}
        # Includes vectorization and probability inference, inside the existing pipeline's E2E.
        return RouteDecision(selected, (perf_counter() - start) * 1000, probability, metadata)

    def save(self, path):
        import joblib
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as out:
            joblib.dump({"format_version": 1, "pipeline": self.pipeline,
                         "threshold": self.threshold, "training_metadata": self.training_metadata}, out)

    @classmethod
    def load(cls, path):
        """Load a trusted local artifact; no fitting or LLM weights are involved."""
        import joblib
        payload = joblib.load(path)
        if payload["format_version"] != 1 or payload["training_metadata"]["split"] != "train":
            raise ValueError("Unsupported/non-train router artifact")
        return cls(payload["pipeline"], payload["threshold"], payload["training_metadata"])


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--labels", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threshold", type=float, default=0.5, help="Configured value only; no threshold sweep")
    cli.add_argument("--seed", type=int, default=42)
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Use a new router artifact path")
    router = LearnedRouter.fit(load_labels(args.labels), threshold=args.threshold, seed=args.seed)
    router.save(args.output)
    print(f"Saved TRAIN-only router to {args.output}; threshold has not been validation-selected")


if __name__ == "__main__":
    main()
