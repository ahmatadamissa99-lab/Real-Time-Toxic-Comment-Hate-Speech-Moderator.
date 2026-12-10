"""Low-Latency Multi-Label Toxicity, Hate Speech & Spam Classifier.

Combines word n-grams, character n-grams (for typo/obfuscation resilience),
and pragmatic stream signals in a sparse hybrid feature space paired with
One-vs-Rest Logistic Regression classifiers and exact linear feature-attribution
explainability (XAI).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.base import clone
from sklearn.feature_extraction import DictVectorizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    hamming_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.multiclass import OneVsRestClassifier

from streamshield import LABELS
from streamshield.dataset import DEFAULT_DATASET_PATH, ModerationSample, load_dataset
from streamshield.normalizer import NormalizedResult, normalize_message

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[2] / "models" / "streamshield_model.joblib"
DEFAULT_EVAL_PATH = Path(__file__).resolve().parents[2] / "models" / "evaluation_report.json"


@dataclass(frozen=True, slots=True)
class FeatureContribution:
    feature: str
    kind: str  # "word" | "char" | "signal"
    weight: float


@dataclass(frozen=True, slots=True)
class ClassificationOutput:
    raw_text: str
    normalized: NormalizedResult
    probabilities: dict[str, float]
    predicted_labels: list[str]
    latency_ms: float
    top_attributions: dict[str, list[dict[str, Any]]]


class HybridFeatureExtractor:
    """Stateless-at-inference sparse feature builder for sub-5ms chat scoring."""

    def __init__(self) -> None:
        self.word_vec = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            max_features=12000,
            sublinear_tf=True,
            token_pattern=r"(?u)\b\w[\w*]*\b",
        )
        self.char_vec = TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(3, 5),
            min_df=2,
            max_features=20000,
            sublinear_tf=True,
        )
        self.signal_vec = DictVectorizer(sparse=True)
        self._feature_names: list[tuple[str, str]] = []

    def fit_transform(self, norm_results: list[NormalizedResult]) -> csr_matrix:
        texts = [r.normalized_text for r in norm_results]
        signals = [r.to_feature_dict() for r in norm_results]
        x_word = self.word_vec.fit_transform(texts)
        x_char = self.char_vec.fit_transform(texts)
        x_sig = self.signal_vec.fit_transform(signals)
        self._build_feature_names()
        return hstack([x_word, x_char, x_sig], format="csr")

    def transform(self, norm_results: list[NormalizedResult]) -> csr_matrix:
        texts = [r.normalized_text for r in norm_results]
        signals = [r.to_feature_dict() for r in norm_results]
        x_word = self.word_vec.transform(texts)
        x_char = self.char_vec.transform(texts)
        x_sig = self.signal_vec.transform(signals)
        return hstack([x_word, x_char, x_sig], format="csr")

    def _build_feature_names(self) -> None:
        names: list[tuple[str, str]] = []
        for tok in self.word_vec.get_feature_names_out():
            names.append(("word", str(tok)))
        for tok in self.char_vec.get_feature_names_out():
            names.append(("char", str(tok)))
        for tok in self.signal_vec.get_feature_names_out():
            names.append(("signal", str(tok)))
        self._feature_names = names

    @property
    def feature_names(self) -> list[tuple[str, str]]:
        if not self._feature_names:
            self._build_feature_names()
        return self._feature_names


class IndependentLabelClassifier:
    """One binary classifier per label, supporting unknown labels in training rows."""

    def __init__(self, base_estimator: LogisticRegression) -> None:
        self.base_estimator = base_estimator
        self.estimators_: list[LogisticRegression] = []

    def fit(
        self,
        features: csr_matrix,
        labels: np.ndarray,
        label_mask: np.ndarray,
    ) -> "IndependentLabelClassifier":
        if labels.ndim != 2 or label_mask.shape != labels.shape:
            raise ValueError("Labels and label mask must have the same two-dimensional shape")

        estimators: list[LogisticRegression] = []
        for label_index in range(labels.shape[1]):
            observed = label_mask[:, label_index].astype(bool)
            observed_targets = labels[observed, label_index]
            if len(np.unique(observed_targets)) != 2:
                raise ValueError(
                    f"Label column {label_index} must contain observed positive and negative examples"
                )
            estimator = clone(self.base_estimator)
            estimator.fit(features[observed], observed_targets)
            estimators.append(estimator)

        self.estimators_ = estimators
        return self

    def predict_proba(self, features: csr_matrix) -> np.ndarray:
        if not self.estimators_:
            raise RuntimeError("The classifier must be fitted before prediction")
        return np.column_stack(
            [
                estimator.predict_proba(features)[:, list(estimator.classes_).index(1)]
                for estimator in self.estimators_
            ]
        )


class ToxicStreamClassifier:
    """Production multi-label classifier with token-level XAI and latency telemetry."""

    def __init__(
        self,
        extractor: HybridFeatureExtractor,
        model: IndependentLabelClassifier | OneVsRestClassifier,
        thresholds: dict[str, float] | None = None,
        evaluation_report: dict[str, Any] | None = None,
    ) -> None:
        self.extractor = extractor
        self.model = model
        self.thresholds = thresholds or {label: 0.50 for label in LABELS}
        self.evaluation_report = evaluation_report or {}

    def predict(
        self,
        text: str,
        thresholds: dict[str, float] | None = None,
        explain: bool = True,
        top_k: int = 6,
    ) -> ClassificationOutput:
        """Classify a single chat message and optionally compute exact linear attributions."""
        t0 = time.perf_counter()
        norm = normalize_message(text)
        x_mat = self.extractor.transform([norm])

        probs_arr = self.model.predict_proba(x_mat)[0]
        active_thresholds = thresholds or self.thresholds

        probabilities = {
            label: round(float(probs_arr[idx]), 4)
            for idx, label in enumerate(LABELS)
        }
        predicted_labels = [
            label for label in LABELS if probabilities[label] >= active_thresholds.get(label, 0.5)
        ]

        attributions: dict[str, list[dict[str, Any]]] = {}
        if explain:
            attributions = self._explain_instance(x_mat, top_k=top_k)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ClassificationOutput(
            raw_text=text,
            normalized=norm,
            probabilities=probabilities,
            predicted_labels=predicted_labels,
            latency_ms=latency_ms,
            top_attributions=attributions,
        )

    def predict_batch(
        self,
        texts: list[str],
        thresholds: dict[str, float] | None = None,
        explain: bool = False,
    ) -> list[ClassificationOutput]:
        """Vectorized batch inference for high-throughput stream ingestion."""
        t0 = time.perf_counter()
        norms = [normalize_message(t) for t in texts]
        x_mat = self.extractor.transform(norms)
        probs_matrix = self.model.predict_proba(x_mat)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = round(total_ms / max(len(texts), 1), 3)

        active_thresholds = thresholds or self.thresholds
        results: list[ClassificationOutput] = []
        for idx, (text, norm) in enumerate(zip(texts, norms)):
            probs_arr = probs_matrix[idx]
            probabilities = {
                label: round(float(probs_arr[j]), 4)
                for j, label in enumerate(LABELS)
            }
            predicted = [
                label for label in LABELS if probabilities[label] >= active_thresholds.get(label, 0.5)
            ]
            attributions = self._explain_instance(x_mat[idx], top_k=5) if explain else {}
            results.append(
                ClassificationOutput(
                    raw_text=text,
                    normalized=norm,
                    probabilities=probabilities,
                    predicted_labels=predicted,
                    latency_ms=per_item_ms,
                    top_attributions=attributions,
                )
            )
        return results

    def _explain_instance(self, x_row: csr_matrix, top_k: int = 6) -> dict[str, list[dict[str, Any]]]:
        """Compute exact per-label linear contributions (feature_value * weight)."""
        feature_names = self.extractor.feature_names
        nonzero_indices = x_row.indices
        if len(nonzero_indices) == 0:
            return {label: [] for label in LABELS}

        x_vals = x_row.data
        explanations: dict[str, list[dict[str, Any]]] = {}

        for label_idx, label in enumerate(LABELS):
            est = self.model.estimators_[label_idx]
            coefs = est.coef_.ravel()
            contribs = x_vals * coefs[nonzero_indices]

            # Prioritize positive (risk-driving) word & signal features first, then char n-grams
            scored: list[tuple[float, str, str]] = []
            for feat_pos, contrib_val in zip(nonzero_indices, contribs):
                kind, fname = feature_names[int(feat_pos)]
                scored.append((float(contrib_val), kind, fname))

            # Sort by absolute magnitude descending, keeping positive triggers prominent
            scored.sort(key=lambda item: (item[0] > 0, abs(item[0])), reverse=True)
            top_items = [
                {
                    "feature": fname,
                    "kind": kind,
                    "contribution": round(val, 4),
                }
                for val, kind, fname in scored[:top_k]
                if abs(val) >= 0.02
            ]
            explanations[label] = top_items

        return explanations

    def save(self, path: Path = DEFAULT_MODEL_PATH) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path, compress=3)
        return path

    @classmethod
    def load(cls, path: Path = DEFAULT_MODEL_PATH) -> "ToxicStreamClassifier":
        return joblib.load(path)


def _evaluate_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: dict[str, float],
) -> dict[str, Any]:
    """Compute comprehensive multi-label classification metrics."""
    y_pred = np.zeros_like(y_true)
    for idx, label in enumerate(LABELS):
        y_pred[:, idx] = (y_prob[:, idx] >= thresholds[label]).astype(int)

    per_label: dict[str, dict[str, float]] = {}
    for idx, label in enumerate(LABELS):
        yt = y_true[:, idx]
        yp = y_pred[:, idx]
        ypr = y_prob[:, idx]
        auc = float(roc_auc_score(yt, ypr)) if len(np.unique(yt)) > 1 else 1.0
        tp = int(np.sum((yt == 1) & (yp == 1)))
        fp = int(np.sum((yt == 0) & (yp == 1)))
        fn = int(np.sum((yt == 1) & (yp == 0)))
        tn = int(np.sum((yt == 0) & (yp == 0)))
        per_label[label] = {
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
            "roc_auc": round(auc, 4),
            "support_positive": int(np.sum(yt)),
            "confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn},
        }

    return {
        "micro_f1": round(float(f1_score(y_true, y_pred, average="micro", zero_division=0)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "subset_exact_match": round(float(accuracy_score(y_true, y_pred)), 4),
        "hamming_loss": round(float(hamming_loss(y_true, y_pred)), 4),
        "per_label": per_label,
    }


def _benchmark_latency(classifier: ToxicStreamClassifier, texts: list[str], iterations: int = 500) -> dict[str, float]:
    """Measure true single-message inference latency (P50, P95, P99) in milliseconds."""
    latencies: list[float] = []
    n = len(texts)
    # Warm-up
    for i in range(min(20, n)):
        classifier.predict(texts[i], explain=True)

    for i in range(iterations):
        sample_text = texts[i % n]
        out = classifier.predict(sample_text, explain=True)
        latencies.append(out.latency_ms)

    arr = np.array(latencies)
    mean_ms = float(np.mean(arr))
    return {
        "samples_measured": iterations,
        "mean_ms": round(mean_ms, 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "throughput_msg_per_sec": round(1000.0 / max(mean_ms, 0.001), 1),
    }


def train_and_evaluate(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    eval_path: Path = DEFAULT_EVAL_PATH,
    additional_train_samples: list[ModerationSample] | None = None,
) -> ToxicStreamClassifier:
    """Train the multi-label classifier, evaluate on held-out test set, and persist artifacts."""
    samples: list[ModerationSample] = load_dataset(dataset_path)
    train_samples = [s for s in samples if s.split == "train"]
    extra_train_samples = additional_train_samples or []
    if any(sample.split != "train" for sample in extra_train_samples):
        raise ValueError("Additional training samples must use split='train'")
    train_samples.extend(extra_train_samples)
    test_samples = [s for s in samples if s.split == "test"]
    if any(not all(sample.label_mask) for sample in test_samples):
        raise ValueError("Held-out evaluation samples must have labels for every project category")

    train_norms = [normalize_message(s.text) for s in train_samples]
    test_norms = [normalize_message(s.text) for s in test_samples]

    y_train = np.array([s.labels for s in train_samples], dtype=int)
    y_train_mask = np.array([s.label_mask for s in train_samples], dtype=bool)
    y_test = np.array([s.labels for s in test_samples], dtype=int)

    extractor = HybridFeatureExtractor()
    x_train = extractor.fit_transform(train_norms)
    x_test = extractor.transform(test_norms)

    base_clf = LogisticRegression(
        C=4.0,
        max_iter=1000,
        class_weight="balanced",
        solver="lbfgs",
        random_state=42,
    )
    ovr = IndependentLabelClassifier(base_clf)
    ovr.fit(x_train, y_train, y_train_mask)

    thresholds = {label: 0.50 for label in LABELS}
    y_prob_test = ovr.predict_proba(x_test)
    metrics = _evaluate_predictions(y_test, y_prob_test, thresholds)

    classifier = ToxicStreamClassifier(
        extractor=extractor,
        model=ovr,
        thresholds=thresholds,
    )
    latency_stats = _benchmark_latency(
        classifier,
        [s.text for s in test_samples],
        iterations=500,
    )

    # Check adversarial & hard-negative subsets explicitly
    hard_neg_samples = [s for s in test_samples if "hard_neg" in s.category]
    adv_samples = [s for s in test_samples if any(k in s.category for k in ("leet", "spaced", "zw"))]

    hard_neg_fp = 0
    for s in hard_neg_samples:
        out = classifier.predict(s.text, explain=False)
        if out.predicted_labels:
            hard_neg_fp += 1

    adv_detected = 0
    for s in adv_samples:
        out = classifier.predict(s.text, explain=False)
        expected = [LABELS[i] for i, v in enumerate(s.labels) if v == 1]
        if any(lbl in out.predicted_labels for lbl in expected):
            adv_detected += 1

    report = {
        "model_architecture": "Hybrid TF-IDF + Stream Signals + Independent Per-Label LogisticRegression",
        "labels": list(LABELS),
        "thresholds": thresholds,
        "dataset": {
            "train_count": len(train_samples),
            "additional_train_count": len(extra_train_samples),
            "label_training_counts": {
                label: int(y_train_mask[:, idx].sum()) for idx, label in enumerate(LABELS)
            },
            "test_count": len(test_samples),
            "feature_dimensions": int(x_train.shape[1]),
        },
        "test_metrics": metrics,
        "latency_benchmark": latency_stats,
        "robustness": {
            "hard_negatives_total": len(hard_neg_samples),
            "hard_negatives_false_positives": hard_neg_fp,
            "hard_negative_pass_rate": round(
                (len(hard_neg_samples) - hard_neg_fp) / max(len(hard_neg_samples), 1), 4
            ),
            "adversarial_evasion_total": len(adv_samples),
            "adversarial_evasion_caught": adv_detected,
            "adversarial_catch_rate": round(
                adv_detected / max(len(adv_samples), 1), 4
            ),
        },
    }
    classifier.evaluation_report = report
    classifier.save(model_path)

    eval_path.parent.mkdir(parents=True, exist_ok=True)
    eval_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return classifier


def load_or_train_classifier(
    model_path: Path = DEFAULT_MODEL_PATH,
) -> ToxicStreamClassifier:
    """Load saved classifier if present, otherwise train it from scratch."""
    if model_path.exists():
        return ToxicStreamClassifier.load(model_path)
    return train_and_evaluate(model_path=model_path)
