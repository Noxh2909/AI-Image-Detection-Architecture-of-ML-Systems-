from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Iterator
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageFilter, ImageOps
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

TARGET_FPR = 0.20
TASK02_CALIBRATION_FPR = 0.12
TASK03_CALIBRATION_FPR = 0.15
RANDOM_STATE = 42
PREPARED_VERSION = 3
SQUARE_SIZE = 128
SPECTRUM_BINS = 16
PIXEL_SIZE = 48

FeatureMatrix = np.ndarray
PreparedFeatureTuple = tuple[
    FeatureMatrix, FeatureMatrix, np.ndarray, np.ndarray
]  # task02, task03, raw_pixels, source_class
PreparedSplitResult = tuple[PreparedFeatureTuple, np.ndarray]


@dataclass
class TimeBudget:
    timeout_seconds: int
    started_at: float = field(default_factory=time.monotonic)

    def checkpoint(self, phase: str) -> None:
        elapsed = time.monotonic() - self.started_at
        if elapsed > self.timeout_seconds:
            raise TimeoutError(
                f"Timeout exceeded during '{phase}' after {elapsed:.1f} seconds "
                f"(limit: {self.timeout_seconds}s)."
            )


class ProbabilityAverager:
    """Average probabilities from fitted sklearn-compatible classifiers."""

    def __init__(self, models: list[Any], weights: list[float] | None = None) -> None:
        self.models = models
        self.weights = weights or [1.0] * len(models)

    def predict_proba(self, features: np.ndarray) -> np.ndarray:
        weighted: np.ndarray | None = None
        total_weight = 0.0
        for weight, model in zip(self.weights, self.models):
            probabilities = model.predict_proba(features)
            weighted = (
                probabilities * weight
                if weighted is None
                else weighted + probabilities * weight
            )
            total_weight += weight
        if weighted is None:
            raise ValueError("ProbabilityAverager requires at least one fitted model.")
        return weighted / total_weight


def build_parser(
    description: str, default_timeout_seconds: int
) -> argparse.ArgumentParser:
    root_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--data_dir", type=Path, default=root_dir / "data")
    parser.add_argument("--artifacts_dir", type=Path, default=root_dir / "artifacts")
    parser.add_argument("--timeout_seconds", type=int, default=default_timeout_seconds)
    return parser


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_json(path: Path, payload: dict[str, Any]) -> None:
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def parquet_files(data_dir: Path, split_name: str) -> list[Path]:
    split_dir = data_dir / split_name
    files = sorted(split_dir.glob("*.parquet"))
    if not files:
        raise FileNotFoundError(
            f"No parquet files found for split '{split_name}' under {split_dir}."
        )
    return files


def iter_split_rows(data_dir: Path, split_name: str) -> Iterator[Any]:
    for parquet_path in parquet_files(data_dir, split_name):
        frame = pd.read_parquet(parquet_path)
        for row in frame.itertuples(index=False):
            yield row


def open_rgb_image(image_bytes: bytes) -> Image.Image:
    with Image.open(BytesIO(image_bytes)) as image:
        return image.convert("RGB")


def square_normalize(image: Image.Image) -> Image.Image:
    return ImageOps.fit(
        image,
        (SQUARE_SIZE, SQUARE_SIZE),
        method=Image.Resampling.BICUBIC,
        centering=(0.5, 0.5),
    )


def jpeg_roundtrip(image: Image.Image, quality: int) -> Image.Image:
    buffer = BytesIO()
    image.save(buffer, format="JPEG", quality=quality, optimize=False)
    buffer.seek(0)
    with Image.open(buffer) as encoded:
        return encoded.convert("RGB")


def resize_roundtrip(image: Image.Image, intermediate_size: int) -> Image.Image:
    return image.resize(
        (intermediate_size, intermediate_size),
        Image.Resampling.BICUBIC,
    ).resize((SQUARE_SIZE, SQUARE_SIZE), Image.Resampling.BICUBIC)


def robust_views(image: Image.Image) -> list[Image.Image]:
    return [
        image,
        image.filter(ImageFilter.GaussianBlur(radius=1.0)),
        resize_roundtrip(image, intermediate_size=96),
        jpeg_roundtrip(image, quality=75),
    ]


def radial_profile(array: np.ndarray, bins: int = SPECTRUM_BINS) -> np.ndarray:
    height, width = array.shape
    y, x = np.indices((height, width))
    center_y, center_x = height // 2, width // 2
    radius = np.sqrt((x - center_x) ** 2 + (y - center_y) ** 2)
    radius = radius / (radius.max() + 1e-8)
    features = []
    for bucket in range(bins):
        lo = bucket / bins
        hi = (bucket + 1) / bins
        mask = (radius >= lo) & (radius < hi)
        features.append(float(array[mask].mean()) if mask.any() else 0.0)
    return np.asarray(features, dtype=np.float32)


def compute_feature_vector(image: Image.Image, size_scalar: float) -> np.ndarray:
    rgb32 = (
        np.asarray(
            image.resize((32, 32), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    gray64 = (
        np.asarray(
            image.convert("L").resize((64, 64), Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
        / 255.0
    )
    gray_diffs_x = np.diff(gray64, axis=1)
    gray_diffs_y = np.diff(gray64, axis=0)
    gradients = np.sqrt(gray_diffs_x[:-1, :] ** 2 + gray_diffs_y[:, :-1] ** 2)
    column_diffs = np.abs(np.diff(gray64, axis=1))
    row_diffs = np.abs(np.diff(gray64, axis=0))
    spectrum = np.fft.fftshift(np.fft.fft2(gray64 - gray64.mean()))
    magnitude = np.log1p(np.abs(spectrum)).astype(np.float32)
    pooled_thumbnail = rgb32.reshape(8, 4, 8, 4, 3).mean(axis=(1, 3))

    features: list[float] = [size_scalar]
    features.extend(rgb32.mean(axis=(0, 1)).tolist())
    features.extend(rgb32.std(axis=(0, 1)).tolist())
    features.extend(np.percentile(gray64, [1, 5, 25, 50, 75, 95, 99]).tolist())
    features.extend(
        [
            float(gray64.std()),
            float(gradients.mean()),
            float(gradients.std()),
            float(np.percentile(gradients, 90)),
        ]
    )
    features.extend(
        [
            float(column_diffs[:, [7, 15, 23, 31, 39, 47, 55]].mean()),
            float(row_diffs[[7, 15, 23, 31, 39, 47, 55], :].mean()),
            float(column_diffs.mean()),
            float(row_diffs.mean()),
        ]
    )
    features.extend(radial_profile(magnitude).tolist())
    features.extend(pooled_thumbnail.reshape(-1).tolist())
    return np.asarray(features, dtype=np.float32)


def extract_task02_features(image_bytes: bytes) -> np.ndarray:
    image = square_normalize(open_rgb_image(image_bytes))
    return compute_feature_vector(image, size_scalar=len(image_bytes) / 1000.0)


def extract_task03_features(image_bytes: bytes) -> np.ndarray:
    base_image = square_normalize(open_rgb_image(image_bytes))
    view_features = [
        compute_feature_vector(view, size_scalar=0.0)
        for view in robust_views(base_image)
    ]
    return np.mean(view_features, axis=0).astype(np.float32)


def extract_raw_pixels(image_bytes: bytes) -> np.ndarray:
    """Returns C x H x W uint8 array at PIXEL_SIZE resolution for CNN input."""
    image = square_normalize(open_rgb_image(image_bytes))
    resized = image.resize((PIXEL_SIZE, PIXEL_SIZE), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.uint8)  # H x W x C
    return arr.transpose(2, 0, 1)  # C x H x W


def _augment_pixel_batch(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Random augmentation for a batch of uint8 C x H x W images. Returns float32 in [0,1]."""
    result = []
    for img_u8 in X:
        img = img_u8.astype(np.float32) / 255.0  # float32 [0,1], C x H x W
        if rng.random() < 0.5:
            img = img[:, :, ::-1].copy()
        factor = float(rng.uniform(0.85, 1.15))
        img = np.clip(img * factor, 0.0, 1.0)
        if rng.random() < 0.35:
            quality = int(rng.integers(45, 95))
            pil_img = Image.fromarray((img.transpose(1, 2, 0) * 255).astype(np.uint8))
            pil_img = jpeg_roundtrip(pil_img, quality)
            img = np.asarray(pil_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        if rng.random() < 0.25:
            radius = float(rng.uniform(0.3, 1.5))
            pil_img = Image.fromarray((img.transpose(1, 2, 0) * 255).astype(np.uint8))
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=radius))
            img = np.asarray(pil_img, dtype=np.float32).transpose(2, 0, 1) / 255.0
        result.append(img)
    return np.stack(result).astype(np.float32)


try:
    import torch.nn as _nn

    class TinyCNN(_nn.Module):
        """Module-level CNN so joblib can pickle it."""

        def __init__(self, k: int = 32) -> None:
            super().__init__()
            self.features = _nn.Sequential(
                _nn.Conv2d(3, k, 3, padding=1),
                _nn.BatchNorm2d(k),
                _nn.ReLU(inplace=True),
                _nn.Conv2d(k, k, 3, padding=1),
                _nn.BatchNorm2d(k),
                _nn.ReLU(inplace=True),
                _nn.MaxPool2d(2),
                _nn.Conv2d(k, 2 * k, 3, padding=1),
                _nn.BatchNorm2d(2 * k),
                _nn.ReLU(inplace=True),
                _nn.Conv2d(2 * k, 2 * k, 3, padding=1),
                _nn.BatchNorm2d(2 * k),
                _nn.ReLU(inplace=True),
                _nn.MaxPool2d(2),
                _nn.Conv2d(2 * k, 4 * k, 3, padding=1),
                _nn.BatchNorm2d(4 * k),
                _nn.ReLU(inplace=True),
                _nn.AdaptiveAvgPool2d(1),
            )
            self.classifier = _nn.Linear(4 * k, 2)

        def forward(self, x: Any) -> Any:
            return self.classifier(self.features(x).flatten(1))

except ImportError:
    TinyCNN = None  # type: ignore


def _build_tiny_cnn(k: int = 32) -> Any:
    """Build a TinyCNN nn.Module. Requires torch."""
    if TinyCNN is None:
        raise ImportError("torch is required for CNN training")
    return TinyCNN(k)


class CnnWrapper:
    """sklearn-compatible wrapper for a trained PyTorch CNN (binary classifier)."""

    def __init__(self, net: Any) -> None:
        self.net = net

    def predict_proba(self, X_raw: np.ndarray) -> np.ndarray:
        """X_raw: N x C x H x W uint8 array. Returns N x 2 probability matrix."""
        import torch
        import torch.nn.functional as F

        self.net.eval()
        X_f = X_raw.astype(np.float32) / 255.0
        all_probs: list[np.ndarray] = []
        with torch.no_grad():
            for i in range(0, len(X_f), 256):
                batch = torch.from_numpy(X_f[i : i + 256])
                logits = self.net(batch)
                all_probs.append(F.softmax(logits, dim=1).numpy())
        return np.vstack(all_probs).astype(np.float64)


def fit_cnn_model(
    raw_pixels: np.ndarray,
    binary_label: np.ndarray,
    budget: TimeBudget,
    augment: bool = False,
    epochs: int = 12,
    batch_size: int = 256,
) -> CnnWrapper:
    """Train a TinyCNN on raw pixels for binary AI-image detection."""
    import torch
    import torch.nn as nn
    import torch.optim as optim

    torch.manual_seed(RANDOM_STATE)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    torch.set_num_interop_threads(1)

    net = _build_tiny_cnn(k=32)
    binary = binary_label.astype(np.int64)
    n_real = int(np.sum(binary == 0))
    n_ai = int(np.sum(binary == 1))
    total = n_real + n_ai
    w_real = total / (2.0 * n_real) if n_real > 0 else 1.0
    w_ai = (total / (2.0 * n_ai) * 1.5) if n_ai > 0 else 1.5
    class_weight_tensor = torch.tensor([w_real, w_ai], dtype=torch.float32)

    optimizer = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss(weight=class_weight_tensor)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    N = len(raw_pixels)
    indices = np.arange(N)
    rng = np.random.default_rng(RANDOM_STATE)

    completed_epochs = 0
    for epoch in range(epochs):
        try:
            budget.checkpoint(f"cnn epoch {epoch + 1}/{epochs}")
        except TimeoutError:
            print(f"  CNN stopping early at epoch {epoch + 1} (budget exhausted)")
            break
        rng.shuffle(indices)
        net.train()
        for start in range(0, N, batch_size):
            batch_idx = indices[start : start + batch_size]
            X_batch = raw_pixels[batch_idx]
            y_batch = binary[batch_idx]
            if augment:
                X_f = _augment_pixel_batch(X_batch, rng)
            else:
                X_f = X_batch.astype(np.float32) / 255.0
            X_tensor = torch.from_numpy(X_f)
            y_tensor = torch.from_numpy(y_batch.copy())
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(net(X_tensor), y_tensor)
            loss.backward()
            optimizer.step()
        scheduler.step()
        completed_epochs += 1
        if (epoch + 1) % 3 == 0:
            print(f"  CNN epoch {epoch + 1}/{epochs} done")

    print(f"  CNN finished {completed_epochs} epoch(s)")
    return CnnWrapper(net)


def prepared_path(artifacts_dir: Path, task_name: str, split_name: str) -> Path:
    return artifacts_dir / "prepared" / task_name / f"{split_name}.npz"


def model_path(artifacts_dir: Path, task_name: str) -> Path:
    return artifacts_dir / "models" / task_name / "model.joblib"


def metrics_path(artifacts_dir: Path, task_name: str) -> Path:
    return artifacts_dir / "models" / task_name / "metrics.json"


def prediction_path(artifacts_dir: Path, task_name: str) -> Path:
    return artifacts_dir / task_name / "predictions.csv"


def save_prepared_split(
    output_path: Path,
    features: np.ndarray,
    raw_pixels: np.ndarray,
    source_class: np.ndarray,
    binary_label: np.ndarray,
) -> None:
    ensure_dir(output_path.parent)
    np.savez_compressed(
        output_path,
        prepared_version=np.asarray([PREPARED_VERSION], dtype=np.int32),
        X=features.astype(np.float32),
        X_raw=raw_pixels,
        y_source=source_class.astype(np.int8),
        y_binary=binary_label.astype(np.int8),
    )


def load_prepared_split(
    artifacts_dir: Path, task_name: str, split_name: str
) -> dict[str, np.ndarray]:
    path = prepared_path(artifacts_dir, task_name, split_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared split '{split_name}' for {task_name} not found at {path}. "
            "Run prepare.py first."
        )
    payload = np.load(path)
    version = int(payload["prepared_version"][0])
    if version != PREPARED_VERSION:
        raise RuntimeError(
            f"Prepared data version mismatch for {path}: expected {PREPARED_VERSION}, got {version}."
        )
    return {name: payload[name] for name in payload.files}


def binary_metrics(
    scores: np.ndarray, labels: np.ndarray, threshold: float
) -> dict[str, float]:
    predictions = (scores >= threshold).astype(np.int8)
    real_mask = labels == 0
    ai_mask = labels == 1
    false_positive_rate = (
        float(predictions[real_mask].mean()) if real_mask.any() else 0.0
    )
    recall_ai = float(predictions[ai_mask].mean()) if ai_mask.any() else 0.0
    accuracy = float((predictions == labels).mean())
    return {
        "threshold": float(threshold),
        "fpr_real": false_positive_rate,
        "recall_ai": recall_ai,
        "accuracy": accuracy,
    }


def calibrate_threshold(
    score_groups: list[np.ndarray],
    label_groups: list[np.ndarray],
    target_fpr: float,
) -> float:
    negative_scores = np.concatenate(
        [scores[labels == 0] for scores, labels in zip(score_groups, label_groups)]
    )
    thresholds = np.unique(np.concatenate(([0.0], np.sort(negative_scores), [1.0])))
    best_threshold = float(np.quantile(negative_scores, 1.0 - target_fpr))
    best_recall = -1.0

    for threshold in thresholds:
        metrics = [
            binary_metrics(scores, labels, float(threshold))
            for scores, labels in zip(score_groups, label_groups)
        ]
        if any(metric["fpr_real"] > target_fpr for metric in metrics):
            continue
        mean_recall = float(np.mean([metric["recall_ai"] for metric in metrics]))
        if mean_recall > best_recall:
            best_recall = mean_recall
            best_threshold = float(threshold)

    return best_threshold


def ai_scores(
    model: Any, features: np.ndarray, raw_pixels: np.ndarray | None = None
) -> np.ndarray:
    if isinstance(model, CnnWrapper):
        if raw_pixels is None:
            raise ValueError("CnnWrapper requires raw_pixels argument")
        probabilities = model.predict_proba(raw_pixels)
    else:
        probabilities = model.predict_proba(features)
    return 1.0 - probabilities[:, 0]


def task02_candidate_rank(candidate_metrics: dict[str, Any]) -> tuple[float, ...]:
    validation = candidate_metrics["validation"]
    calibration = candidate_metrics["calibration"]
    feasible = float(validation["fpr_real"] <= TARGET_FPR)
    return (
        feasible,
        validation["recall_ai"],
        -validation["fpr_real"],
        calibration["recall_ai"],
    )


def task03_candidate_rank(candidate_metrics: dict[str, Any]) -> tuple[float, ...]:
    validation = candidate_metrics["validation"]
    validation_augmented = candidate_metrics["validation_augmented"]
    feasible = float(
        validation["fpr_real"] <= TARGET_FPR
        and validation_augmented["fpr_real"] <= TARGET_FPR
    )
    return (
        feasible,
        validation_augmented["recall_ai"],
        validation["recall_ai"],
        -max(validation["fpr_real"], validation_augmented["fpr_real"]),
    )


def fit_candidate_models(
    features: np.ndarray,
    source_class: np.ndarray,
    budget: TimeBudget,
    raw_pixels: np.ndarray | None = None,
    binary_label: np.ndarray | None = None,
    task_name: str = "task02",
) -> dict[str, Any]:
    candidates: dict[str, Any] = {}

    hgb = HistGradientBoostingClassifier(
        max_depth=8,
        learning_rate=0.08,
        max_iter=350,
        min_samples_leaf=20,
        random_state=RANDOM_STATE,
    )
    budget.checkpoint("fit hgb_multiclass")
    hgb.fit(features, source_class)
    candidates["hgb_multiclass"] = hgb

    lr = make_pipeline(
        StandardScaler(),
        LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="lbfgs",
            random_state=RANDOM_STATE,
        ),
    )
    budget.checkpoint("fit lr_multiclass")
    lr.fit(features, source_class)
    candidates["lr_multiclass"] = lr

    candidates["avg_hgb_lr"] = ProbabilityAverager([hgb, lr])

    if raw_pixels is not None and binary_label is not None:
        try:
            augment = task_name == "task03"
            epochs = 12
            print(f"Training CNN ({epochs} epochs max, augment={augment}) ...")
            cnn = fit_cnn_model(
                raw_pixels, binary_label, budget, augment=augment, epochs=epochs
            )
            candidates["cnn"] = cnn
        except Exception as e:
            print(f"CNN training skipped: {e}")

    return candidates


def evaluate_candidates(
    candidates: dict[str, Any],
    calibration_groups: dict[str, dict[str, np.ndarray]],
    validation_groups: dict[str, dict[str, np.ndarray]],
    task_name: str,
) -> dict[str, Any]:
    results: dict[str, Any] = {}
    calibration_fpr = (
        TASK02_CALIBRATION_FPR if task_name == "task02" else TASK03_CALIBRATION_FPR
    )
    for candidate_name, model in candidates.items():
        calibration_scores = {
            split_name: ai_scores(model, payload["X"], payload.get("X_raw"))
            for split_name, payload in calibration_groups.items()
        }
        validation_scores = {
            split_name: ai_scores(model, payload["X"], payload.get("X_raw"))
            for split_name, payload in validation_groups.items()
        }
        threshold = calibrate_threshold(
            list(calibration_scores.values()),
            [payload["y_binary"] for payload in calibration_groups.values()],
            target_fpr=calibration_fpr,
        )
        metrics = {
            split_name: binary_metrics(
                scores,
                calibration_groups[split_name]["y_binary"],
                threshold,
            )
            for split_name, scores in calibration_scores.items()
        }
        metrics.update(
            {
                split_name: binary_metrics(
                    scores,
                    validation_groups[split_name]["y_binary"],
                    threshold,
                )
                for split_name, scores in validation_scores.items()
            }
        )
        results[candidate_name] = {
            "task_name": task_name,
            "candidate_name": candidate_name,
            "threshold": threshold,
            **metrics,
        }
    return results


def choose_best_candidate(
    results: dict[str, Any], task_name: str
) -> tuple[str, dict[str, Any]]:
    if task_name == "task02":
        winner_name = max(
            results, key=lambda name: task02_candidate_rank(results[name])
        )
    else:
        winner_name = max(
            results, key=lambda name: task03_candidate_rank(results[name])
        )
    return winner_name, results[winner_name]


def save_model_bundle(
    output_path: Path,
    model: Any,
    selected_metrics: dict[str, Any],
    task_name: str,
) -> None:
    ensure_dir(output_path.parent)
    bundle = {
        "prepared_version": PREPARED_VERSION,
        "task_name": task_name,
        "feature_mode": task_name,
        "threshold": float(selected_metrics["threshold"]),
        "selected_candidate": selected_metrics["candidate_name"],
        "metrics": selected_metrics,
        "model": model,
    }
    joblib.dump(bundle, output_path)


def load_model_bundle(artifacts_dir: Path, task_name: str) -> dict[str, Any]:
    path = model_path(artifacts_dir, task_name)
    if not path.exists():
        raise FileNotFoundError(
            f"Model for {task_name} not found at {path}. Run the training script first."
        )
    bundle = joblib.load(path)
    version = int(bundle["prepared_version"])
    if version != PREPARED_VERSION:
        raise RuntimeError(
            f"Model version mismatch at {path}: expected {PREPARED_VERSION}, got {version}."
        )
    return bundle


def prepare_split_features(
    data_dir: Path,
    split_name: str,
    budget: TimeBudget,
) -> PreparedSplitResult:
    task02_features: list[np.ndarray] = []
    task03_features: list[np.ndarray] = []
    raw_pixels_list: list[np.ndarray] = []
    source_classes: list[int] = []

    for index, row in enumerate(iter_split_rows(data_dir, split_name), start=1):
        if index % 128 == 0:
            budget.checkpoint(f"prepare {split_name}")
        task02_features.append(extract_task02_features(row.image))
        task03_features.append(extract_task03_features(row.image))
        raw_pixels_list.append(extract_raw_pixels(row.image))
        source_classes.append(int(row.source_class))

    source_class = np.asarray(source_classes, dtype=np.int8)
    binary_label = (source_class != 0).astype(np.int8)
    return (
        np.vstack(task02_features).astype(np.float32),
        np.vstack(task03_features).astype(np.float32),
        np.stack(raw_pixels_list),
        source_class,
    ), binary_label


def predict_split_to_csv(
    bundle: dict[str, Any],
    data_dir: Path,
    output_path: Path,
    budget: TimeBudget,
) -> None:
    is_cnn = isinstance(bundle["model"], CnnWrapper)
    extractor = (
        extract_task02_features
        if bundle["feature_mode"] == "task02"
        else extract_task03_features
    )
    rows: list[tuple[int, int]] = []

    for parquet_path in parquet_files(data_dir, "predict"):
        frame = pd.read_parquet(parquet_path)
        row_ids: list[int] = []
        features: list[np.ndarray] = []
        raw_pixels_list: list[np.ndarray] = []
        for index, row in enumerate(frame.itertuples(index=False), start=1):
            if index % 128 == 0:
                budget.checkpoint(f"predict {parquet_path.name}")
            img_bytes = bytes(memoryview(row.image))  # type: ignore
            row_ids.append(int(float(row.row_id)))  # type: ignore
            if is_cnn:
                raw_pixels_list.append(extract_raw_pixels(img_bytes))
            else:
                features.append(extractor(img_bytes))
        if is_cnn:
            X_raw = np.stack(raw_pixels_list)
            scores = ai_scores(bundle["model"], np.empty((0,), dtype=np.float32), X_raw)
        else:
            feature_matrix = np.vstack(features).astype(np.float32)
            scores = ai_scores(bundle["model"], feature_matrix)
        labels = (scores >= bundle["threshold"]).astype(np.int8)
        rows.extend(zip(row_ids, labels.tolist()))

    prediction_frame = pd.DataFrame(
        rows, columns=["row_id", "predicted_label"]
    ).sort_values("row_id")
    ensure_dir(output_path.parent)
    prediction_frame.to_csv(output_path, index=False)


def train_model(
    artifacts_dir: Path,
    task_name: str,
    budget: TimeBudget,
) -> dict[str, Any]:
    train_payload = load_prepared_split(artifacts_dir, task_name, "train")

    if task_name == "task02":
        calibration_groups = {
            "calibration": load_prepared_split(artifacts_dir, task_name, "calibration")
        }
        validation_groups = {
            "validation": load_prepared_split(artifacts_dir, task_name, "validation")
        }
    else:
        calibration_groups = {
            "calibration": load_prepared_split(artifacts_dir, task_name, "calibration"),
            "calibration_augmented": load_prepared_split(
                artifacts_dir, task_name, "calibration_augmented"
            ),
        }
        validation_groups = {
            "validation": load_prepared_split(artifacts_dir, task_name, "validation"),
            "validation_augmented": load_prepared_split(
                artifacts_dir, task_name, "validation_augmented"
            ),
        }

    candidates = fit_candidate_models(
        train_payload["X"],
        train_payload["y_source"],
        budget,
        raw_pixels=train_payload.get("X_raw"),
        binary_label=train_payload.get("y_binary"),
        task_name=task_name,
    )
    candidate_metrics = evaluate_candidates(
        candidates, calibration_groups, validation_groups, task_name
    )
    selected_name, selected_metrics = choose_best_candidate(
        candidate_metrics, task_name
    )

    save_model_bundle(
        model_path(artifacts_dir, task_name),
        candidates[selected_name],
        selected_metrics,
        task_name=task_name,
    )
    write_json(
        metrics_path(artifacts_dir, task_name),
        {
            "task_name": task_name,
            "selected_candidate": selected_name,
            "selected_metrics": selected_metrics,
            "all_candidates": candidate_metrics,
        },
    )
    return {
        "selected_candidate": selected_name,
        "selected_metrics": selected_metrics,
        "all_candidates": candidate_metrics,
    }


def summarize_training_data(data_dir: Path, budget: TimeBudget) -> dict[str, Any]:
    source_counter: Counter[int] = Counter()
    binary_counter: Counter[int] = Counter()
    size_counter: Counter[str] = Counter()
    bytes_by_binary: defaultdict[str, list[int]] = defaultdict(list)
    decoded_count = 0

    for index, row in enumerate(iter_split_rows(data_dir, "train"), start=1):
        if index % 128 == 0:
            budget.checkpoint("clean train summary")
        image = open_rgb_image(row.image)
        decoded_count += 1
        source_class = int(row.source_class)
        binary_label = int(source_class != 0)
        source_counter[source_class] += 1
        binary_counter[binary_label] += 1
        size_counter[f"{image.width}x{image.height}"] += 1
        bytes_by_binary[str(binary_label)].append(len(row.image))

    def describe(values: list[int]) -> dict[str, float]:
        series = np.asarray(values, dtype=np.float64)
        return {
            "min": float(series.min()),
            "p25": float(np.percentile(series, 25)),
            "median": float(np.percentile(series, 50)),
            "p75": float(np.percentile(series, 75)),
            "max": float(series.max()),
        }

    return {
        "decoded_images": decoded_count,
        "source_class_distribution": {
            str(k): int(v) for k, v in sorted(source_counter.items())
        },
        "binary_distribution": {
            str(k): int(v) for k, v in sorted(binary_counter.items())
        },
        "top_image_sizes": [
            {"size": size, "count": int(count)}
            for size, count in size_counter.most_common(12)
        ],
        "jpeg_byte_stats_by_binary_label": {
            label: describe(values) for label, values in sorted(bytes_by_binary.items())
        },
        "deterministic_cleaning_pipeline": [
            "Decode every sample to RGB and drop no rows unless decoding fails.",
            "Normalize all images with a center-crop square fit before feature extraction to remove train-only size shortcuts.",
            "Use fixed-resolution handcrafted features for CPU-friendly training and reproducible inference.",
            "Use byte-size metadata only for task02; remove that cue from task03 and average multiple transformed views for robustness.",
        ],
    }
