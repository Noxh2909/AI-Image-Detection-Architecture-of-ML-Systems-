from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import os
import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
solution_dir = os.path.join(current_dir, "solution")
sys.path.insert(0,solution_dir)
from common import (
    CnnWrapper,
    TimeBudget,
    build_parser,
    ensure_dir,
    extract_raw_pixels,
    iter_split_rows,
    load_model_bundle,
)


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
        if bold
        else "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


FONT_TITLE = _font(22, bold=True)
FONT_LABEL = _font(16)
FONT_SMALL = _font(13)


def _open_image(image_bytes: bytes, size: int = 192) -> Image.Image:
    with Image.open(BytesIO(image_bytes)) as image:
        return image.convert("RGB").resize((size, size), Image.Resampling.BICUBIC)


def _tensor_from_bytes(image_bytes: bytes) -> Any:
    import torch

    pixels = extract_raw_pixels(image_bytes).astype(np.float32) / 255.0
    return torch.from_numpy(pixels).unsqueeze(0)


def _cnn_probability(net: Any, tensor: Any, class_index: int) -> float:
    import torch

    net.eval()
    with torch.no_grad():
        return float(torch.softmax(net(tensor), dim=1)[0, class_index].item())


def _heatmap_image(values: np.ndarray, size: int = 192) -> Image.Image:
    values = values.astype(np.float32)
    values = (values - values.min()) / (values.max() - values.min() + 1e-8)
    red = (255 * values).astype(np.uint8)
    green = (180 * (1.0 - np.abs(values - 0.55) / 0.55).clip(0, 1)).astype(np.uint8)
    blue = (255 * (1.0 - values)).astype(np.uint8)
    rgb = np.stack([red, green, blue], axis=-1)
    return Image.fromarray(rgb, mode="RGB").resize((size, size), Image.Resampling.BICUBIC)


def _draw_text(draw: ImageDraw.ImageDraw, xy: tuple[int, int], text: str, font: ImageFont.ImageFont) -> None:
    draw.text(xy, text, fill=(35, 38, 45), font=font)


def _save_panel(
    output_path: Path,
    title: str,
    panels: list[tuple[Image.Image, str]],
    columns: int,
) -> None:
    cell_w, cell_h = 220, 250
    rows = int(np.ceil(len(panels) / columns))
    image = Image.new("RGB", (columns * cell_w + 40, rows * cell_h + 80), "white")
    draw = ImageDraw.Draw(image)
    _draw_text(draw, (24, 22), title, FONT_TITLE)
    for idx, (panel, label) in enumerate(panels):
        row, col = divmod(idx, columns)
        x = 20 + col * cell_w
        y = 70 + row * cell_h
        image.paste(panel, (x + 14, y))
        draw.rectangle((x + 14, y, x + 206, y + 192), outline=(205, 211, 220), width=1)
        _draw_text(draw, (x + 14, y + 202), label, FONT_LABEL)
    ensure_dir(output_path.parent)
    image.save(output_path)


class Explainer:
    def __init__(self, artifacts_dir: Path, task_name: str, data_dir: Path, budget: TimeBudget) -> None:
        self.task_name = task_name
        self.bundle = load_model_bundle(artifacts_dir, task_name)
        self.output_dir = ensure_dir(artifacts_dir / task_name / "explanation")
        self.data_dir = data_dir
        self.budget = budget
        self.samples = self._load_reference_samples()

    def _load_reference_samples(self) -> dict[str, bytes]:
        samples: dict[str, bytes] = {}
        for index, row in enumerate(iter_split_rows(self.data_dir, "validation"), start=1):
            if index % 128 == 0:
                self.budget.checkpoint(f"load {self.task_name} explanation samples")
            label = int(row.source_class != 0)
            if label == 0 and "real" not in samples:
                samples["real"] = bytes(memoryview(row.image))
            elif label == 1 and "ai" not in samples:
                samples["ai"] = bytes(memoryview(row.image))
            if "real" in samples and "ai" in samples:
                return samples
        raise RuntimeError("Could not find both real and AI validation samples.")

    def _require_cnn(self) -> Any | None:
        model = self.bundle["model"]
        if not isinstance(model, CnnWrapper):
            summary = {
                "task_name": self.task_name,
                "selected_candidate": self.bundle.get("selected_candidate"),
                "status": "skipped",
                "reason": "Gradient and pixel-occlusion explanations require the selected CNN model.",
            }
            self._write_json("explanation_summary.json", summary)
            print(f"{self.task_name}: explanation skipped for non-CNN model")
            return None
        return model.net

    def _write_json(self, filename: str, payload: dict[str, Any]) -> None:
        path = self.output_dir / filename
        with path.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)

    def explain_with_gradients(self) -> None:
        import torch

        net = self._require_cnn()
        if net is None:
            return

        panels: list[tuple[Image.Image, str]] = []
        for key, true_label, target_class in [("real", "real", 0), ("ai", "AI", 1)]:
            tensor = _tensor_from_bytes(self.samples[key])
            tensor.requires_grad_(True)
            net.zero_grad(set_to_none=True)
            logits = net(tensor)
            score = torch.softmax(logits, dim=1)[0, target_class]
            score.backward()
            saliency = tensor.grad.detach().abs().squeeze(0).max(dim=0)[0].numpy()
            panels.append((_open_image(self.samples[key]), f"Original {true_label}"))
            panels.append(
                (
                    _heatmap_image(saliency),
                    f"Saliency {true_label}, p={float(score.detach()):.3f}",
                )
            )

        _save_panel(
            self.output_dir / "explain_with_gradients.png",
            f"{self.task_name}: gradient saliency",
            panels,
            columns=2,
        )

    def explain_with_occlusion(self, stride: int = 6, window_size: int = 14) -> None:
        net = self._require_cnn()
        if net is None:
            return

        panels: list[tuple[Image.Image, str]] = []
        for key, true_label, target_class in [("real", "real", 0), ("ai", "AI", 1)]:
            tensor = _tensor_from_bytes(self.samples[key])
            _, _, height, width = tensor.shape
            baseline = _cnn_probability(net, tensor, target_class)
            heatmap = np.zeros((height, width), dtype=np.float32)

            for y in range(0, height - window_size + 1, stride):
                for x in range(0, width - window_size + 1, stride):
                    occluded = tensor.clone()
                    occluded[:, :, y : y + window_size, x : x + window_size] = 0.0
                    probability = _cnn_probability(net, occluded, target_class)
                    importance = max(0.0, baseline - probability)
                    heatmap[y : y + window_size, x : x + window_size] = np.maximum(
                        heatmap[y : y + window_size, x : x + window_size], importance
                    )

            panels.append((_open_image(self.samples[key]), f"Original {true_label}"))
            panels.append((_heatmap_image(heatmap), f"Occlusion {true_label}, p={baseline:.3f}"))

        _save_panel(
            self.output_dir / "explain_with_occlusion.png",
            f"{self.task_name}: occlusion sensitivity",
            panels,
            columns=2,
        )

    def explain_with_perturbation(self) -> None:
        import torch

        net = self._require_cnn()
        if net is None:
            return

        base = _tensor_from_bytes(self.samples["ai"])
        rng = torch.Generator().manual_seed(42)
        panels: list[tuple[Image.Image, str]] = []
        for level in [0.0, 0.1, 0.3, 0.6]:
            noise = torch.randn(base.shape, generator=rng) * level
            perturbed = (base + noise).clamp(0.0, 1.0)
            ai_probability = _cnn_probability(net, perturbed, 1)
            arr = (perturbed.squeeze(0).permute(1, 2, 0).numpy() * 255).astype(np.uint8)
            panels.append(
                (
                    Image.fromarray(arr, mode="RGB").resize((192, 192), Image.Resampling.BICUBIC),
                    f"Noise {level:.1f}, p(AI)={ai_probability:.3f}",
                )
            )

        _save_panel(
            self.output_dir / "explain_with_perturbation.png",
            f"{self.task_name}: perturbation sensitivity",
            panels,
            columns=4,
        )

    def explain_with_fp_fn(self, limit: int = 3) -> None:
        net = self._require_cnn()
        if net is None:
            return

        threshold = float(self.bundle["threshold"])
        false_positives: list[tuple[float, bytes]] = []
        false_negatives: list[tuple[float, bytes]] = []
        counts = {"false_positive": 0, "false_negative": 0, "real": 0, "ai": 0}

        for index, row in enumerate(iter_split_rows(self.data_dir, "validation"), start=1):
            if index % 128 == 0:
                self.budget.checkpoint(f"scan {self.task_name} errors")
            image_bytes = bytes(memoryview(row.image))
            label = int(row.source_class != 0)
            counts["ai" if label == 1 else "real"] += 1
            ai_probability = _cnn_probability(net, _tensor_from_bytes(image_bytes), 1)
            predicted = int(ai_probability >= threshold)
            if predicted == 1 and label == 0:
                counts["false_positive"] += 1
                false_positives.append((ai_probability, image_bytes))
            elif predicted == 0 and label == 1:
                counts["false_negative"] += 1
                false_negatives.append((ai_probability, image_bytes))

        false_positives.sort(key=lambda item: item[0], reverse=True)
        false_negatives.sort(key=lambda item: item[0])
        panels: list[tuple[Image.Image, str]] = []
        for score, image_bytes in false_positives[:limit]:
            panels.append((_open_image(image_bytes), f"FP p(AI)={score:.3f}"))
        for score, image_bytes in false_negatives[:limit]:
            panels.append((_open_image(image_bytes), f"FN p(AI)={score:.3f}"))

        if panels:
            _save_panel(
                self.output_dir / "explain_with_fp_fn.png",
                f"{self.task_name}: validation error examples",
                panels,
                columns=limit,
            )

        self._write_json(
            "explanation_summary.json",
            {
                "task_name": self.task_name,
                "selected_candidate": self.bundle.get("selected_candidate"),
                "threshold": threshold,
                "validation_counts": counts,
                "outputs": [
                    "explain_with_gradients.png",
                    "explain_with_occlusion.png",
                    "explain_with_perturbation.png",
                    "explain_with_fp_fn.png",
                ],
            },
        )


def main() -> None:
    parser = build_parser("Generate task04 explainability artifacts.", 600)
    args = parser.parse_args()
    budget = TimeBudget(timeout_seconds=args.timeout_seconds)
    for task_name in ["task02", "task03"]:
        explainer = Explainer(args.artifacts_dir, task_name, args.data_dir, budget)
        explainer.explain_with_gradients()
        explainer.explain_with_occlusion()
        explainer.explain_with_perturbation()
        explainer.explain_with_fp_fn()
        print("Wrote explanations to", args.artifacts_dir / task_name / "explanation")


if __name__ == "__main__":
    main()
