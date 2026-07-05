from __future__ import annotations

from common import (
    TimeBudget,
    build_parser,
    prepare_split_features,
    prepared_path,
    save_prepared_split,
    write_json,
)

PREPARED_SPLITS = [
    "train",
    "calibration",
    "validation",
    "calibration_augmented",
    "validation_augmented",
]


def main() -> None:
    parser = build_parser("Prepare deterministic features for tasks 02 and 03.", 600)
    args = parser.parse_args()
    budget = TimeBudget(timeout_seconds=args.timeout_seconds)
    summary: dict[str, dict[str, int]] = {}

    for split_name in PREPARED_SPLITS:
        (task02_features, task03_features, raw_pixels, source_class), binary_label = (
            prepare_split_features(
                args.data_dir,
                split_name,
                budget,
            )
        )
        save_prepared_split(
            prepared_path(args.artifacts_dir, "task02", split_name),
            task02_features,
            raw_pixels,
            source_class,
            binary_label,
        )
        save_prepared_split(
            prepared_path(args.artifacts_dir, "task03", split_name),
            task03_features,
            raw_pixels,
            source_class,
            binary_label,
        )
        summary[split_name] = {
            "rows": int(task02_features.shape[0]),
            "task02_feature_dim": int(task02_features.shape[1]),
            "task03_feature_dim": int(task03_features.shape[1]),
        }
        print(f"Prepared {split_name}: {task02_features.shape[0]} rows")

    write_json(args.artifacts_dir / "prepared" / "summary.json", summary)
    print(
        "Wrote prepared feature summary to",
        args.artifacts_dir / "prepared" / "summary.json",
    )


if __name__ == "__main__":
    main()
