from __future__ import annotations

from common import (
    TimeBudget,
    build_parser,
    load_model_bundle,
    prediction_path,
    predict_split_to_csv,
)


def main() -> None:
    parser = build_parser("Run task03 inference on the predict split.", 600)
    args = parser.parse_args()
    budget = TimeBudget(timeout_seconds=args.timeout_seconds)
    bundle = load_model_bundle(args.artifacts_dir, task_name="task03")
    output_path = prediction_path(args.artifacts_dir, "task03")
    predict_split_to_csv(bundle, args.data_dir, output_path, budget)
    print("Wrote predictions to", output_path)


if __name__ == "__main__":
    main()
