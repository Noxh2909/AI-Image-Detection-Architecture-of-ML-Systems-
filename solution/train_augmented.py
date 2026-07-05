from __future__ import annotations

from common import TimeBudget, build_parser, train_model


def main() -> None:
    parser = build_parser("Train and calibrate the task03 robust model.", 1800)
    args = parser.parse_args()
    budget = TimeBudget(timeout_seconds=args.timeout_seconds)
    result = train_model(args.artifacts_dir, task_name="task03", budget=budget)
    print("Selected candidate:", result["selected_candidate"])
    print("Validation metrics:", result["selected_metrics"]["validation"])
    print(
        "Validation augmented metrics:",
        result["selected_metrics"]["validation_augmented"],
    )


if __name__ == "__main__":
    main()
