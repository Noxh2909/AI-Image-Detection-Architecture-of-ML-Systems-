from __future__ import annotations

from common import TimeBudget, build_parser, summarize_training_data, write_json


def main() -> None:
    parser = build_parser(
        "Explore the dataset and summarize deterministic cleaning decisions.", 600
    )
    args = parser.parse_args()
    budget = TimeBudget(timeout_seconds=args.timeout_seconds)
    summary = summarize_training_data(args.data_dir, budget)
    write_json(args.artifacts_dir / "clean" / "summary.json", summary)
    print("Wrote cleaning summary to", args.artifacts_dir / "clean" / "summary.json")


if __name__ == "__main__":
    main()
