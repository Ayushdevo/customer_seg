from __future__ import annotations

import argparse
import json

from .predict import CLUSTER_LABELS, predict_customer_cluster, validate_numeric_input
from .loaders import LoaderError, load_models


def build_argument_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Customer segmentation CLI", allow_abbrev=False)
    parser.add_argument("--recency", type=float, required=True, help="Days since the customer's last purchase")
    parser.add_argument("--frequency", type=float, required=True, help="Total number of purchases")
    parser.add_argument("--monetary", type=float, required=True, help="Total spend in USD")
    parser.add_argument("--model", default="models/kmeans_model.pkl", help="Trusted fitted model artifact")
    parser.add_argument("--scaler", default="models/rfm_scaler.pkl", help="Trusted fitted RFM scaler")
    parser.add_argument("--transform", choices=("log1p", "none"), default="log1p",
                        help="Use none for already transformed inputs or a raw-feature scaler")
    parser.add_argument("--json", action="store_true", help="Print machine-readable prediction JSON")
    return parser


def run_cli(argv: list[str] | None = None) -> int:
    parser = build_argument_parser()
    args = parser.parse_args(argv)

    try:
        values = (
            validate_numeric_input(args.recency, "Recency"),
            validate_numeric_input(args.frequency, "Frequency"),
            validate_numeric_input(args.monetary, "Monetary"),
        )
        model, scaler = load_models(args.model, args.scaler)
        cluster = predict_customer_cluster(model, scaler, *values, transform=args.transform)
    except (LoaderError, ValueError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps({"cluster": cluster, "label": CLUSTER_LABELS[cluster]}))
    else:
        print(f"Cluster {cluster}: {CLUSTER_LABELS[cluster]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_cli())
