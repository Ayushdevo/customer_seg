"""Predict segments from a local RFM CSV without echoing customer fields."""
import argparse
import csv
import json
from collections import Counter
import sys
from pathlib import Path

from .loaders import LoaderError, load_data, load_models
from .predict import CLUSTER_LABELS, RFM_COLUMNS, predict_customer_clusters


def batch_predictions(csv_path, model, scaler, *, transform="log1p"):
    features = load_data(csv_path).loc[:, list(RFM_COLUMNS)]
    rows = features.itertuples(index=False, name=None)
    return predict_customer_clusters(model, scaler, rows, transform=transform)


def write_results(stream, clusters):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("input_row", "cluster", "label"))
    writer.writerows((i, cluster, CLUSTER_LABELS[cluster])
                     for i, cluster in enumerate(clusters, 1))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--model", default="models/kmeans_model.pkl", help="Trusted fitted model")
    parser.add_argument("--scaler", default="models/rfm_scaler.pkl", help="Trusted fitted scaler")
    parser.add_argument("--output", type=Path, help="Write to a new file instead of standard output")
    parser.add_argument("--summary", action="store_true", help="Write aggregate cluster counts instead of row-level output")
    parser.add_argument("--transform", choices=("log1p", "none"), default="log1p",
                        help="Use none only for already transformed data or a raw-feature scaler")
    args = parser.parse_args(argv)
    try:
        model, scaler = load_models(args.model, args.scaler)
        clusters = batch_predictions(args.input_csv, model, scaler, transform=args.transform)
    except (LoaderError, ValueError) as exc:
        parser.error(str(exc))
    def write(stream):
        if args.summary:
            counts = Counter(clusters)
            summary = {"rows": len(clusters), "clusters": [
                {"cluster": c, "label": label, "count": counts[c]} for c, label in CLUSTER_LABELS.items()
            ]}
            stream.write(json.dumps(summary, indent=2) + "\n")
        else:
            write_results(stream, clusters)

    if args.output is None:
        write(sys.stdout)
    else:
        created = False
        try:
            with args.output.open("x", encoding="utf-8", newline="") as stream:
                created = True
                write(stream)
        except OSError as exc:
            if created:
                try:
                    args.output.unlink()
                except OSError as cleanup_error:
                    parser.error(f"Unable to write output; partial file could not be removed: {cleanup_error}")
            parser.error(f"Unable to create output: {exc}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
