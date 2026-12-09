"""Predict segments from a local RFM CSV without echoing customer fields."""
import argparse
import csv
import sys
from pathlib import Path

from .loaders import LoaderError, load_data, load_models
from .predict import CLUSTER_LABELS, RFM_COLUMNS, predict_customer_clusters


def batch_predictions(csv_path, model, scaler):
    features = load_data(csv_path).loc[:, list(RFM_COLUMNS)]
    rows = features.itertuples(index=False, name=None)
    return predict_customer_clusters(model, scaler, rows)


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
    args = parser.parse_args(argv)
    try:
        model, scaler = load_models(args.model, args.scaler)
        clusters = batch_predictions(args.input_csv, model, scaler)
    except (LoaderError, ValueError) as exc:
        parser.error(str(exc))
    write_results(sys.stdout, clusters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
