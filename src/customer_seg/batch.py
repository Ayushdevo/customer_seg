"""Predict segments from a local RFM CSV without echoing customer fields."""
import argparse
import csv
import json
from collections import Counter
from numbers import Integral
import sys
from pathlib import Path

from .loaders import LoaderError, load_data, load_models
from .predict import CLUSTER_LABELS, RFM_COLUMNS, predict_customer_clusters, validate_numeric_input


def batch_predictions(csv_path, model, scaler, *, transform="log1p"):
    features = load_data(csv_path).loc[:, list(RFM_COLUMNS)]
    rows = features.itertuples(index=False, name=None)
    return predict_customer_clusters(model, scaler, rows, transform=transform)


def write_results(stream, clusters):
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("input_row", "cluster", "label"))
    writer.writerows((i, cluster, CLUSTER_LABELS[cluster])
                     for i, cluster in enumerate(clusters, 1))


def summarize_segment_features(features, clusters, *, min_size=20):
    """Aggregate the observed inputs, not inferred customer characteristics."""
    if isinstance(min_size, bool) or not isinstance(min_size, Integral) or min_size < 2:
        raise ValueError("Minimum segment size must be an integer of at least two")
    if not len(features) or len(features) != len(clusters):
        raise ValueError("Segment profiles require aligned, nonempty feature rows")
    rows = {cluster: [] for cluster in CLUSTER_LABELS}
    for cluster, row in zip(clusters, features.loc[:, list(RFM_COLUMNS)].itertuples(index=False, name=None)):
        if isinstance(cluster, bool) or not isinstance(cluster, Integral) or cluster not in rows:
            raise ValueError("Segment profiles received an invalid cluster label")
        rows[cluster].append([float(validate_numeric_input(value, name)) for name, value in zip(RFM_COLUMNS, row)])

    def median(values):
        ordered = sorted(values)
        middle = len(ordered) // 2
        if len(ordered) % 2:
            return ordered[middle]
        lower, upper = ordered[middle - 1], ordered[middle]
        return lower + (upper - lower) / 2

    result = []
    for cluster, label in CLUSTER_LABELS.items():
        group = rows[cluster]
        result.append({"cluster": cluster, "label": label, "count": len(group),
                       "median_input_features": ({name: median([row[i] for row in group])
                           for i, name in enumerate(RFM_COLUMNS)} if len(group) >= min_size else None)})
    return {"rows": len(clusters), "minimum_segment_size": int(min_size), "clusters": result,
            "note": "Descriptive input medians only, not a privacy guarantee or model validation."}


def compare_segment_distributions(current, reference):
    """Compare empirical segment proportions for two nonempty batches."""
    if not current or not reference:
        raise ValueError("Distribution comparison requires two nonempty batches")
    for label in (*current, *reference):
        if isinstance(label, bool) or not isinstance(label, Integral) or label not in CLUSTER_LABELS:
            raise ValueError("Distribution comparison received unknown cluster labels")
    counts, previous = Counter(current), Counter(reference)
    clusters = []
    for cluster, label in CLUSTER_LABELS.items():
        current_share = counts[cluster] / len(current)
        reference_share = previous[cluster] / len(reference)
        clusters.append({"cluster": cluster, "label": label,
                         "current_count": counts[cluster], "reference_count": previous[cluster],
                         "current_share": current_share, "reference_share": reference_share,
                         "change_percentage_points": 100 * (current_share - reference_share)})
    return {"current_rows": len(current), "reference_rows": len(reference), "clusters": clusters,
            "total_variation_distance": 0.5 * sum(
                abs(row["current_share"] - row["reference_share"]) for row in clusters)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("input_csv", type=Path)
    parser.add_argument("--model", default="models/kmeans_model.pkl", help="Trusted fitted model")
    parser.add_argument("--scaler", default="models/rfm_scaler.pkl", help="Trusted fitted scaler")
    parser.add_argument("--output", type=Path, help="Write to a new file instead of standard output")
    parser.add_argument("--summary", action="store_true", help="Write aggregate cluster counts instead of row-level output")
    parser.add_argument("--transform", choices=("log1p", "none"), default="log1p",
                        help="Use none only for already transformed data or a raw-feature scaler")
    parser.add_argument("--reference-csv", type=Path, help="With --summary, compare against a separate batch using the same model")
    parser.add_argument("--profile-summary", action="store_true", help="Show input feature medians by segment; requires --summary")
    parser.add_argument("--min-segment-size", type=int, default=20, help="Suppress medians below this segment count")
    args = parser.parse_args(argv)
    if args.profile_summary and (not args.summary or args.reference_csv is not None):
        parser.error("--profile-summary requires --summary and cannot be combined with --reference-csv")
    if args.reference_csv is not None and not args.summary:
        parser.error("--reference-csv requires --summary")
    try:
        model, scaler = load_models(args.model, args.scaler)
        profile = None
        if args.profile_summary:
            features = load_data(args.input_csv).loc[:, list(RFM_COLUMNS)]
            clusters = predict_customer_clusters(model, scaler, features.itertuples(index=False, name=None), transform=args.transform)
            profile = summarize_segment_features(features, clusters, min_size=args.min_segment_size)
        else:
            clusters = batch_predictions(args.input_csv, model, scaler, transform=args.transform)
        comparison = None
        if args.reference_csv is not None:
            reference = batch_predictions(args.reference_csv, model, scaler, transform=args.transform)
            comparison = compare_segment_distributions(clusters, reference)
    except (LoaderError, ValueError) as exc:
        parser.error(str(exc))
    def write(stream):
        if profile is not None:
            stream.write(json.dumps(profile, indent=2, allow_nan=False) + "\n")
        elif comparison is not None:
            stream.write(json.dumps(comparison, indent=2, allow_nan=False) + "\n")
        elif args.summary:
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
