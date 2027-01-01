import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import numpy as np
from customer_seg.batch import compare_segment_distributions, main

class SegmentDistributionComparisonTests(unittest.TestCase):
    def test_total_variation_and_inactive_clusters(self):
        report = compare_segment_distributions([0,0,1,1], [1,2])
        self.assertEqual(report["current_rows"], 4)
        self.assertEqual(report["reference_rows"], 2)
        self.assertEqual(report["total_variation_distance"], .5)
        self.assertEqual([c["change_percentage_points"] for c in report["clusters"]], [50,0,-50])
        self.assertEqual(compare_segment_distributions([0,1],[0,0,1,1])["total_variation_distance"],0)
        for current, reference in (
            ([], [0]),
            ([0], []),
            ([99], [0]),
            ([True], [0]),
            ([0], [False]),
            ([0.0], [0]),
        ):
            with self.assertRaises(ValueError):
                compare_segment_distributions(current, reference)

    def test_cli_uses_same_model_for_both_local_batches_and_only_outputs_aggregates(self):
        class IdentityScaler:
            def transform(self, values): return values
        class TinyModel:
            def predict(self, values): return np.asarray(values)[:,0].astype(int)
        with tempfile.TemporaryDirectory() as folder:
            current, reference = Path(folder) / "current.csv", Path(folder) / "ref.csv"
            current.write_text("Recency,Frequency,Monetary,PrivateName\n0,1,2,example\n1,2,3,secret\n")
            reference.write_text("Recency,Frequency,Monetary\n2,2,3\n")
            with patch("customer_seg.batch.load_models", return_value=(TinyModel(),IdentityScaler())), contextlib.redirect_stdout(io.StringIO()) as stream:
                self.assertEqual(main([str(current), "--summary", "--reference-csv", str(reference), "--transform", "none"]),0)
            report = json.loads(stream.getvalue())
            self.assertEqual(report["total_variation_distance"],1)
            self.assertNotIn("secret",stream.getvalue())
