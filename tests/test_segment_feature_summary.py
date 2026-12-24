import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch,Mock
import numpy as np
import pandas as pd
from customer_seg.batch import summarize_segment_features,main

class SegmentFeatureSummaryTests(unittest.TestCase):
    def test_observed_medians_and_small_segment_suppression(self):
        data=pd.DataFrame({"Recency":[2,4,6],"Frequency":[1,3,9],"Monetary":[10,30,90],"PrivateID":["a","b","c"]})
        report=summarize_segment_features(data,[0,0,1],min_size=2)
        self.assertEqual(report["clusters"][0]["median_input_features"],{"Recency":3,"Frequency":2,"Monetary":20})
        self.assertIsNone(report["clusters"][1]["median_input_features"])
        self.assertNotIn("PrivateID",str(report))
        extreme=pd.DataFrame({"Recency":[1e308,1e308],"Frequency":[1,3],"Monetary":[1,3]})
        self.assertEqual(summarize_segment_features(extreme,[0,0],min_size=2)["clusters"][0]["median_input_features"]["Recency"],1e308)
    def test_cli_profile_summary_uses_predicted_clusters(self):
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/"input.csv"
            path.write_text("Recency,Frequency,Monetary\n1,2,3\n2,4,6\n")
            model,scaler=Mock(spec=["predict"]),Mock(spec=["transform"])
            model.predict.return_value=np.array([0,0])
            scaler.transform.side_effect=lambda values: values
            with patch("customer_seg.batch.load_models",return_value=(model,scaler)), contextlib.redirect_stdout(io.StringIO()) as out:
                self.assertEqual(main([str(path),"--summary","--profile-summary","--min-segment-size","2"]),0)
            result=json.loads(out.getvalue())
            self.assertEqual(result["clusters"][0]["median_input_features"]["Frequency"],3)
