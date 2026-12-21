import unittest
from unittest.mock import Mock
from customer_seg.predict import predict_customer_clusters

class OrderedRFMTests(unittest.TestCase):
    def test_unordered_or_hidden_values_never_reach_scaler(self):
        import numpy as np
        model, scaler = Mock(), Mock()
        for row in ({1, 2, 3}, frozenset([1, 2, 3]), np.ma.array([1, 2, 3], mask=[0, 1, 0])):
            with self.subTest(row=row), self.assertRaises(ValueError):
                predict_customer_clusters(model, scaler, [row])
        scaler.transform.assert_not_called()

    def test_unordered_feature_names_are_not_silently_used(self):
        for names in ({"Recency", "Frequency", "Monetary"}, {"Recency": 1, "Frequency": 2, "Monetary": 3}):
            scaler = Mock(feature_names_in_=names)
            with self.assertRaisesRegex(ValueError, "Scaler feature names"):
                predict_customer_clusters(Mock(), scaler, [[1, 2, 3]])
            scaler.transform.assert_not_called()
