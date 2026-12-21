import unittest
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
from customer_seg.predict import predict_customer_clusters

class MixedScalerOutputTests(unittest.TestCase):
    def test_mixed_boolean_values_are_not_promoted_to_numbers(self):
        for bad in ([[True, 2, 3]], [[1.2, np.bool_(False), 3]]):
            scaler = SimpleNamespace(transform=lambda _: bad)
            model = Mock()
            with self.assertRaisesRegex(ValueError, "Scaler could not transform"):
                predict_customer_clusters(model, scaler, [[1, 2, 3]])
            model.predict.assert_not_called()
