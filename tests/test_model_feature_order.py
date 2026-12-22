import unittest
import numpy as np
from customer_seg.predict import predict_customer_clusters

class NamedScaler:
    feature_names_in_ = ["Frequency", "Monetary", "Recency"]
    def transform(self, values):
        return values.to_numpy() * 10

class NamedModel:
    feature_names_in_ = ["Recency", "Frequency", "Monetary"]
    def predict(self, values):
        assert list(values.columns) == self.feature_names_in_
        np.testing.assert_array_equal(values.to_numpy(), [[10, 20, 30]])
        return [1]

class ModelSchemaTests(unittest.TestCase):
    def test_model_receives_fitted_order(self):
        self.assertEqual(predict_customer_clusters(NamedModel(), NamedScaler(), [(1, 2, 3)]), [1])

    def test_unknown_model_feature_rejected(self):
        model = NamedModel()
        model.feature_names_in_ = ["Recency", "Frequency", "Other"]
        with self.assertRaisesRegex(ValueError, "Model feature names"):
            predict_customer_clusters(model, NamedScaler(), [(1, 2, 3)])
