import unittest
from types import SimpleNamespace
from customer_seg.predict import predict_customer_clusters


class ScalerMetadataTypesTest(unittest.TestCase):
    def test_invalid_metadata_is_rejected_without_inference(self):
        for names in (None, 3, 'ABC', [['Recency'], 'Frequency', 'Monetary']):
            with self.subTest(names=names), self.assertRaisesRegex(ValueError, "Scaler feature names"):
                predict_customer_clusters(None, SimpleNamespace(feature_names_in_=names), [(1, 2, 3)])

    def test_reordered_schema_is_supported(self):
        scaler = SimpleNamespace(feature_names_in_=['Monetary','Recency','Frequency'],
            transform=lambda features: features.to_numpy())
        model = SimpleNamespace(predict=lambda features: [0 if features[0, 0] == 3 else 1])
        self.assertEqual(predict_customer_clusters(model, scaler, [(1, 2, 3)]), [0])
