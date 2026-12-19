import unittest

import numpy as np

from customer_seg.predict import predict_customer_clusters


class Scale:
    def transform(self, values):
        return values


class Model:
    def __init__(self, labels):
        self.labels = labels

    def predict(self, values):
        return self.labels


class ClusterLabelTypeTest(unittest.TestCase):
    def test_batch_rejects_boolean_mixed_with_valid_numeric_label(self):
        for labels in ([True, 0], [0, np.bool_(False)]):
            with self.subTest(labels=labels), self.assertRaisesRegex(ValueError, "finite integer"):
                predict_customer_clusters(Model(labels), Scale(), [(1, 2, 3)] * 2)

    def test_numeric_numpy_labels_preserve_row_order(self):
        labels = np.array([2, 0], dtype=np.int64)
        self.assertEqual(predict_customer_clusters(Model(labels), Scale(), [(1, 2, 3)] * 2),
                         [2, 0])
