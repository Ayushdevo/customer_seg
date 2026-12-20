import unittest
from types import SimpleNamespace
from customer_seg.predict import predict_customer_clusters


class PositionalRfmRowsTest(unittest.TestCase):
    def test_mapping_keys_and_bytes_must_not_become_customer_metrics(self):
        for row in ({1: 4, 2: 5, 3: 6}, b'123', '123'):
            with self.subTest(row=row), self.assertRaisesRegex(ValueError, "Row 1: expected three RFM features"):
                predict_customer_clusters(None, None, [row])

    def test_tuple_and_list_are_positional_rows(self):
        model = SimpleNamespace(predict=lambda values: [0, 1])
        scaler = SimpleNamespace(transform=lambda values: values)
        self.assertEqual(predict_customer_clusters(model, scaler, [(1, 2, 3), [4, 5, 6]]), [0, 1])
