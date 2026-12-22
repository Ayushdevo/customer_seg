import tempfile
import unittest
from pathlib import Path
from customer_seg.loaders import load_data, LoaderError

class HeaderAgreementTests(unittest.TestCase):
    def test_delimiter_only_first_record_is_not_a_blank_line(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "customers.csv"
            path.write_text(",,\nRecency,Frequency,Monetary\n1,2,3\n")
            with self.assertRaisesRegex(LoaderError, "header"):
                load_data(path)

    def test_plain_blank_lines_are_allowed(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "customers.csv"
            path.write_text("\n   \nRecency,Frequency,Monetary\n1,2,3\n")
            self.assertEqual(load_data(path).shape, (1, 3))
