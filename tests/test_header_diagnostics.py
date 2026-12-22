import tempfile
import unittest
from pathlib import Path
from customer_seg.loaders import load_data, LoaderError

class HeaderDiagnosticsTests(unittest.TestCase):
    def test_corrupt_headers_keep_specific_diagnostics(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "customers.csv"
            for header, message in (("Recency\x00,Frequency,Monetary", "header.*NUL"),
                                    ("Recency,Recency,Monetary", "duplicate RFM"),
                                    ("Recency,Frequency,other", "header must contain")):
                path.write_text(header + "\n1,2,3\n")
                with self.subTest(header=header), self.assertRaisesRegex(LoaderError,message):
                    load_data(path)
