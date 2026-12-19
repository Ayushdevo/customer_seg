import tempfile
import unittest
from pathlib import Path

from customer_seg.loaders import LoaderError, load_data


class CSVMetadataHeaderTest(unittest.TestCase):
    def test_duplicate_metadata_names_are_not_silently_renamed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "customers.csv"
            path.write_text("Recency,Frequency,Monetary,Region,Region\n1,2,3,A,B\n")
            with self.assertRaisesRegex(LoaderError, "duplicate column names"):
                load_data(path)
