import csv
from io import StringIO

from customer_seg import batch


def test_batch_cli_exports_rows_but_does_not_copy_customer_identifiers(tmp_path, monkeypatch, capsys):
    class Scaler:
        def transform(self, features):
            return features

    class Model:
        def predict(self, features):
            return [1, 0]

    source = tmp_path / "samples.csv"
    source.write_text("Name,Monetary,Recency,Frequency\nPRIVATE,3,1,2\nPRIVATE,6,4,5\n")
    monkeypatch.setattr(batch, "load_models", lambda *args: (Model(), Scaler()))
    assert batch.main([str(source)]) == 0
    output = capsys.readouterr().out
    assert "PRIVATE" not in output
    rows = list(csv.DictReader(StringIO(output)))
    assert [(r["input_row"], r["cluster"]) for r in rows] == [("1", "1"), ("2", "0")]
