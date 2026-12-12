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


def test_batch_output_never_overwrites_existing_file(tmp_path, monkeypatch, capsys):
    import pytest

    target = tmp_path / "existing.csv"
    target.write_text("keep me")
    monkeypatch.setattr(batch, "load_models", lambda *args: (None, None))
    monkeypatch.setattr(batch, "batch_predictions", lambda *args, **kwargs: [0])
    with pytest.raises(SystemExit, match="2"):
        batch.main(["input.csv", "--output", str(target)])
    assert target.read_text() == "keep me"
    assert "Unable to create output" in capsys.readouterr().err
    fresh = tmp_path / "fresh.csv"
    assert batch.main(["input.csv", "--output", str(fresh)]) == 0
    assert fresh.read_text().splitlines()[0] == "input_row,cluster,label"


def test_summary_includes_empty_clusters_and_no_row_level_output(monkeypatch, capsys):
    import json

    monkeypatch.setattr(batch, "load_models", lambda *args: (None, None))
    monkeypatch.setattr(batch, "batch_predictions", lambda *args, **kwargs: [0, 2, 0])
    assert batch.main(["input.csv", "--summary"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["rows"] == 3
    assert [item["count"] for item in result["clusters"]] == [2, 0, 1]
    assert "input_row" not in result


def test_batch_reproduces_all_bundled_fixture_labels():
    from pathlib import Path

    import pandas as pd

    root = Path(__file__).resolve().parents[1]
    source = root / "data/clustered_rfm_data.csv"
    model, scaler = batch.load_models(root / "models/kmeans_model.pkl", root / "models/rfm_scaler.pkl")
    expected = pd.read_csv(source)["Cluster"].tolist()
    assert len(set(expected)) == 3
    assert batch.batch_predictions(source, model, scaler) == expected


def test_transform_none_passes_unmodified_features(tmp_path):
    path = tmp_path / "raw.csv"
    path.write_text("Recency,Frequency,Monetary\n1,2,3\n")

    class Scaler:
        def transform(self, features):
            assert features.tolist() == [[1, 2, 3]]
            return features

    class Model:
        def predict(self, features):
            return [0]

    assert batch.batch_predictions(path, Model(), Scaler(), transform="none") == [0]


def test_batch_removes_only_the_partial_file_it_created(tmp_path, monkeypatch, capsys):
    import pytest

    output = tmp_path / "partial.csv"
    monkeypatch.setattr(batch, "load_models", lambda *args: (None, None))
    monkeypatch.setattr(batch, "batch_predictions", lambda *args, **kwargs: [0])
    def broken(stream, clusters):
        stream.write("incomplete")
        raise OSError("disk full")
    monkeypatch.setattr(batch, "write_results", broken)
    with pytest.raises(SystemExit):
        batch.main(["input.csv", "--output", str(output)])
    assert "disk full" in capsys.readouterr().err
    assert not output.exists()
