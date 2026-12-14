import pytest

from customer_seg.loaders import LoaderError, load_data, load_models


def test_load_data_file_not_found(tmp_path):
    missing_file = tmp_path / "missing.csv"
    with pytest.raises(LoaderError):
        load_data(missing_file)


def test_load_models_files_not_found(tmp_path):
    with pytest.raises(LoaderError):
        load_models(tmp_path / "model.pkl", tmp_path / "scaler.pkl")


def test_load_data_invalid_utf8_raises_loader_error(tmp_path):
    corrupt_csv = tmp_path / "invalid.csv"
    corrupt_csv.write_bytes(b"Recency,Frequency,Monetary\n\xff,2,3\n")

    with pytest.raises(LoaderError, match="Unable to read customer CSV"):
        load_data(corrupt_csv)


def test_directories_are_rejected_before_reading_artifacts(tmp_path):
    with pytest.raises(LoaderError, match="Model file not found"):
        load_models(tmp_path, tmp_path / "scaler.pkl")
    with pytest.raises(LoaderError, match="Data file not found"):
        load_data(tmp_path)


def test_duplicate_rfm_column_is_not_renamed_silently(tmp_path):
    path = tmp_path / "duplicate.csv"
    path.write_text('\ufeff\n"Recency",Frequency,Monetary,Recency\n10,2,30,80\n', encoding="utf-8")
    with pytest.raises(LoaderError, match="duplicate RFM"):
        load_data(path)


@pytest.mark.parametrize("row", ["1,2,3,4", "1,2"])
def test_ragged_input_cannot_shift_rfm_values_or_create_an_index(tmp_path, row):
    path = tmp_path / "customer.csv"
    path.write_text(f"Recency,Frequency,Monetary\n{row}\n", encoding="utf-8")
    with pytest.raises(LoaderError, match="line 2.*header width"):
        load_data(path)


def test_quoted_extra_column_can_contain_a_newline(tmp_path):
    path = tmp_path / "customer.csv"
    path.write_text('Recency,Frequency,Monetary,Notes\n1,2,3,"line one\nline two"\n', encoding="utf-8")
    data = load_data(path)
    assert data.loc[0, "Notes"] == "line one\nline two"
    assert data.loc[0, "Monetary"] == 3


@pytest.mark.parametrize("row", ["1\x00garbage,2,3", '"1\x00garbage",2,3'])
def test_embedded_nul_cannot_turn_a_malformed_rfm_field_into_a_number(tmp_path, row):
    path = tmp_path / "customer.csv"
    path.write_text(f"Recency,Frequency,Monetary\n{row}\n", encoding="utf-8")
    with pytest.raises(LoaderError, match="line 2.*NUL"):
        load_data(path)


def test_nul_in_header_cannot_alias_a_required_column(tmp_path):
    path = tmp_path / "customer.csv"
    path.write_text("Recency\x00 old,Frequency,Monetary\n1,2,3\n", encoding="utf-8")
    with pytest.raises(LoaderError, match="header.*NUL"):
        load_data(path)
