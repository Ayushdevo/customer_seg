import pytest

from customer_seg.cli import build_argument_parser


def test_cli_rejects_abbreviated_options_for_stable_scripts():
    with pytest.raises(SystemExit) as exc:
        build_argument_parser().parse_args(["--rec", "7", "--frequency", "1", "--monetary", "10"])
    assert exc.value.code == 2


def test_documented_cli_options_parse():
    args = build_argument_parser().parse_args(["--recency", "7", "--frequency", "1", "--monetary", "10", "--json"])
    assert (args.recency, args.frequency, args.monetary, args.json) == (7, 1, 10, True)


def test_single_cli_matches_bundled_batch_prediction(capsys):
    import csv
    import json

    from customer_seg.cli import run_cli

    with open("data/clustered_rfm_data.csv", newline="", encoding="utf-8") as stream:
        row = next(csv.DictReader(stream))
    args = [arg for k in ("recency", "frequency", "monetary") for arg in (f"--{k}", row[k.title()])]
    assert run_cli([*args, "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["cluster"] == int(row["Cluster"])
