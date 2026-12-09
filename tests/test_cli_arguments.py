import pytest

from customer_seg.cli import build_argument_parser


def test_cli_rejects_abbreviated_options_for_stable_scripts():
    with pytest.raises(SystemExit) as exc:
        build_argument_parser().parse_args(["--rec", "7", "--frequency", "1", "--monetary", "10"])
    assert exc.value.code == 2


def test_documented_cli_options_parse():
    args = build_argument_parser().parse_args(["--recency", "7", "--frequency", "1", "--monetary", "10", "--json"])
    assert (args.recency, args.frequency, args.monetary, args.json) == (7, 1, 10, True)
