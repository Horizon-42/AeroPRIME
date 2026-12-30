"""The test days are read once for each model and reader (`labeller.test_reads`)."""

import json

import pytest

from labeller.test_reads import claim_test_read, ledger_of, spend_test_read
from labeller.artefact import KEPT_FROM_SOURCE, SIGNALS_SCHEMA, TEST_OPENING
from ts_transformer.tests.support import fixture_days


def _artefact(directory, opening=None):
    """A stand-in artefact: its ``signals.json`` (the day split, a test artefact's opening) and the files a test
    artefact keeps from its source, the same bytes in each."""
    directory.mkdir()
    record = {"schema": SIGNALS_SCHEMA, "day_split": fixture_days().to_dict(), "splits": {}}
    (directory / "signals.json").write_text(json.dumps({**record, **({TEST_OPENING: opening} if opening else {})}))
    for name in KEPT_FROM_SOURCE:
        (directory / name).write_text("kept")
    return directory


def test_a_model_is_read_once_on_the_test_days_of_its_source(tmp_path):
    source = _artefact(tmp_path / "source")
    test, again = (_artefact(tmp_path / name, {"source": "source"}) for name in ("test", "test_again"))
    model = tmp_path / "checkpoint.pt"
    model.write_bytes(b"weights")
    out, options = tmp_path / "readout", {"seed": 1337}
    with pytest.raises(ValueError, match="not a test artefact"):              # refused before anything is written
        claim_test_read(source, model, "reader", out, options)
    assert not ledger_of(test).exists()
    claim = claim_test_read(test, model, "reader", out, options)
    assert claim.parent == ledger_of(test) == tmp_path / "source.test_reads"
    assert json.loads(claim.read_text())["out"].endswith("readout")
    # a read that stopped before it wrote is run again only on its own test artefact, to its own output, with its own
    # options
    assert claim_test_read(test, model, "reader", out, options) == claim
    for changed in ((again, out, options), (test, tmp_path / "elsewhere", options), (test, out, {"seed": 1})):
        with pytest.raises(ValueError, match="same read"):
            claim_test_read(changed[0], model, "reader", changed[1], changed[2])
    spend_test_read(claim)
    with pytest.raises(ValueError, match="already"):                          # every test artefact of the source
        claim_test_read(again, model, "reader", out, options)
    # another model, or another reader of the model, is its own read
    other = tmp_path / "other.pt"
    other.write_bytes(b"other weights")
    assert claim_test_read(test, other, "reader", out, options) != claim
    assert claim_test_read(test, model, "another_reader", out, options) != claim
    assert not list(ledger_of(test).glob("*.tmp"))
