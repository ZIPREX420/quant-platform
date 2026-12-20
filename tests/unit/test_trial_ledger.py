"""Trial ledger: append-only, fail-closed, dedupes identical trials."""
import json

import pytest

from quant_platform.validation.trial_ledger import (
    LedgerError,
    TrialLedger,
    canonical_hash,
    data_fingerprint,
)


def test_canonical_hash_ignores_key_order():
    assert canonical_hash({"a": 1, "b": [1, 2]}) == canonical_hash({"b": [1, 2], "a": 1})


def test_data_fingerprint_is_order_sensitive():
    assert data_fingerprint([("d1", 1.0), ("d2", 2.0)]) != data_fingerprint(
        [("d2", 2.0), ("d1", 1.0)]
    )


def test_record_and_deflation_inputs(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.record("tsmom", {"lookbacks": [20, 60]}, "fp", 0.05, 1000, 365)
    ledger.record("tsmom", {"lookbacks": [30, 90]}, "fp", 0.03, 1000, 365)
    ledger.record("tsmom", {"lookbacks": [20, 60]}, "fp", 0.05, 1000, 365)  # re-run: same trial
    ledger.record("other", {"x": 1}, "fp", 0.5, 1000, 365)
    n, var = ledger.deflation_inputs("tsmom")
    assert n == 2
    assert var == pytest.approx(((0.05 - 0.04) ** 2 + (0.03 - 0.04) ** 2) / 1)
    assert len(ledger.records("tsmom")) == 3  # every run is still on record


def test_same_config_on_new_data_is_a_new_trial(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.record("f", {"a": 1}, "fp1", 0.01, 100, 365)
    ledger.record("f", {"a": 1}, "fp2", 0.02, 100, 365)
    assert ledger.deflation_inputs("f")[0] == 2


def test_single_trial_has_zero_variance(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.record("f", {"a": 1}, "fp", 0.01, 100, 365)
    assert ledger.deflation_inputs("f") == (1, 0.0)


def test_malformed_row_refuses_whole_read(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = TrialLedger(path)
    ledger.record("f", {"a": 1}, "fp", 0.01, 100, 365)
    with path.open("a") as fh:
        fh.write("{not json\n")
    with pytest.raises(LedgerError, match="malformed"):
        ledger.records()


def test_tampered_config_is_detected(tmp_path):
    path = tmp_path / "ledger.jsonl"
    ledger = TrialLedger(path)
    ledger.record("f", {"a": 1}, "fp", 0.01, 100, 365)
    row = json.loads(path.read_text())
    row["config"]["a"] = 2
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(LedgerError, match="tampered"):
        ledger.records()


def test_rejects_non_finite_sharpe_and_bad_family(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    with pytest.raises(LedgerError):
        ledger.record("f", {}, "fp", float("nan"), 100, 365)
    with pytest.raises(LedgerError):
        ledger.record("bad family!", {}, "fp", 0.0, 100, 365)
    with pytest.raises(LedgerError):
        ledger.deflation_inputs("missing")


def test_deflation_pools_several_families(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.record("a", {"x": 1}, "fp", 0.01, 100, 365)
    ledger.record("a", {"x": 2}, "fp", 0.02, 100, 365)
    ledger.record("b", {"x": 1}, "fp", 0.03, 100, 365)  # same config, other family
    assert ledger.deflation_inputs(["a", "b"])[0] == 3
    assert ledger.deflation_inputs("a")[0] == 2


def test_hand_edited_sharpe_is_detected(tmp_path):
    """Regression: editing a row's Sharpe (not its config) used to go unnoticed."""
    path = tmp_path / "ledger.jsonl"
    ledger = TrialLedger(path)
    ledger.record("f", {"a": 1}, "fp", 0.01, 100, 365)
    row = json.loads(path.read_text())
    row["sharpe_per_period"] = 9.9
    path.write_text(json.dumps(row) + "\n")
    with pytest.raises(LedgerError, match="row_hash mismatch"):
        ledger.records()


def test_require_families_refuses_partial_history(tmp_path):
    ledger = TrialLedger(tmp_path / "ledger.jsonl")
    ledger.record("a", {"x": 1}, "fp", 0.01, 100, 365)
    ledger.require_families(["a"])
    with pytest.raises(LedgerError, match=r"no trials for \['b'\]"):
        ledger.require_families(["a", "b"])


def test_repository_ledger_is_intact_and_complete():
    """The tracked ledger must load, verify every row, and hold every pooled family."""
    from pathlib import Path

    from quant_platform.validation.trial_ledger import DEFAULT_LEDGER_PATH

    repo = Path(__file__).resolve().parents[2]
    ledger = TrialLedger(repo / DEFAULT_LEDGER_PATH)
    pooled = ["tsmom-portfolio-v1", "tsmom-multisignal-v1", "carry-basis-v1"]
    ledger.require_families(pooled)
    assert ledger.deflation_inputs(pooled)[0] == 32
