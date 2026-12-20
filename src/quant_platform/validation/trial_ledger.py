"""Append-only trial ledger: every research backtest, logged before it is read.

The Deflated Sharpe Ratio is only honest when it is charged for EVERY
configuration tried on the data, including the ones that looked bad and were
quietly dropped. This ledger is the mechanical memory that makes that charge
possible: research tooling writes one row per evaluated configuration, and
the trial count and cross-trial Sharpe variance used for deflation are read
back from here - never typed in by hand.

Integrity rules (fail-closed, unlike best-effort telemetry sidecars):
- rows are appended and fsync'd; nothing ever rewrites or deletes a row;
- a malformed row raises LedgerError - a ledger that cannot be fully read
  cannot support a deflation claim, so it must never be partially read;
- every row carries ``row_hash``, the SHA-256 of the rest of the row, so a
  hand-edited Sharpe or count is detected (the config hash alone would not
  catch it); the canonical ledger is tracked in git, so history shows edits;
- trials are identified by the SHA-256 of their canonical config JSON plus a
  data fingerprint; re-running an identical config on identical data is not
  a new trial (it is recorded, but counted once).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

LEDGER_VERSION = 2
DEFAULT_LEDGER_PATH = Path("research/trial-ledger.jsonl")  # tracked in git


class LedgerError(Exception):
    """The ledger cannot be trusted or the row is invalid. Refuse; never guess."""


def canonical_hash(payload: Mapping) -> str:
    """SHA-256 of canonical JSON (sorted keys, no whitespace)."""
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


def data_fingerprint(rows: Iterable[Iterable]) -> str:
    """Order-sensitive SHA-256 over the rows of a dataset (e.g. date, symbol, close)."""
    digest = hashlib.sha256()
    for row in rows:
        digest.update("|".join(str(v) for v in row).encode("utf-8"))
        digest.update(b"\n")
    return digest.hexdigest()


@dataclass(frozen=True)
class TrialRecord:
    family: str
    config: dict
    config_hash: str
    data_fingerprint: str
    sharpe_per_period: float
    n_periods: int
    periods_per_year: float
    recorded_at: str
    note: str = ""

    @property
    def trial_key(self) -> tuple[str, str]:
        return (self.config_hash, self.data_fingerprint)

    @property
    def sharpe_annualized(self) -> float:
        return self.sharpe_per_period * math.sqrt(self.periods_per_year)


class TrialLedger:
    """JSONL ledger at ``path``. One instance per research run is fine; the
    file is the source of truth and is re-read on every query."""

    def __init__(self, path: Path | str) -> None:
        self._path = Path(path)

    @property
    def path(self) -> Path:
        return self._path

    def record(
        self,
        family: str,
        config: Mapping,
        data_fp: str,
        sharpe_per_period: float,
        n_periods: int,
        periods_per_year: float,
        note: str = "",
        now: datetime | None = None,
    ) -> TrialRecord:
        if not family or not family.replace("-", "").replace("_", "").isalnum():
            raise LedgerError(f"invalid family name {family!r}")
        if not math.isfinite(sharpe_per_period):
            raise LedgerError("sharpe_per_period must be finite (record failed trials as 0.0)")
        if n_periods < 2 or periods_per_year <= 0:
            raise LedgerError("n_periods must be >= 2 and periods_per_year > 0")
        config = json.loads(json.dumps(dict(config), sort_keys=True, allow_nan=False))
        row = {
            "v": LEDGER_VERSION,
            "family": family,
            "config": config,
            "config_hash": canonical_hash(config),
            "data_fingerprint": data_fp,
            "sharpe_per_period": sharpe_per_period,
            "n_periods": n_periods,
            "periods_per_year": periods_per_year,
            "recorded_at": (now or datetime.now(timezone.utc)).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "note": note,
        }
        row["row_hash"] = canonical_hash(row)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, sort_keys=True) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        return _to_record(row, line_no=-1)

    def records(self, family: str | None = None) -> list[TrialRecord]:
        if not self._path.exists():
            return []
        out = []
        for line_no, line in enumerate(self._path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError as exc:
                raise LedgerError(f"{self._path.name}:{line_no}: malformed JSON") from exc
            record = _to_record(row, line_no)
            if family is None or record.family == family:
                out.append(record)
        return out

    def distinct_trials(self, family: str | Sequence[str]) -> list[TrialRecord]:
        """One record per (family, config_hash, data_fingerprint), first occurrence wins."""
        families = {family} if isinstance(family, str) else set(family)
        seen: dict[tuple[str, str, str], TrialRecord] = {}
        for record in self.records():
            if record.family in families:
                seen.setdefault((record.family, *record.trial_key), record)
        return list(seen.values())

    def require_families(self, families: Sequence[str]) -> None:
        """Refuse when a family a study must be charged for has no trials here
        (e.g. a fresh install pointed at an empty ledger): deflating against a
        partial search history would under-charge the study."""
        present = {r.family for r in self.records()}
        missing = sorted(set(families) - present)
        if missing:
            raise LedgerError(
                f"ledger {self._path} has no trials for {missing}; a deflation charge "
                f"against a partial search history is refused - use the repository's "
                f"tracked ledger ({DEFAULT_LEDGER_PATH}) or run those studies first"
            )

    def deflation_inputs(self, family: str | Sequence[str]) -> tuple[int, float]:
        """(n_trials, cross-trial variance of per-period Sharpe) for DSR.

        Variance is the sample variance (n-1); with a single trial it is 0.0,
        which makes the expected-max benchmark 0 (DSR == PSR) - correct for a
        genuinely single pre-registered test. Several families may be pooled
        when a study must be charged for an earlier study's search too.
        """
        trials = self.distinct_trials(family)
        if not trials:
            raise LedgerError(f"no trials recorded for family {family!r}")
        sharpes = [t.sharpe_per_period for t in trials]
        n = len(sharpes)
        if n == 1:
            return 1, 0.0
        mean = math.fsum(sharpes) / n
        return n, math.fsum((s - mean) ** 2 for s in sharpes) / (n - 1)


def _to_record(row: dict, line_no: int) -> TrialRecord:
    try:
        if row["v"] != LEDGER_VERSION:
            raise LedgerError(f"line {line_no}: unsupported ledger version {row['v']!r}")
        body = {k: v for k, v in row.items() if k != "row_hash"}
        if canonical_hash(body) != row["row_hash"]:
            raise LedgerError(f"line {line_no}: row_hash mismatch: row edited after writing (tampered row)")
        record = TrialRecord(
            family=str(row["family"]),
            config=dict(row["config"]),
            config_hash=str(row["config_hash"]),
            data_fingerprint=str(row["data_fingerprint"]),
            sharpe_per_period=float(row["sharpe_per_period"]),
            n_periods=int(row["n_periods"]),
            periods_per_year=float(row["periods_per_year"]),
            recorded_at=str(row["recorded_at"]),
            note=str(row.get("note", "")),
        )
    except (KeyError, TypeError, ValueError) as exc:
        raise LedgerError(f"line {line_no}: invalid trial row: {exc}") from exc
    if canonical_hash(record.config) != record.config_hash:
        raise LedgerError(f"line {line_no}: config_hash does not match config (tampered row)")
    return record
