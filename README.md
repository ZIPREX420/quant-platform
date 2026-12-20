# quant-platform

Primary development repository of PROJECT GENESIS: an institutional-grade, AI-powered
cryptocurrency trading platform. All original integration code, custom agents,
orchestration, execution engine, risk engine, APIs, monitoring, and deployment glue
live here. Upstream projects (OpenBB, TradingAgents, Paperclip, QuantDinger) are
consumed as external systems — see ../../docs/architecture/repository-map.md.

## Layout (src-layout package: quant_platform)
- src/quant_platform/agents         — custom AI research agents (reasoning only; no execution authority)
- src/quant_platform/orchestration  — workflow coordination between agents
- src/quant_platform/data           — data service boundary to OpenBB (REST only; AGPL isolation, R-1)
- src/quant_platform/risk           — deterministic risk engine (never LLM-driven)
- src/quant_platform/execution      — execution adapters (paper-first; live gated by Phase 10 criteria)
- src/quant_platform/api            — platform APIs
- src/quant_platform/monitoring     — observability
- src/quant_platform/portfolio      — weight-based multi-asset sleeves: vol-targeted TSMOM signal
                                      (single implementation shared by research + paper), daily
                                      portfolio backtester, venue cost presets, paper cycle
- src/quant_platform/validation     — protocol tooling incl. overfitting statistics (PSR, DSR,
                                      MinTRL, PBO/CSCV) and the append-only trial ledger
- tests/                            — unit + integration (run: PYTHONPATH=src pytest)
- config/strategies/                — ADR-0005 strategy artifacts + JSON Schema
- config/research/                  — pre-registered study definitions (grid, periods, gates)
- config/portfolio-candidates/      — portfolio sleeves under forward test (paper only)
- docs/research/                    — generated study reports
- deploy/                           — deployment definitions

## Principles
Correctness, reliability, security, statistical rigor. No profitability claims.
Every strategy is untrusted until validated (workspace docs/validation/).

## Portfolio sleeve workflow
1. Pre-register a study in config/research/ (hypothesis, grid, periods, gates) BEFORE running it.
2. `quant-portfolio-research --study <file>` logs every trial to the trial ledger
   (`research/trial-ledger.jsonl`, tracked in git, every row hash-verified - commit the
   rows a run appends; studies that pool earlier families refuse a ledger missing them), deflates the
   champion's Sharpe by the full trial count, checks PBO, compares against control arms, and
   evaluates the sealed holdout once. Exit 0 = PASS, 3 = FAIL (a valid outcome), 2 = refused.
   Studies with `"kind": "multisignal-v1"` run on 4h bars plus the funding archive
   (data.binance.vision) and are judged with pooled DSR, PBO and combinatorial purged CV.
3. Register the result as a portfolio candidate with a falsifiable prediction, then run
   `quant-portfolio-cycle --candidate <file>` once a day after 00:00 UTC (paper only).
4. `quant-portfolio-replay --candidate <file> --start YYYY-MM-DD` replays the real paper
   cycle over history day by day and reports how closely it tracks the backtest.
5. Execution: portfolio candidates may declare `"execution": {"mode": "maker-first", ...}`
   (E1 rule): limits post at the live price and settle on the next cycle.
6. `quant-carry-cycle --candidate <carry candidate>` runs the cash-and-carry sleeve on
   Kraken's public spot, futures and funding data (paper only).

Daily paper run (Windows): a `run-paper-bots.bat` in the repo root (git-ignored)
calling `quant-portfolio-cycle` and `quant-carry-cycle`, scheduled at 02:05 local.

Market data note: api.binance.com refuses some regions; `--spot-base-url
https://data-api.binance.vision` serves the same public market data.
