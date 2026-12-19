# MarketForge-QTR v2 correction plan

See the [research charter](docs/research_charter.md) and [comparison table](docs/hypotheses.md). The v2 corrections and outcome-blind amendments are recorded below.

## Acceptance sequence and disposition

1. Preserve/classify v1 and mark invalid economics/targets: **SUCCEEDED**.
2. Implement side-specific markouts, fill-conditioned outcomes, grouped books/windows, instrument specifications, and explicit USD accounting: **SUCCEEDED**.
3. Build exact FIFO `SIMULATED_L3` labels and validate historical queue eligibility: **SUCCEEDED for ES/XNAS; ICE L3 excluded after failed post-clear reconstruction**.
4. Acquire lawful public data and maintain 40 GiB reserve: **SUCCEEDED**; FI-2010/Dukascopy remain external blockers.
5. Freeze leakage-safe multi-market splits and train the corrected factorial ladder plus CUDA XGBoost: **SUCCEEDED**.
6. Run development economics, transfer, ablations, robustness, systems, monitoring, and failure analysis: **SUCCEEDED**; formal inference skipped for insufficient units.
7. Pass `PRE_FINAL_AUDIT_V2.md` and freeze the corrected protocol: **SUCCEEDED before final access**.
8. Open the entirely new XNAS/NVDA lockbox once and execute frozen scoring: **SUCCEEDED with preserved outcome-blind structural amendments 001–003; evaluation_count=1**.
9. Generate and audit all v2 reports, figures, hashes, tests, and resume instructions: **SUCCEEDED**.

No additional model/controller selection is permitted from final results. Future research requires new data and a new protocol/lockbox version.
