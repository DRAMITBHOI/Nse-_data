# F&O archive coverage audit

**Run:** https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46881716135  
**Artifact:** `nse-fno-coverage-audit`  
**Audit date:** 2026-12-02

## Archive coverage

- 1,543 manifest dates: 1,458 downloaded and 85 marked `no_archive`.
- 72 compressed partition files; 1,520,719 rows; zero partition read errors.
- Instrument rows: FUTSTK 798,833; OPTSTK 659,500; OPTIDX 45,266; FUTIDX 17,120.
- The 85 `no_archive` dates reconcile as 84 NSE cash full-day closures and one open-weekday archive gap.
- The sole open-weekday gap is **2021-03-30**. It is not a holiday; leave F&O unavailable for that date unless an alternate archive is recovered.

## Field coverage is instrument- and source-specific

The aggregate null counts are misleading unless grouped by instrument:

- FUTSTK (798,833 rows): contracts, open interest, OI change and turnover are 100% populated in both LEGACY and UDIFF source formats.
- FUTIDX (17,120 rows): the same four futures fields are 100% populated in both formats.
- OPTSTK (659,500 rows): call OI and put OI are 100% populated; PCR OI is 92.1% populated in LEGACY and 93.4% in UDIFF. Futures-style contracts/OI/turnover columns are structurally null for these option rows.
- OPTIDX (45,266 rows): call OI and put OI are 100% populated; PCR OI is 91.5% populated in LEGACY and 85.7% in UDIFF. Futures-style contracts/OI/turnover columns are structurally null for these option rows.

Across the combined file, contracts/OI/OI-change/turnover are non-null on 53.656% of rows; call OI and put OI on 46.344%; PCR OI on 42.85%. These overall rates reflect mixed instrument schemas, not missingness within every instrument.

## Research rules

- Never replace null with zero.
- Futures features should use FUTSTK/FUTIDX rows only.
- Option-chain features should use OPTSTK/OPTIDX rows only.
- Keep expiry-specific rows until the feature definition explicitly chooses near-month/front-month or another expiry aggregation.
- Use `source_format` as a stratification/audit field, not as a market feature.
- Preserve zero OI/volume values separately from nulls; OI change can legitimately be negative.
- 2021-03-30 remains a real F&O coverage gap.

Detailed machine-readable outputs are attached to the GitHub Actions artifact: field coverage by source/instrument, daily coverage by instrument, symbol coverage, and no_archive reconciliation.
