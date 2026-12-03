# NSE breakout research readiness — 2026-12-02

## Verified workflow results

### Calendar-aware cash audit
- Successful GitHub Actions run: [46881753112](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46881753112)
- Artifact: `nse-calendar-aware-cash-audit`
- Scanned 3,704 cash symbol files.
- 138,222 rows fell on NSE full-day closures/weekends in the audit snapshot.
- 132,550 are exact copies of the prior eligible session across OHLCV and available delivery fields.
- 5,670 are non-trading-date rows immediately after a special-session candidate (2021-11-05, 2024-01-22, 2024-05-20). They are quarantined, not automatically shifted to the preceding special session.
- 2 remaining nonmatching closed-date rows are for SUPREMEPWR on 2026-05-28 and 2026-06-26; both have zero volume and should be quarantined.
- 0 weekend rows remain after correctly recognizing the 2025-02-01 Union Budget Saturday as a special full-day trading session.
- Raw JSON was not modified.
- Verified rerun after calendar deduplication: [run 46882411121](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46882411121), success. It confirms 85 CLOSED dates and 9 SPECIAL_SESSION dates; the same counts above hold.

### F&O field coverage
- Successful GitHub Actions run: [46882410734](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46882410734)
- Artifact: `nse-fno-coverage-audit`
- 1,520,719 rows across 72 partitions and 1,543 manifest dates; 1,458 downloaded, 85 no_archive.
- FUTSTK and FUTIDX rows have contracts, open interest, OI change and turnover populated in the normalized archive (100% within those rows).
- OPTSTK and OPTIDX rows have call OI and put OI populated; PCR is populated on 92.1% of LEGACY OPTSTK rows, 93.4% of UDIFF OPTSTK rows, 91.5% of LEGACY OPTIDX rows, and 85.7% of UDIFF OPTIDX rows.
- Options do not have contracts/open_interest/oi_change/turnover populated in the normalized fields; do not use those as option metrics.
- Nulls remain missing, not zero.
- 84 of 85 no_archive dates are full-day NSE holidays/weekends. 2021-03-30 is the sole open-weekday F&O archive gap.
- No duplicate daily symbol/instrument/expiry keys and no partition errors.

### Price/volume research panel
- Successful GitHub Actions run: [46881876890](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46881876890)
- Artifact: `nse-price-volume-research-panel`
- Universe file contains 501 symbols; 497 symbol files were written (4 missing).
- 646,433 raw rows; 616,195 price-eligible; 613,528 volume-eligible; 30,238 quarantined non-trading rows.
- 1,675 special-session rows retained and tagged.
- 0 delivery rows qualify as explicitly reported in the panel snapshot. Historical delivery must therefore remain out of the primary model until source provenance is added and verified.
- This uses the current universe list, not historical point-in-time constituents; survivorship bias remains.
- The workflow sparse-checkout newline bug was fixed in commit `45e2d9c1a34320bbafd25517243fbeb04a4c072c`. A fresh run after special-session handling completed successfully: [run 46882646923](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46882646923).

## Methodology corrections now in repository

- The holiday calendar includes the official 2025-02-01 Union Budget Saturday session and special full-day live sessions on 2024-01-20 and 2024-05-18.
- Duplicate 2025-02-01 calendar row removed; current calendar has 94 unique dates (85 CLOSED, 9 SPECIAL_SESSION).
- Code 1 now excludes closure/weekend rows and short Muhurat sessions, retains full-day special live sessions, and only treats delivery as observed when both explicit provenance flags are true and quantity/percentage reconcile within 2 percentage points.
- Code 1 workflow now auto-runs after methodology/calendar changes. Current run: [46882662161](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46882662161).
- Current panel rebuild: [46882646923](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46882646923).
- Current calendar audit rerun: [46882411121](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46882411121).

## Next sequence

1. Verify the latest calendar audit and panel artifacts.
2. Verify Code 1 syntax/run and inspect the trade dataset: outcome counts, ambiguity, entry fills, sample coverage, year split.
3. Run Code 2 feature comparison and Code 3 IS-only threshold derivation on Code 1 output.
4. Run Code 4 construction sweeps, after confirming its execution timing and calendar filtering through the shared Code 1 cleaner.
5. Join verified FUTSTK OI/volume features as a separate incremental model; options OI/PCR only where symbol/date coverage supports it.
6. Do not select final thresholds from the untouched OOS period. Report OOS once after IS selection.


## Latest derivation controls (12:38 UTC)
- Code 1 workflow now uses sparse checkout of the cash JSON universe and required scripts to avoid pulling F&O partition archives during the cash-only baseline. Workflow commit: `89f803f7826bbfe3699afff58855318b59c98995`.
- The derivation workflow chains Code 1 classification → Code 2 feature analysis → Code 3 IS-only parameter derivation → Code 4 construction sweeps. Workflow commit: `2cfe0553cd073a6997fa38010e8658552c375b3c`.
- Code 4 now tests every exact base duration from 7 through 25 sessions, rather than only broad duration bands. Commit: `efc11b73fad01317ae6555a92a7e2a706802e18d`.
- The Code 1 workflow is triggered by changes to any of Code 1–4 or the session calendar. Latest full chained run: [46883167757](https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46883167757) (queued/running at last check).
- Older in-progress runs were started before the sparse-checkout optimisation; do not use their output unless their commit and completion are verified.


## Independent B/C correction (2026-12-02)
- The earlier Code 1/Code 3 B/C population was biased because it only emitted B/C after the entry-session breakout close. Those results are diagnostic only.
- Code 1 now creates B/C candidates independently at the prior-session close. It uses the base including the cheat bar, applies the narrow-bar/upper-base condition, and places the exact cheat-bar-high + 0.05 trigger for the next session. The next-session close/volume/delivery/candle is not used to decide candidate existence.
- Code 1 B/C generation now continues even when no A1 close-confirmed breakout exists.
- Code 2/3 now treat decision-session close/volume/market features as known before next-session B/C entry. Code 2 split aligned to fixed 2025-08-06 boundary, matching Code 3/4.
- Code 4 records B/C signal date as the prior close for chronological split assignment. Exact trigger-price fill assumption retained when the next-session range touches the trigger. Per user instruction, gap slippage / gap-adjusted entry prices are excluded at this stage.
- Commits: Code 1 77ae8e18dea7aac909808fc6f405c0886e33fb6e, 479d74821d00f3745e1005022c9264a989661bbd; Code 2 1433ea095c3193da28a9cdb46ca8087951210c6f; Code 3 081ede492c62b305aacaaa1713b752347fc30c0d; Code 4 77847f0272b60e19d8767fd9f6e13824cd30b9b2.
- Full pipeline run: https://github.com/DRAMITBHOI/Nse-_data/actions/runs/46903365626. It was still running at the time of this update; inspect final job status and artifacts before trusting corrected results.
- Previous run 46883167757 remains the pre-correction baseline and must not be used to claim B/C strategy performance.


## Corrected full-pipeline results (2026-12-03)
- Latest run 46903671261 completed SUCCESS on commit 44e35a0efe436649a5becf6415a0dc723d7196e8. All Code 1–4 stages and artifact upload succeeded. Artifact 15629999373 was downloaded and inspected.
- Corrected baseline OOS: A1 N=6,303, success 25.27%, mean -0.0806R, PF 0.8472; B N=11,653, success 37.00%, mean -0.0744R, PF 0.8818; C N=16,043, success 33.70%, mean -0.0889R, PF 0.8547. None is profitable OOS.
- Code 4 exact-duration (7–25) and width/volume/candle sweeps produced no positive OOS mean R or PF >1. Best duration variants still negative: A1 21 sessions (-0.0386R/PF 0.9024), B 10 sessions (-0.0620R/PF 0.9008), C 10 sessions (-0.0870R/PF 0.8577).
- Code 3 top IS-ranked filters did not transfer. A few among 728 candidate rules show marginal positive OOS results; these are exploratory multiple-comparison findings, not selected strategy rules. OOS has now been inspected and must not be reused for tuning.
- Critical input gap: all Nifty benchmark/relative-strength fields are 100% null because neither data/nifty.json nor data/nifty50.json exists in the repository. Market breadth is populated but does not replace the missing Nifty benchmark.
- Delivery provenance features are 100% null; retain them as unavailable, do not infer institutional accumulation.
- B/C timing verified: all entries occur one session after the prior-close signal. Exact trigger price is assumed on touch, without gap adjustment; entry-day stop/target overlap remains ambiguous.
- Next: add/validate Nifty benchmark series; integrate lagged FUTSTK OI/price/turnover features as a separate model with null-preserving coverage checks; use rolling walk-forward validation and point-in-time historical index membership. Do not reuse the consumed OOS for selection. No live scanner.


## NIFTY 50 benchmark repair (2026-12-03)
- Added official NSE Indices NIFTY 50 daily price-index history downloader, update_nifty_benchmark.py (commit 743e4cc8fc80490f5aa2837017b8eedccef82710). It chunks requests under 365 days, normalizes to Code 1 schema and validates coverage, OHLC and freshness before replacing data/nifty.json.
- Added scheduled weekday refresh workflow (18:30 IST) with sparse checkout and commit to repository; workflow commits da90fef5dbf937ac5683c13c06526d6c75a83edd and c724b2d3dbb160bc2e9fccaca515a2f059a12621.
- Main Code 1–4 research workflow now refreshes benchmark history before Code 1 (commit 5bdfb9b73f1b6d45030d30562649841b1c0efab5). Stale B/C timing docstring corrected (commit 478c650551f3a1511ee32e837f0e3f5d262dab35).
- Run 47038311484 triggered automatically on the Code 1 commit; was in progress at time of checkpoint. Verify the benchmark step and Nifty field population in the resulting dataset. The Nifty Indices endpoint is undocumented and must pass workflow validation before being treated as reliable.
