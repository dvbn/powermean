# Archived G-PPML Stata fixtures

These files come from the earlier comparator handoff. `manifest.json` specifies the 34 input panels and their Stata calls. `panels/` carries the exact inputs. `run_kit.do` runs the PPML pilot, `cvmrtest`, the supplied-exponent `gppmlhdfe` fit and the fixed-exponent controls. `results/results.csv` holds the Stata outputs. The two comparison JSON files are the earlier Python port's readbacks of the archived Stata run.

The 34 Stata records include 32 final G-PPML comparisons and two cases with comparable PPML and variance stages. In `ex_sub` and `nofe_3`, the final Stata step returned `r(3001)` because `gppmlhdfe` 0.1.1 calls the older ReLU signature. On `ex_sub`, Stata reported an exponent of 1.062029642 at its stop and the earlier port reached 1.035914529 by continuing to the variance fixed point. The results are receipts from the earlier port. The tests next to this kit verify the imported variance kernel and the fixture inventory.
