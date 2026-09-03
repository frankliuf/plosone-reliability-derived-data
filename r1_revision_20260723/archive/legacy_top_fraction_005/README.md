# Archived legacy threshold records

These three JSON files use the historical `top_fraction = 0.05` risk
definition and a 128-case source pool. They are retained only to preserve
the analysis history and are not used by the BMC manuscript or its
statistical outputs.

The only authoritative thresholds for version `R1.2.0-bmc` are:

- `derived_data/thresholds_frozen/risk_thresholds_fold1.json`
- `derived_data/thresholds_frozen/risk_thresholds_fold18.json`
- `derived_data/thresholds_frozen/risk_thresholds_fold20.json`
- `derived_data/thresholds_frozen/risk_thresholds_fold4.json`

Each authoritative file records `risk_k1`, source-validation Sites 16/21,
the 65-case source count, checkpoint SHA-256, source-case-list SHA-256,
and fold-specific Q33/Q66 values.
