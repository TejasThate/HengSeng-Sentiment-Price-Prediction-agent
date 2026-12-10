"""Out-of-sample evaluation metrics, Diebold-Mariano-HLN test, and block-bootstrap CIs."""

from hsp.eval.metrics import (
    benjamini_hochberg_fdr,
    block_bootstrap_ci,
    compute_sliced_diagnostics,
    conformal_coverage_check,
    date_clustered_directional_test,
    date_clustered_dm_hln,
    diebold_mariano_hln,
    directional_accuracy_and_binom,
    evaluate_forecast_series,
    r2_oos,
)

__all__ = [
    "benjamini_hochberg_fdr",
    "block_bootstrap_ci",
    "compute_sliced_diagnostics",
    "conformal_coverage_check",
    "date_clustered_directional_test",
    "date_clustered_dm_hln",
    "diebold_mariano_hln",
    "directional_accuracy_and_binom",
    "evaluate_forecast_series",
    "r2_oos",
]
