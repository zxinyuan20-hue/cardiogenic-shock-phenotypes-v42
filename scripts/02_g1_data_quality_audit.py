"""Training-independent plausibility filters. Applied after SQL aggregation."""
import numpy as np, pandas as pd
def clean_plausibility(df: pd.DataFrame, bounds: dict[str, list[float]]) -> tuple[pd.DataFrame, dict[str, int]]:
    df = df.copy()
    outlier_counts: dict[str, int] = {}
    for col, (lo, hi) in bounds.items():
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
            mask = df[col].notna() & ((df[col] < lo) | (df[col] > hi))
            n_out = int(mask.sum())
            if n_out > 0:
                df.loc[mask, col] = np.nan
            outlier_counts[col] = n_out
    # Recompute shock_index_mean after sbp_mean / hr_mean plausibility cleaning
    if {"hr_mean", "sbp_mean"}.issubset(df.columns):
        df["shock_index_mean"] = np.where(
            df["sbp_mean"].notna() & (df["sbp_mean"] > 0) & df["hr_mean"].notna(),
            df["hr_mean"] / df["sbp_mean"],
            np.nan,
        )
        si_mask = df["shock_index_mean"].notna() & ((df["shock_index_mean"] < 0.15) | (df["shock_index_mean"] > 5.0))
        outlier_counts["shock_index_mean"] = int(si_mask.sum())
        df.loc[si_mask, "shock_index_mean"] = np.nan
    # Harmonize anion gap across all 3 DBs using standard potassium-free formula: Na - Cl - HCO3
    if {"sodium_max", "chloride_max", "bicarbonate_min"}.issubset(df.columns):
        df["aniongap_std"] = np.where(
            df["sodium_max"].notna() & df["chloride_max"].notna() & df["bicarbonate_min"].notna(),
            df["sodium_max"] - df["chloride_max"] - df["bicarbonate_min"],
            np.nan,
        )
        ag_mask = df["aniongap_std"].notna() & ((df["aniongap_std"] < 1.0) | (df["aniongap_std"] > 60.0))
        outlier_counts["aniongap_std"] = int(ag_mask.sum())
        df.loc[ag_mask, "aniongap_std"] = np.nan
    # Derived 0-24h hemodynamic dynamics
    if {"sbp_mean", "dbp_mean"}.issubset(df.columns):
        pp = df["sbp_mean"] - df["dbp_mean"]
        df["pulse_pressure_mean"] = np.where(pp.between(5.0, 180.0), pp, np.nan)
    if {"hr_max", "sbp_min"}.issubset(df.columns):
        sim = np.where((df["sbp_min"] > 0) & df["hr_max"].notna(), df["hr_max"] / df["sbp_min"], np.nan)
        df["shock_index_max"] = np.where((sim >= 0.2) & (sim <= 6.0), sim, np.nan)
    for base_v in ["hr", "sbp", "mbp"]:
        if {f"{base_v}_max", f"{base_v}_min"}.issubset(df.columns):
            rng = df[f"{base_v}_max"] - df[f"{base_v}_min"]
            df[f"{base_v}_range"] = np.where((rng >= 0.0) & (rng <= 220.0), rng, np.nan)
    return df, outlier_counts


