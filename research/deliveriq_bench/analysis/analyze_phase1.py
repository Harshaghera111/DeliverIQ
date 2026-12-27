"""Statistical analysis and publication-quality visualization for DeliverIQ Phase 1 benchmarks.

Reads raw_measurements.csv, summary.csv, and run_metadata.json from
results/20261223T142015Z_phase1_full/ without modifying any original files.
Outputs tables, statistical tests, and 300-DPI figures to
analysis/outputs/20261223T142015Z_phase1_full/.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd
from scipy import stats

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
BENCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_ROOT = BENCH_ROOT / "results"
DEFAULT_OUTPUT_ROOT = BENCH_ROOT / "analysis" / "outputs"

MODES = ["cpu_n1", "cpu_nall", "gpu_compute", "gpu_transfer_predict", "gpu_full_e2e"]


def resolve_run_paths(
    run_id: str,
    results_root: Path | None = None,
    output_root: Path | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Resolve input results directory and output directories for a given run_id."""
    res_root = (results_root or DEFAULT_RESULTS_ROOT).resolve()
    out_root = (output_root or DEFAULT_OUTPUT_ROOT).resolve()
    results_dir = res_root / run_id
    if not results_dir.is_dir():
        available = sorted(p.name for p in res_root.iterdir() if p.is_dir()) if res_root.is_dir() else []
        raise FileNotFoundError(
            f"Run directory not found: {results_dir}. Available runs: {available}"
        )
    out_dir = out_root / run_id
    return results_dir, out_dir, out_dir / "figures", out_dir / "tables"

MODE_LABELS = {
    "cpu_n1": "CPU (n_jobs=1)",
    "cpu_nall": "CPU (n_jobs=-1)",
    "gpu_compute": "GPU Compute-Only",
    "gpu_transfer_predict": "GPU Transfer+Predict",
    "gpu_full_e2e": "GPU Full E2E",
}

MODE_COLORS = {
    "cpu_n1": "#1f77b4",              # Blue
    "cpu_nall": "#ff7f0e",            # Orange
    "gpu_compute": "#2ca02c",         # Green
    "gpu_transfer_predict": "#9467bd",# Purple
    "gpu_full_e2e": "#d62728",        # Red
}

MODE_MARKERS = {
    "cpu_n1": "o",
    "cpu_nall": "s",
    "gpu_compute": "^",
    "gpu_transfer_predict": "D",
    "gpu_full_e2e": "v",
}

def _get_plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.ticker as ticker

    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 10,
        "axes.titlesize": 11.5,
        "axes.titleweight": "bold",
        "axes.labelsize": 10,
        "legend.fontsize": 8.5,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    })
    return plt, ticker


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Cliff's delta effect size: P(X > Y) - P(X < Y)."""
    nx, ny = len(x), len(y)
    diff = x[:, None] - y[None, :]
    gt = np.sum(diff > 0)
    lt = np.sum(diff < 0)
    return float((gt - lt) / (nx * ny))


def log_linear_crossover(x_vals: list[int], y1: list[float], y2: list[float]) -> list[dict]:
    """Find batch-size crossover points where y1 - y2 changes sign using log2(batch_size) interpolation."""
    crossovers = []
    for i in range(len(x_vals) - 1):
        d1 = y1[i] - y2[i]
        d2 = y1[i + 1] - y2[i + 1]
        if d1 == 0:
            crossovers.append({"batch_low": x_vals[i], "batch_high": x_vals[i], "interp_batch": float(x_vals[i])})
        elif d1 * d2 < 0:
            lx1, lx2 = np.log2(x_vals[i]), np.log2(x_vals[i + 1])
            frac = abs(d1) / (abs(d1) + abs(d2))
            lx_cross = lx1 + frac * (lx2 - lx1)
            crossovers.append({
                "batch_low": x_vals[i],
                "batch_high": x_vals[i + 1],
                "interp_batch": float(2 ** lx_cross),
            })
    return crossovers


def load_data(results_dir: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    raw = pd.read_csv(results_dir / "raw_measurements.csv")
    summary = pd.read_csv(results_dir / "summary.csv")
    metadata = json.loads((results_dir / "run_metadata.json").read_text(encoding="utf-8"))
    return raw, summary, metadata


def verify_integrity(raw: pd.DataFrame, summary: pd.DataFrame) -> dict:
    expected_configs = summary[["mode", "batch_size"]].drop_duplicates().shape[0]
    assert len(summary) == expected_configs, f"Expected {expected_configs} unique configs, got {len(summary)}"
    expected_rows = int(summary["repeats"].sum())
    assert len(raw) == expected_rows, f"Expected {expected_rows} rows in raw, got {len(raw)}"
    hash_counts = raw.groupby("batch_size")["input_hash"].nunique().to_dict()
    assert all(v == 1 for v in hash_counts.values()), f"Input hash mismatch: {hash_counts}"

    # Verify summary median_ms matches raw median latency_ms
    max_med_diff = 0.0
    for _, row in summary.iterrows():
        sub = raw[(raw["mode"] == row["mode"]) & (raw["batch_size"] == row["batch_size"])]
        diff = abs(float(sub["latency_ms"].median()) - float(row["median_ms"]))
        max_med_diff = max(max_med_diff, diff)

    return {
        "total_configs": len(summary),
        "total_raw_rows": len(raw),
        "unique_hashes_per_batch": hash_counts,
        "max_median_discrepancy_ms": max_med_diff,
        "max_abs_err_vs_cpu_overall": float(summary["max_abs_err_vs_cpu"].max()),
    }


def compute_detailed_35_configs(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    table_dir: Path,
    modes: Sequence[str],
    batch_sizes: Sequence[int],
) -> pd.DataFrame:
    rows = []
    for mode in modes:
        for bs in batch_sizes:
            sub = raw[(raw["mode"] == mode) & (raw["batch_size"] == bs)]
            s_row = summary[(summary["mode"] == mode) & (summary["batch_size"] == bs)].iloc[0]
            lat = sub["latency_ms"].to_numpy(dtype=np.float64)

            med = float(np.median(lat))
            q25, q75 = np.percentile(lat, [25, 75])
            iqr = float(q75 - q25)
            mad = float(np.median(np.abs(lat - med)))
            mean = float(np.mean(lat))
            std = float(np.std(lat, ddof=1))
            cv_pct = (std / mean * 100.0) if mean > 0 else np.nan
            robust_cv_pct = (iqr / med * 100.0) if med > 0 else np.nan

            # Outlier detection (1.5 * IQR rule)
            upper_fence = q75 + 1.5 * iqr
            outliers = lat[lat > upper_fence]
            lat_trimmed = lat[lat <= upper_fence]
            trimmed_mean = float(np.mean(lat_trimmed)) if len(lat_trimmed) > 0 else mean
            trimmed_std = float(np.std(lat_trimmed, ddof=1)) if len(lat_trimmed) > 1 else 0.0

            _, shapiro_p = stats.shapiro(lat)
            skew = float(stats.skew(lat))

            rows.append({
                "mode": mode,
                "mode_label": MODE_LABELS[mode],
                "primary_metric": s_row["primary_metric"],
                "batch_size": bs,
                "n": len(lat),
                "median_ms": med,
                "mean_ms": mean,
                "std_ms": std,
                "cv_pct": cv_pct,
                "iqr_ms": iqr,
                "mad_ms": mad,
                "robust_cv_pct": robust_cv_pct,
                "min_ms": float(np.min(lat)),
                "p25_ms": float(q25),
                "p75_ms": float(q75),
                "p95_ms": float(np.percentile(lat, 95)),
                "max_ms": float(np.max(lat)),
                "p95_to_median": float(np.percentile(lat, 95) / med),
                "max_to_median": float(np.max(lat) / med),
                "n_upper_outliers": int(len(outliers)),
                "trimmed_mean_ms": trimmed_mean,
                "trimmed_std_ms": trimmed_std,
                "skewness": skew,
                "shapiro_p": float(shapiro_p),
                "median_throughput_rows_s": float(bs / (med / 1000.0)),
                "p95_throughput_rows_s": float(bs / (np.percentile(lat, 95) / 1000.0)),
                "preprocess_median_ms": float(s_row["preprocess_median_ms"]) if pd.notna(s_row["preprocess_median_ms"]) else np.nan,
                "full_e2e_median_ms": float(s_row["full_e2e_median_ms"]) if pd.notna(s_row["full_e2e_median_ms"]) else np.nan,
                "full_e2e_p95_ms": float(s_row["full_e2e_p95_ms"]) if pd.notna(s_row["full_e2e_p95_ms"]) else np.nan,
                "joblib_load_ms": float(s_row["joblib_load_ms"]),
                "gpu_model_load_ms": float(s_row["gpu_model_load_ms"]) if pd.notna(s_row["gpu_model_load_ms"]) else np.nan,
            })
    df = pd.DataFrame(rows)
    df.to_csv(table_dir / "all_35_configs_detailed.csv", index=False)
    return df


def compute_pairwise_comparisons(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    table_dir: Path,
    batch_sizes: Sequence[int],
) -> pd.DataFrame:
    """Compare:
    1. CPU E2E (cpu_n1, cpu_nall) vs GPU Full E2E (gpu_full_e2e)
    2. CPU Predict-Only (cpu_n1, cpu_nall) vs GPU Compute-Only (gpu_compute)
    3. CPU Predict-Only (cpu_n1, cpu_nall) vs GPU Transfer+Predict (gpu_transfer_predict)
    4. CPU n_jobs=1 vs CPU n_jobs=-1 (predict-only and E2E)
    """
    comparisons = [
        ("E2E: cpu_n1 vs gpu_full_e2e", "cpu_n1", "full_e2e_ms", "gpu_full_e2e", "latency_ms"),
        ("E2E: cpu_nall vs gpu_full_e2e", "cpu_nall", "full_e2e_ms", "gpu_full_e2e", "latency_ms"),
        ("Predict-Only: cpu_n1 vs gpu_compute", "cpu_n1", "latency_ms", "gpu_compute", "latency_ms"),
        ("Predict-Only: cpu_nall vs gpu_compute", "cpu_nall", "latency_ms", "gpu_compute", "latency_ms"),
        ("Host->Host: cpu_n1 vs gpu_transfer_predict", "cpu_n1", "latency_ms", "gpu_transfer_predict", "latency_ms"),
        ("Host->Host: cpu_nall vs gpu_transfer_predict", "cpu_nall", "latency_ms", "gpu_transfer_predict", "latency_ms"),
        ("CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall", "cpu_n1", "latency_ms", "cpu_nall", "latency_ms"),
        ("CPU Scaling (E2E): cpu_n1 vs cpu_nall", "cpu_n1", "full_e2e_ms", "cpu_nall", "full_e2e_ms"),
    ]

    rows = []
    for label, m_base, col_base, m_target, col_target in comparisons:
        for bs in batch_sizes:
            x = raw[(raw["mode"] == m_base) & (raw["batch_size"] == bs)][col_base].to_numpy(dtype=np.float64)
            y = raw[(raw["mode"] == m_target) & (raw["batch_size"] == bs)][col_target].to_numpy(dtype=np.float64)

            med_x, med_y = float(np.median(x)), float(np.median(y))
            mean_x, mean_y = float(np.mean(x)), float(np.mean(y))
            p95_x, p95_y = float(np.percentile(x, 95)), float(np.percentile(y, 95))

            tp_x = bs / (med_x / 1000.0)
            tp_y = bs / (med_y / 1000.0)

            u_stat, mw_p = stats.mannwhitneyu(x, y, alternative="two-sided")
            t_stat, welch_p = stats.ttest_ind(x, y, equal_var=False)
            cd = cliffs_delta(x, y)

            rows.append({
                "comparison": label,
                "baseline_mode": m_base,
                "target_mode": m_target,
                "batch_size": bs,
                "baseline_median_ms": med_x,
                "target_median_ms": med_y,
                "median_speedup_x": med_x / med_y,
                "mean_speedup_x": mean_x / mean_y,
                "p95_speedup_x": p95_x / p95_y,
                "baseline_p95_ms": p95_x,
                "target_p95_ms": p95_y,
                "baseline_throughput_rows_s": tp_x,
                "target_throughput_rows_s": tp_y,
                "throughput_diff_rows_s": tp_y - tp_x,
                "mann_whitney_u": float(u_stat),
                "mann_whitney_p": float(mw_p),
                "welch_t_p": float(welch_p),
                "cliffs_delta": cd,
            })

    df = pd.DataFrame(rows)
    df.to_csv(table_dir / "pairwise_comparisons.csv", index=False)
    return df


def compute_e2e_decomposition(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    table_dir: Path,
    batch_sizes: Sequence[int],
) -> pd.DataFrame:
    """Decompose gpu_full_e2e, cpu_n1, and cpu_nall E2E from per-iteration measurements."""
    rows = []
    for bs in batch_sizes:
        gfe_raw = raw[(raw["mode"] == "gpu_full_e2e") & (raw["batch_size"] == bs)]
        c1_raw = raw[(raw["mode"] == "cpu_n1") & (raw["batch_size"] == bs)]
        ca_raw = raw[(raw["mode"] == "cpu_nall") & (raw["batch_size"] == bs)]

        gfe_e2e = gfe_raw["full_e2e_ms"].to_numpy(dtype=np.float64)
        gfe_prep = gfe_raw["preprocess_ms"].to_numpy(dtype=np.float64)
        gfe_h2d = gfe_raw["h2d_ms"].to_numpy(dtype=np.float64)
        gfe_pred = gfe_raw["predict_ms"].to_numpy(dtype=np.float64)
        gfe_d2h = gfe_raw["d2h_ms"].to_numpy(dtype=np.float64)
        gfe_gpu_stages = gfe_h2d + gfe_pred + gfe_d2h

        g_total = float(np.median(gfe_e2e))
        g_prep = float(np.median(gfe_prep))
        g_h2d = float(np.median(gfe_h2d))
        g_pred = float(np.median(gfe_pred))
        g_d2h = float(np.median(gfe_d2h))
        g_gpu_stages = float(np.median(gfe_gpu_stages))
        g_residual = float(np.median(gfe_e2e - (gfe_prep + gfe_gpu_stages)))

        prep_pct_med = float(np.median((gfe_prep / gfe_e2e) * 100.0))
        gpu_pct_med = float(np.median((gfe_gpu_stages / gfe_e2e) * 100.0))

        c1_sum = summary[(summary["mode"] == "cpu_n1") & (summary["batch_size"] == bs)].iloc[0]
        ca_sum = summary[(summary["mode"] == "cpu_nall") & (summary["batch_size"] == bs)].iloc[0]

        def _optional_median(df_sub: pd.DataFrame, col: str) -> float:
            if col not in df_sub.columns:
                return np.nan
            vals = df_sub[col].dropna()
            return float(vals.median()) if not vals.empty else np.nan

        rows.append({
            "batch_size": bs,
            "gpu_e2e_median_ms": g_total,
            "gpu_preprocess_ms": g_prep,
            "gpu_h2d_ms": g_h2d,
            "gpu_predict_ms": g_pred,
            "gpu_d2h_ms": g_d2h,
            "gpu_stages_sum_ms": g_gpu_stages,
            "gpu_unsplit_residual_ms": g_residual,
            "gpu_preprocess_pct_of_e2e": prep_pct_med,
            "gpu_stages_pct_of_e2e": gpu_pct_med,
            "cpu_n1_e2e_median_ms": float(c1_raw["full_e2e_ms"].median()),
            "cpu_n1_preprocess_ms": float(c1_raw["preprocess_ms"].median()),
            "cpu_n1_e2e_predict_ms": _optional_median(c1_raw, "cpu_predict_ms"),
            "cpu_n1_predict_ms": float(c1_sum["median_ms"]),
            "cpu_nall_e2e_median_ms": float(ca_raw["full_e2e_ms"].median()),
            "cpu_nall_preprocess_ms": float(ca_raw["preprocess_ms"].median()),
            "cpu_nall_e2e_predict_ms": _optional_median(ca_raw, "cpu_predict_ms"),
            "cpu_nall_predict_ms": float(ca_sum["median_ms"]),
        })
    df = pd.DataFrame(rows)
    df.to_csv(table_dir / "e2e_stage_decomposition.csv", index=False)
    return df


def compute_cold_start_and_amortization(
    summary: pd.DataFrame,
    table_dir: Path,
    modes: Sequence[str],
    batch_sizes: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize cold-start costs and compute batch break-even amortization."""
    cs_rows = []
    for mode in modes:
        sub = summary[summary["mode"] == mode]
        jb = sub["joblib_load_ms"].to_numpy(dtype=np.float64)
        gl = sub["gpu_model_load_ms"].dropna().to_numpy(dtype=np.float64)
        total_cs = jb + (gl if len(gl) == len(jb) else 0.0)
        cs_rows.append({
            "mode": mode,
            "n_runs": len(sub),
            "joblib_load_median_ms": float(np.median(jb)),
            "joblib_load_mean_ms": float(np.mean(jb)),
            "joblib_load_std_ms": float(np.std(jb, ddof=1)),
            "joblib_load_min_ms": float(np.min(jb)),
            "joblib_load_max_ms": float(np.max(jb)),
            "gpu_load_median_ms": float(np.median(gl)) if len(gl) > 0 else np.nan,
            "gpu_load_mean_ms": float(np.mean(gl)) if len(gl) > 0 else np.nan,
            "gpu_load_std_ms": float(np.std(gl, ddof=1)) if len(gl) > 1 else np.nan,
            "gpu_load_min_ms": float(np.min(gl)) if len(gl) > 0 else np.nan,
            "gpu_load_max_ms": float(np.max(gl)) if len(gl) > 0 else np.nan,
            "total_cold_start_median_ms": float(np.median(total_cs)),
            "total_cold_start_mean_ms": float(np.mean(total_cs)),
        })
    cs_df = pd.DataFrame(cs_rows)
    cs_df.to_csv(table_dir / "cold_start_summary.csv", index=False)

    # Amortization: how many warm batches needed to offset GPU extra load time?
    # Extra GPU cold-start vs CPU (median across all GPU runs vs CPU runs)
    gpu_cs_med = float((summary[summary["mode"] == "gpu_full_e2e"]["joblib_load_ms"] +
                        summary[summary["mode"] == "gpu_full_e2e"]["gpu_model_load_ms"]).median())
    c1_cs_med = float(summary[summary["mode"] == "cpu_n1"]["joblib_load_ms"].median())
    ca_cs_med = float(summary[summary["mode"] == "cpu_nall"]["joblib_load_ms"].median())

    amort_rows = []
    for bs in batch_sizes:
        g_e2e = float(summary[(summary["mode"] == "gpu_full_e2e") & (summary["batch_size"] == bs)]["full_e2e_median_ms"].iloc[0])
        c1_e2e = float(summary[(summary["mode"] == "cpu_n1") & (summary["batch_size"] == bs)]["full_e2e_median_ms"].iloc[0])
        ca_e2e = float(summary[(summary["mode"] == "cpu_nall") & (summary["batch_size"] == bs)]["full_e2e_median_ms"].iloc[0])

        extra_cs_vs_c1 = gpu_cs_med - c1_cs_med
        extra_cs_vs_ca = gpu_cs_med - ca_cs_med
        save_vs_c1 = c1_e2e - g_e2e
        save_vs_ca = ca_e2e - g_e2e

        batches_to_amort_c1 = (extra_cs_vs_c1 / save_vs_c1) if save_vs_c1 > 0 else np.inf
        batches_to_amort_ca = (extra_cs_vs_ca / save_vs_ca) if save_vs_ca > 0 else np.inf

        amort_rows.append({
            "batch_size": bs,
            "gpu_cold_start_median_ms": gpu_cs_med,
            "cpu_n1_cold_start_median_ms": c1_cs_med,
            "cpu_nall_cold_start_median_ms": ca_cs_med,
            "extra_gpu_cold_start_vs_cpu_n1_ms": extra_cs_vs_c1,
            "extra_gpu_cold_start_vs_cpu_nall_ms": extra_cs_vs_ca,
            "warm_e2e_saving_vs_cpu_n1_ms": save_vs_c1,
            "warm_e2e_saving_vs_cpu_nall_ms": save_vs_ca,
            "batches_to_amortize_vs_cpu_n1": batches_to_amort_c1,
            "rows_to_amortize_vs_cpu_n1": batches_to_amort_c1 * bs,
            "batches_to_amortize_vs_cpu_nall": batches_to_amort_ca,
            "rows_to_amortize_vs_cpu_nall": batches_to_amort_ca * bs,
        })
    amort_df = pd.DataFrame(amort_rows)
    amort_df.to_csv(table_dir / "cold_start_amortization.csv", index=False)
    return cs_df, amort_df


# ---------------------------------------------------------------------------
# Plotting Functions
# ---------------------------------------------------------------------------
def plot_fig1_latency_scaling(
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    fig_dir: Path,
    batch_sizes: Sequence[int],
) -> None:
    plt, ticker = _get_plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharex=True)

    # Panel A: Predict-Only / GPU Compute & Transfer
    ax = axes[0]
    for mode in ["cpu_n1", "cpu_nall", "gpu_transfer_predict", "gpu_compute"]:
        sub = summary[summary["mode"] == mode].sort_values("batch_size")
        x = sub["batch_size"].to_numpy()
        med = sub["median_ms"].to_numpy()
        p25 = raw[raw["mode"] == mode].groupby("batch_size")["latency_ms"].quantile(0.25).reindex(batch_sizes).to_numpy()
        p75 = raw[raw["mode"] == mode].groupby("batch_size")["latency_ms"].quantile(0.75).reindex(batch_sizes).to_numpy()
        ax.plot(x, med, marker=MODE_MARKERS[mode], color=MODE_COLORS[mode], lw=2, ms=6, label=MODE_LABELS[mode])
        ax.fill_between(x, p25, p75, color=MODE_COLORS[mode], alpha=0.15)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Latency (ms, log scale)")
    ax.set_title("A. Predict-Only / GPU Compute & Transfer (Median + IQR)")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)

    if 2048 <= max(batch_sizes):
        ax.annotate("CPU n=-1 < n=1\ncrossover (~2,208)", xy=(2208, 70), xytext=(220, 145),
                    arrowprops=dict(arrowstyle="->", color="#444", lw=1.0),
                    fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb", alpha=0.9))

    # Panel B: Full End-to-End (Raw DataFrame -> Host Predictions)
    ax = axes[1]
    for mode in ["cpu_n1", "cpu_nall", "gpu_full_e2e"]:
        sub = summary[summary["mode"] == mode].sort_values("batch_size")
        x = sub["batch_size"].to_numpy()
        med = sub["full_e2e_median_ms"].to_numpy()
        p25 = raw[raw["mode"] == mode].groupby("batch_size")["full_e2e_ms"].quantile(0.25).reindex(batch_sizes).to_numpy()
        p75 = raw[raw["mode"] == mode].groupby("batch_size")["full_e2e_ms"].quantile(0.75).reindex(batch_sizes).to_numpy()
        lbl = "GPU Full E2E" if mode == "gpu_full_e2e" else f"{MODE_LABELS[mode]} E2E"
        ax.plot(x, med, marker=MODE_MARKERS[mode], color=MODE_COLORS[mode], lw=2, ms=6, label=lbl)
        ax.fill_between(x, p25, p75, color=MODE_COLORS[mode], alpha=0.15)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Full E2E Latency (ms, log scale)")
    ax.set_title("B. Full End-to-End Latency (Median + IQR)")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="upper left", frameon=True)

    gfe_sub = summary[summary["mode"] == "gpu_full_e2e"]
    if not gfe_sub.empty:
        min_row = gfe_sub.loc[gfe_sub["full_e2e_median_ms"].idxmin()]
        min_bs, min_lat = int(min_row["batch_size"]), float(min_row["full_e2e_median_ms"])
        ax.annotate(f"GPU E2E min: {min_lat:.2f} ms\n(batch={min_bs})", xy=(min_bs, min_lat),
                    xytext=(min_bs * 2.2, min_lat * 0.72),
                    arrowprops=dict(arrowstyle="->", color=MODE_COLORS["gpu_full_e2e"], lw=1.0),
                    fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb", alpha=0.9))

    fig.suptitle("DeliverIQ Inference Latency Scaling Across Batch Sizes", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig1_latency_scaling.png")
    plt.close(fig)


def plot_fig2_throughput_scaling(
    summary: pd.DataFrame,
    fig_dir: Path,
    batch_sizes: Sequence[int],
) -> None:
    plt, ticker = _get_plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharex=True)

    ax = axes[0]
    for mode in ["cpu_n1", "cpu_nall", "gpu_transfer_predict", "gpu_compute"]:
        sub = summary[summary["mode"] == mode].sort_values("batch_size")
        ax.plot(sub["batch_size"], sub["median_throughput_rows_s"],
                marker=MODE_MARKERS[mode], color=MODE_COLORS[mode], lw=2, ms=6, label=MODE_LABELS[mode])

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Throughput (rows/sec, log scale)")
    ax.set_title("A. Predict-Only / GPU Compute & Transfer Throughput")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    gc_sub = summary[summary["mode"] == "gpu_compute"]
    if not gc_sub.empty:
        peak_row = gc_sub.loc[gc_sub["median_throughput_rows_s"].idxmax()]
        peak_bs, peak_tp = int(peak_row["batch_size"]), float(peak_row["median_throughput_rows_s"])
        ax.annotate(f"Peak: {peak_tp / 1e6:.2f}M rows/s", xy=(peak_bs, peak_tp),
                    xytext=(max(1, peak_bs // 8), peak_tp * 1.6),
                    arrowprops=dict(arrowstyle="->", color=MODE_COLORS["gpu_compute"], lw=1.0),
                    fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb"))

    ax = axes[1]
    for mode in ["cpu_n1", "cpu_nall", "gpu_full_e2e"]:
        sub = summary[summary["mode"] == mode].sort_values("batch_size")
        tp = sub["batch_size"] / (sub["full_e2e_median_ms"] / 1000.0)
        lbl = "GPU Full E2E" if mode == "gpu_full_e2e" else f"{MODE_LABELS[mode]} E2E"
        ax.plot(sub["batch_size"], tp,
                marker=MODE_MARKERS[mode], color=MODE_COLORS[mode], lw=2, ms=6, label=lbl)

    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Full E2E Throughput (rows/sec, log scale)")
    ax.set_title("B. Full End-to-End Throughput")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="lower right", frameon=True)
    gfe_sub = summary[summary["mode"] == "gpu_full_e2e"]
    if not gfe_sub.empty:
        tp_series = gfe_sub["batch_size"] / (gfe_sub["full_e2e_median_ms"] / 1000.0)
        idx_max = tp_series.idxmax()
        peak_bs = int(gfe_sub.loc[idx_max, "batch_size"])
        peak_tp = float(tp_series.loc[idx_max])
        ax.annotate(f"GPU E2E Peak: {peak_tp / 1e3:.0f}k rows/s", xy=(peak_bs, peak_tp),
                    xytext=(max(1, peak_bs // 12), peak_tp * 1.25),
                    arrowprops=dict(arrowstyle="->", color=MODE_COLORS["gpu_full_e2e"], lw=1.0),
                    fontsize=8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#bbb"))

    fig.suptitle("DeliverIQ Throughput Scaling (Median Latency Basis)", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig2_throughput_scaling.png")
    plt.close(fig)


def plot_fig3_speedup_curves(
    pairwise_df: pd.DataFrame,
    fig_dir: Path,
    batch_sizes: Sequence[int],
) -> None:
    plt, ticker = _get_plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0), sharex=True)

    # Panel A: Predict-Only & Host->Host Speedups
    ax = axes[0]
    curves_a = [
        ("Predict-Only: cpu_n1 vs gpu_compute", "GPU Compute vs CPU n=1", "#2ca02c", "^", "-"),
        ("Predict-Only: cpu_nall vs gpu_compute", "GPU Compute vs CPU n=-1", "#2ca02c", "s", "--"),
        ("Host->Host: cpu_n1 vs gpu_transfer_predict", "GPU Transfer+Pred vs CPU n=1", "#9467bd", "D", "-"),
        ("Host->Host: cpu_nall vs gpu_transfer_predict", "GPU Transfer+Pred vs CPU n=-1", "#9467bd", "o", "--"),
        ("CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall", "CPU n=-1 vs CPU n=1", "#ff7f0e", "v", ":"),
    ]
    for comp, lbl, col, mk, ls in curves_a:
        sub = pairwise_df[pairwise_df["comparison"] == comp].sort_values("batch_size")
        ax.plot(sub["batch_size"], sub["median_speedup_x"], marker=mk, color=col, ls=ls, lw=2, ms=5.5, label=lbl)

    ax.axhline(1.0, color="black", lw=1.1, ls="-.", alpha=0.7, label="1.0x Parity")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Speedup Ratio (x, log scale)")
    ax.set_title("A. Predict-Only & Transfer+Predict Speedups")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="lower left", fontsize=8, frameon=True)

    # Panel B: Full E2E Speedups (Median vs P95)
    ax = axes[1]
    curves_b = [
        ("E2E: cpu_n1 vs gpu_full_e2e", "GPU E2E vs CPU n=1 (Median)", "#d62728", "o", "-", "median_speedup_x"),
        ("E2E: cpu_n1 vs gpu_full_e2e", "GPU E2E vs CPU n=1 (P95)", "#d62728", "o", "--", "p95_speedup_x"),
        ("E2E: cpu_nall vs gpu_full_e2e", "GPU E2E vs CPU n=-1 (Median)", "#1f77b4", "s", "-", "median_speedup_x"),
        ("CPU Scaling (E2E): cpu_n1 vs cpu_nall", "CPU n=-1 vs CPU n=1 (E2E Median)", "#ff7f0e", "^", ":", "median_speedup_x"),
    ]
    for comp, lbl, col, mk, ls, metric_col in curves_b:
        sub = pairwise_df[pairwise_df["comparison"] == comp].sort_values("batch_size")
        ax.plot(sub["batch_size"], sub[metric_col], marker=mk, color=col, ls=ls, lw=2, ms=5.5, label=lbl)

    ax.axhline(1.0, color="black", lw=1.1, ls="-.", alpha=0.7, label="1.0x Parity")
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Speedup Ratio (x)")
    ax.set_title("B. Full End-to-End Speedup Ratios")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    fig.suptitle("DeliverIQ Speedup Ratios & Crossover Points", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig3_speedup_curves.png")
    plt.close(fig)


def plot_fig4_e2e_stage_breakdown(
    decomp_df: pd.DataFrame,
    fig_dir: Path,
    batch_sizes: Sequence[int],
) -> None:
    plt, _ = _get_plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))
    x = np.arange(len(batch_sizes))
    width = 0.6

    # Panel A: GPU Full E2E absolute stage breakdown (ms)
    ax = axes[0]
    prep = decomp_df["gpu_preprocess_ms"].to_numpy()
    h2d = decomp_df["gpu_h2d_ms"].to_numpy()
    pred = decomp_df["gpu_predict_ms"].to_numpy()
    d2h = decomp_df["gpu_d2h_ms"].to_numpy()
    res = np.maximum(decomp_df["gpu_unsplit_residual_ms"].to_numpy(), 0.0)

    ax.bar(x, prep, width, label="CPU Preprocess (prep.transform)", color="#1f77b4")
    ax.bar(x, h2d, width, bottom=prep, label="H2D Transfer", color="#ff7f0e")
    ax.bar(x, pred, width, bottom=prep + h2d, label="GPU Predict", color="#2ca02c")
    ax.bar(x, d2h, width, bottom=prep + h2d + pred, label="D2H Transfer", color="#9467bd")
    ax.bar(x, res, width, bottom=prep + h2d + pred + d2h, label="Unsplit Loop Overhead", color="#7f7f7f", alpha=0.6)

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Median Latency (ms)")
    ax.set_title("A. GPU Full E2E Stage Breakdown (Absolute ms)")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Panel B: Percentage share of GPU Full E2E (from per-iteration decomposition)
    ax = axes[1]
    prep_pct = decomp_df["gpu_preprocess_pct_of_e2e"].to_numpy()
    gpu_pct = decomp_df["gpu_stages_pct_of_e2e"].to_numpy()
    res_pct = np.maximum(100.0 - prep_pct - gpu_pct, 0.0)

    ax.bar(x, prep_pct, width, label="CPU Preprocess %", color="#1f77b4")
    ax.bar(x, gpu_pct, width, bottom=prep_pct, label="GPU Stages (H2D+Pred+D2H) %", color="#2ca02c")
    ax.bar(x, res_pct, width, bottom=prep_pct + gpu_pct, label="Loop/Sync Residual %", color="#7f7f7f", alpha=0.6)

    for i in range(len(x)):
        ax.text(x[i], prep_pct[i] / 2, f"{prep_pct[i]:.1f}%", ha="center", va="center", color="white", fontsize=8, fontweight="bold")
        ax.text(x[i], prep_pct[i] + gpu_pct[i] + 1.5, f"GPU\n{gpu_pct[i]:.1f}%", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_ylim(0, 128)
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Share of GPU Full E2E Latency (%)")
    ax.set_title("B. Amdahl's Law Bottleneck: CPU Preprocess Share")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    fig.suptitle("DeliverIQ End-to-End Stage Decomposition", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig4_e2e_stage_breakdown.png")
    plt.close(fig)


def plot_fig5_variability_and_outliers(
    raw: pd.DataFrame,
    details_df: pd.DataFrame,
    fig_dir: Path,
    modes: Sequence[str],
    batch_sizes: Sequence[int],
) -> None:
    plt, ticker = _get_plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Panel A: Boxplot + outliers for gpu_full_e2e vs cpu_n1 E2E
    ax = axes[0]
    positions_gpu = np.arange(len(batch_sizes)) * 2.2 + 0.4
    positions_cpu = np.arange(len(batch_sizes)) * 2.2 - 0.4

    data_cpu = [raw[(raw["mode"] == "cpu_n1") & (raw["batch_size"] == bs)]["full_e2e_ms"].to_numpy() for bs in batch_sizes]
    data_gpu = [raw[(raw["mode"] == "gpu_full_e2e") & (raw["batch_size"] == bs)]["full_e2e_ms"].to_numpy() for bs in batch_sizes]

    bp1 = ax.boxplot(data_cpu, positions=positions_cpu, widths=0.65, patch_artist=True,
                     boxprops=dict(facecolor=MODE_COLORS["cpu_n1"], alpha=0.6),
                     medianprops=dict(color="black", lw=1.5),
                     flierprops=dict(marker="o", markersize=4, markerfacecolor=MODE_COLORS["cpu_n1"], alpha=0.7))
    bp2 = ax.boxplot(data_gpu, positions=positions_gpu, widths=0.65, patch_artist=True,
                     boxprops=dict(facecolor=MODE_COLORS["gpu_full_e2e"], alpha=0.6),
                     medianprops=dict(color="black", lw=1.5),
                     flierprops=dict(marker="D", markersize=4.5, markerfacecolor=MODE_COLORS["gpu_full_e2e"], alpha=0.85))

    ax.set_yscale("log")
    ax.set_xticks(np.arange(len(batch_sizes)) * 2.2)
    ax.set_xticklabels([str(b) for b in batch_sizes])
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Full E2E Latency (ms, log scale)")
    ax.set_title("A. E2E Distribution & Periodic Outlier Spikes")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend([bp1["boxes"][0], bp2["boxes"][0]], ["CPU (n_jobs=1) E2E", "GPU Full E2E"], loc="upper left", frameon=True)

    # Panel B: CV% across all configs
    ax = axes[1]
    for mode in modes:
        sub = details_df[details_df["mode"] == mode].sort_values("batch_size")
        ax.plot(sub["batch_size"], sub["cv_pct"], marker=MODE_MARKERS[mode], color=MODE_COLORS[mode], lw=2, ms=5.5, label=MODE_LABELS[mode])

    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_sizes)
    ax.get_xaxis().set_major_formatter(ticker.ScalarFormatter())
    ax.set_xlabel("Batch Size (rows)")
    ax.set_ylabel("Coefficient of Variation (Std / Mean, %)")
    ax.set_title(f"B. Latency Variability (CV %) Across {len(details_df)} Configs")
    ax.grid(True, which="both", ls="--", alpha=0.35)
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    fig.suptitle("DeliverIQ Latency Variability, Skewness & Outlier Diagnostics", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig5_variability_and_outliers.png")
    plt.close(fig)


def plot_fig6_cold_start_amortization(
    cs_df: pd.DataFrame,
    summary: pd.DataFrame,
    fig_dir: Path,
    modes: Sequence[str],
    batch_sizes: Sequence[int],
) -> None:
    plt, _ = _get_plt()
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.0))

    # Panel A: Cold-start component breakdown across modes
    ax = axes[0]
    x = np.arange(len(modes))
    jb = [float(cs_df[cs_df["mode"] == m]["joblib_load_median_ms"].iloc[0]) for m in modes]
    gl = [float(cs_df[cs_df["mode"] == m]["gpu_load_median_ms"].fillna(0).iloc[0]) for m in modes]

    ax.bar(x, jb, 0.55, label="joblib.load() (CPU Model + Prep)", color="#1f77b4")
    ax.bar(x, gl, 0.55, bottom=jb, label="nvforest.load_from_sklearn() + CUDA Init", color="#2ca02c")
    for i in range(len(modes)):
        tot = jb[i] + gl[i]
        ax.text(x[i], tot + 60, f"{tot:.0f} ms", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels([MODE_LABELS[m] for m in modes], rotation=18, ha="right")
    ax.set_ylabel("Median Cold-Start Time (ms)")
    ax.set_ylim(0, max(np.array(jb) + np.array(gl)) * 1.32)
    ax.set_title("A. Cold-Start Initialization Overhead (Median Components)")
    ax.grid(True, axis="y", ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=8, frameon=True)

    # Panel B: Cumulative time vs N batches
    ax = axes[1]
    n_batches = np.arange(1, 101)
    gpu_cs = float(cs_df[cs_df["mode"] == "gpu_full_e2e"]["total_cold_start_median_ms"].iloc[0])
    c1_cs = float(cs_df[cs_df["mode"] == "cpu_n1"]["total_cold_start_median_ms"].iloc[0])

    preferred = [128, 1024, 8192]
    selected_bs = [b for b in preferred if b in batch_sizes]
    if not selected_bs:
        selected_bs = list(batch_sizes[:3]) if len(batch_sizes) <= 3 else [batch_sizes[0], batch_sizes[len(batch_sizes) // 2], batch_sizes[-1]]
    palette = ["#ff7f0e", "#9467bd", "#2ca02c"]

    for bs, col in zip(selected_bs, palette):
        g_e2e = float(summary[(summary["mode"] == "gpu_full_e2e") & (summary["batch_size"] == bs)]["full_e2e_median_ms"].iloc[0])
        c1_e2e = float(summary[(summary["mode"] == "cpu_n1") & (summary["batch_size"] == bs)]["full_e2e_median_ms"].iloc[0])
        ax.plot(n_batches, (c1_cs + n_batches * c1_e2e) / 1000.0, ls="--", color=col, lw=1.8, label=f"CPU n=1 (bs={bs})")
        ax.plot(n_batches, (gpu_cs + n_batches * g_e2e) / 1000.0, ls="-", color=col, lw=2.2, label=f"GPU E2E (bs={bs})")

    ax.set_xlabel("Number of Warm Batches Processed (N)")
    ax.set_ylabel("Cumulative Wall Time: Cold-Start + N×E2E (sec)")
    ax.set_title("B. Cold-Start Amortization Break-Even Curves")
    ax.grid(True, ls="--", alpha=0.35)
    ax.legend(loc="upper left", fontsize=7.8, ncol=2, frameon=True)

    fig.suptitle("DeliverIQ Cold-Start Costs vs Warm Inference Amortization", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(fig_dir / "fig6_cold_start_amortization.png")
    plt.close(fig)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Statistical analysis and visualization for DeliverIQ benchmark runs."
    )
    parser.add_argument(
        "--run-id",
        type=str,
        required=True,
        help="Benchmark run directory name under results/ (e.g. 20261223T142015Z_phase1_full).",
    )
    parser.add_argument(
        "--results-root",
        type=str,
        default=str(DEFAULT_RESULTS_ROOT),
        help="Root directory containing benchmark run subdirectories.",
    )
    parser.add_argument(
        "--output-root",
        type=str,
        default=str(DEFAULT_OUTPUT_ROOT),
        help="Root directory where analysis outputs/<run_id>/ will be written.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    results_dir, out_dir, fig_dir, table_dir = resolve_run_paths(
        args.run_id,
        results_root=Path(args.results_root),
        output_root=Path(args.output_root),
    )
    fig_dir.mkdir(parents=True, exist_ok=True)
    table_dir.mkdir(parents=True, exist_ok=True)

    raw, summary, metadata = load_data(results_dir)
    modes = [m for m in MODES if m in set(summary["mode"])]
    batch_sizes = sorted(int(b) for b in summary["batch_size"].unique())

    integrity = verify_integrity(raw, summary)
    details_df = compute_detailed_35_configs(raw, summary, table_dir, modes, batch_sizes)
    pairwise_df = compute_pairwise_comparisons(raw, summary, table_dir, batch_sizes)
    decomp_df = compute_e2e_decomposition(raw, summary, table_dir, batch_sizes)
    cs_df, amort_df = compute_cold_start_and_amortization(summary, table_dir, modes, batch_sizes)

    # Crossover analysis
    crossovers = {}
    for comp_name, grp in pairwise_df.groupby("comparison"):
        grp = grp.sort_values("batch_size")
        bs_list = grp["batch_size"].tolist()
        y_base = grp["baseline_median_ms"].tolist()
        y_targ = grp["target_median_ms"].tolist()
        cross_med = log_linear_crossover(bs_list, y_base, y_targ)

        y_base_p95 = grp["baseline_p95_ms"].tolist()
        y_targ_p95 = grp["target_p95_ms"].tolist()
        cross_p95 = log_linear_crossover(bs_list, y_base_p95, y_targ_p95)
        crossovers[comp_name] = {"median_crossover": cross_med, "p95_crossover": cross_p95}

    # Check iter=0 vs iter=1..N stability across all configs
    iter0_rows = []
    for mode in modes:
        for bs in batch_sizes:
            sub = raw[(raw["mode"] == mode) & (raw["batch_size"] == bs)]
            i0 = float(sub.loc[sub["iter"] == 0, "latency_ms"].iloc[0])
            rest_med = float(sub.loc[sub["iter"] > 0, "latency_ms"].median())
            iter0_rows.append({
                "mode": mode, "batch_size": bs,
                "iter0_ms": i0, "iter1_29_median_ms": rest_med,
                "iter0_ratio": i0 / rest_med,
            })
    iter0_df = pd.DataFrame(iter0_rows)
    iter0_df.to_csv(table_dir / "iter0_vs_rest.csv", index=False)

    # Generate all 6 figures
    plot_fig1_latency_scaling(raw, summary, fig_dir, batch_sizes)
    plot_fig2_throughput_scaling(summary, fig_dir, batch_sizes)
    plot_fig3_speedup_curves(pairwise_df, fig_dir, batch_sizes)
    plot_fig4_e2e_stage_breakdown(decomp_df, fig_dir, batch_sizes)
    plot_fig5_variability_and_outliers(raw, details_df, fig_dir, modes, batch_sizes)
    plot_fig6_cold_start_amortization(cs_df, summary, fig_dir, modes, batch_sizes)

    # Save summary JSON of key checks
    report_meta = {
        "run_id": args.run_id,
        "integrity": integrity,
        "crossovers": crossovers,
        "gpu_full_e2e_spikes": raw[(raw["mode"] == "gpu_full_e2e") & (raw["latency_ms"] > 50.0)][
            ["batch_size", "iter", "latency_ms", "preprocess_ms", "h2d_ms", "predict_ms", "d2h_ms"]
        ].to_dict(orient="records"),
    }
    (out_dir / "analysis_summary.json").write_text(json.dumps(report_meta, indent=2), encoding="utf-8")
    print("ANALYSIS_COMPLETE")
    print("Outputs written to:", out_dir)


if __name__ == "__main__":
    main()
