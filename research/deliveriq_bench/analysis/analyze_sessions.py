"""Session-aware statistical analysis for independent DeliverIQ benchmark sessions.

Computes per-session summaries, pooled estimates with 95% session-cluster
bootstrap confidence intervals (preserving session identity and within-session
correlation), and paired mode comparisons where configurations share identical
input_hash per session.

Outputs machine-readable CSVs, JSON metadata, and a Markdown report without
modifying any raw benchmark results.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
from scipy import stats

BENCH_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_RESULTS_ROOT = BENCH_ROOT / "results"
DEFAULT_OUTPUT_ROOT = BENCH_ROOT / "analysis" / "outputs"

MODES = ["cpu_n1", "cpu_nall", "gpu_compute", "gpu_transfer_predict", "gpu_full_e2e"]

COMPARISON_SPECS = [
    ("E2E: cpu_n1 vs gpu_full_e2e", "cpu_n1", "full_e2e_ms", "gpu_full_e2e", "latency_ms"),
    ("E2E: cpu_nall vs gpu_full_e2e", "cpu_nall", "full_e2e_ms", "gpu_full_e2e", "latency_ms"),
    ("Predict-Only: cpu_n1 vs gpu_compute", "cpu_n1", "latency_ms", "gpu_compute", "latency_ms"),
    ("Predict-Only: cpu_nall vs gpu_compute", "cpu_nall", "latency_ms", "gpu_compute", "latency_ms"),
    ("Host->Host: cpu_n1 vs gpu_transfer_predict", "cpu_n1", "latency_ms", "gpu_transfer_predict", "latency_ms"),
    ("Host->Host: cpu_nall vs gpu_transfer_predict", "cpu_nall", "latency_ms", "gpu_transfer_predict", "latency_ms"),
    ("CPU Scaling (Predict-Only): cpu_n1 vs cpu_nall", "cpu_n1", "latency_ms", "cpu_nall", "latency_ms"),
    ("CPU Scaling (E2E): cpu_n1 vs cpu_nall", "cpu_n1", "full_e2e_ms", "cpu_nall", "full_e2e_ms"),
]


def discover_session_dirs(
    run_dirs: Sequence[Path] | None = None,
    suite_id: str | None = None,
    results_root: Path | None = None,
) -> list[Path]:
    """Locate session result directories either from explicit paths or a suite_id prefix."""
    if run_dirs:
        dirs = [Path(d).resolve() for d in run_dirs]
    else:
        if not suite_id:
            raise ValueError("Provide either run_dirs or suite_id.")
        root = (results_root or DEFAULT_RESULTS_ROOT).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"Results root not found: {root}")
        dirs = sorted(p for p in root.iterdir() if p.is_dir() and p.name.startswith(suite_id))

    if not dirs:
        raise FileNotFoundError(f"No session directories found for suite_id={suite_id!r}.")
    for d in dirs:
        if not (d / "raw_measurements.csv").is_file() or not (d / "run_metadata.json").is_file():
            raise FileNotFoundError(f"Missing raw_measurements.csv or run_metadata.json in {d}")
    return dirs


def load_sessions(session_dirs: Sequence[Path]) -> tuple[pd.DataFrame, list[dict[str, Any]]]:
    """Load raw measurements and metadata across independent sessions, verifying uniqueness."""
    frames: list[pd.DataFrame] = []
    metas: list[dict[str, Any]] = []
    seen_session_ids: set[str] = set()
    seen_run_ids: set[str] = set()

    for idx, s_dir in enumerate(session_dirs, start=1):
        meta = json.loads((s_dir / "run_metadata.json").read_text(encoding="utf-8"))
        raw = pd.read_csv(s_dir / "raw_measurements.csv")
        run_id = str(meta.get("run_id") or s_dir.name)
        session_id = str(meta.get("session_id") or f"session_{idx:02d}")

        if run_id in seen_run_ids:
            raise ValueError(f"Duplicate run_id detected across sessions: {run_id}")
        if session_id in seen_session_ids:
            raise ValueError(f"Duplicate session_id detected across sessions: {session_id}")

        seen_run_ids.add(run_id)
        seen_session_ids.add(session_id)

        raw = raw.copy()
        raw["session_id"] = session_id
        raw["session_run_id"] = run_id
        raw["session_seed"] = meta.get("config", {}).get("seed")
        raw["session_order_seed"] = meta.get("config", {}).get("order_seed")
        frames.append(raw)
        metas.append(meta)

    combined = pd.concat(frames, ignore_index=True)
    return combined, metas


def session_cluster_bootstrap_ci(
    session_arrays: Sequence[np.ndarray],
    stat_fn: Any,
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Cluster bootstrap over independent sessions (preserving within-session correlation).

    Returns (point_estimate, ci_low, ci_high).
    """
    n_sessions = len(session_arrays)
    if n_sessions == 0:
        return np.nan, np.nan, np.nan

    pooled = np.concatenate(session_arrays)
    point = float(stat_fn(pooled))
    if n_sessions == 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        chosen = rng.integers(0, n_sessions, size=n_sessions)
        resampled = np.concatenate([session_arrays[i] for i in chosen])
        boot_vals[b] = float(stat_fn(resampled))

    alpha = (1.0 - ci_level) / 2.0
    low, high = np.percentile(boot_vals, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return point, float(low), float(high)


def session_cluster_bootstrap_speedup_ci(
    paired_arrays: Sequence[tuple[np.ndarray, np.ndarray]],
    n_bootstrap: int = 2000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> tuple[float, float, float]:
    """Paired cluster bootstrap over sessions for median speedup (base_med / target_med)."""
    n_sessions = len(paired_arrays)
    if n_sessions == 0:
        return np.nan, np.nan, np.nan

    base_all = np.concatenate([p[0] for p in paired_arrays])
    targ_all = np.concatenate([p[1] for p in paired_arrays])
    point = float(np.median(base_all) / np.median(targ_all))
    if n_sessions == 1:
        return point, point, point

    rng = np.random.default_rng(seed)
    boot_vals = np.empty(n_bootstrap, dtype=np.float64)
    for b in range(n_bootstrap):
        chosen = rng.integers(0, n_sessions, size=n_sessions)
        b_resamp = np.concatenate([paired_arrays[i][0] for i in chosen])
        t_resamp = np.concatenate([paired_arrays[i][1] for i in chosen])
        boot_vals[b] = float(np.median(b_resamp) / np.median(t_resamp))

    alpha = (1.0 - ci_level) / 2.0
    low, high = np.percentile(boot_vals, [alpha * 100.0, (1.0 - alpha) * 100.0])
    return point, float(low), float(high)


def compute_per_session_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Compute per-session, per-(mode, batch_size) descriptive statistics."""
    rows: list[dict[str, Any]] = []
    sessions = sorted(raw["session_id"].unique())
    modes = [m for m in MODES if m in set(raw["mode"])]
    batch_sizes = sorted(int(b) for b in raw["batch_size"].unique())

    for sid in sessions:
        for mode in modes:
            for bs in batch_sizes:
                sub = raw[(raw["session_id"] == sid) & (raw["mode"] == mode) & (raw["batch_size"] == bs)]
                if sub.empty:
                    continue
                lat = sub["latency_ms"].to_numpy(dtype=np.float64)
                med = float(np.median(lat))
                e2e_vals = sub["full_e2e_ms"].dropna().to_numpy(dtype=np.float64) if "full_e2e_ms" in sub.columns else np.array([])
                rows.append({
                    "session_id": sid,
                    "run_id": str(sub["session_run_id"].iloc[0]),
                    "seed": sub["session_seed"].iloc[0],
                    "order_seed": sub["session_order_seed"].iloc[0],
                    "mode": mode,
                    "batch_size": bs,
                    "n": len(lat),
                    "median_ms": med,
                    "p95_ms": float(np.percentile(lat, 95)),
                    "mean_ms": float(np.mean(lat)),
                    "std_ms": float(np.std(lat, ddof=1)) if len(lat) > 1 else 0.0,
                    "iqr_ms": float(np.percentile(lat, 75) - np.percentile(lat, 25)),
                    "median_throughput_rows_s": float(bs / (med / 1000.0)) if med > 0 else np.nan,
                    "full_e2e_median_ms": float(np.median(e2e_vals)) if len(e2e_vals) > 0 else np.nan,
                    "full_e2e_p95_ms": float(np.percentile(e2e_vals, 95)) if len(e2e_vals) > 0 else np.nan,
                    "full_e2e_std_ms": float(np.std(e2e_vals, ddof=1)) if len(e2e_vals) > 1 else (0.0 if len(e2e_vals) == 1 else np.nan),
                    "input_hash": str(sub["input_hash"].iloc[0]),
                })
    return pd.DataFrame(rows)


def compute_pooled_summary(
    raw: pd.DataFrame,
    per_session_df: pd.DataFrame,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> pd.DataFrame:
    """Compute pooled estimates and 95% session-cluster bootstrap CIs."""
    rows: list[dict[str, Any]] = []
    sessions = sorted(raw["session_id"].unique())
    modes = [m for m in MODES if m in set(raw["mode"])]
    batch_sizes = sorted(int(b) for b in raw["batch_size"].unique())

    for mode in modes:
        for bs in batch_sizes:
            sess_arrays: list[np.ndarray] = []
            e2e_arrays: list[np.ndarray] = []
            for sid in sessions:
                sub = raw[(raw["session_id"] == sid) & (raw["mode"] == mode) & (raw["batch_size"] == bs)]
                if not sub.empty:
                    sess_arrays.append(sub["latency_ms"].to_numpy(dtype=np.float64))
                    if "full_e2e_ms" in sub.columns:
                        e2e = sub["full_e2e_ms"].dropna().to_numpy(dtype=np.float64)
                        if len(e2e) > 0:
                            e2e_arrays.append(e2e)
            if not sess_arrays:
                continue

            pooled_lat = np.concatenate(sess_arrays)
            med, ci_low, ci_high = session_cluster_bootstrap_ci(
                sess_arrays, np.median, n_bootstrap=n_bootstrap, seed=bootstrap_seed
            )

            ps_sub = per_session_df[(per_session_df["mode"] == mode) & (per_session_df["batch_size"] == bs)]
            e2e_med, e2e_ci_low, e2e_ci_high = (
                session_cluster_bootstrap_ci(e2e_arrays, np.median, n_bootstrap=n_bootstrap, seed=bootstrap_seed + 1)
                if len(e2e_arrays) == len(sess_arrays)
                else (np.nan, np.nan, np.nan)
            )
            pooled_e2e = np.concatenate(e2e_arrays) if len(e2e_arrays) == len(sess_arrays) else np.array([])

            rows.append({
                "mode": mode,
                "batch_size": bs,
                "n_sessions": len(sess_arrays),
                "total_iterations": len(pooled_lat),
                "pooled_median_ms": med,
                "median_ci95_low_ms": ci_low,
                "median_ci95_high_ms": ci_high,
                "pooled_p95_ms": float(np.percentile(pooled_lat, 95)),
                "pooled_mean_ms": float(np.mean(pooled_lat)),
                "pooled_std_ms": float(np.std(pooled_lat, ddof=1)) if len(pooled_lat) > 1 else 0.0,
                "session_median_mean_ms": float(ps_sub["median_ms"].mean()),
                "session_median_std_ms": float(ps_sub["median_ms"].std(ddof=1)) if len(ps_sub) > 1 else 0.0,
                "pooled_throughput_rows_s": float(bs / (med / 1000.0)) if med > 0 else np.nan,
                "full_e2e_pooled_median_ms": e2e_med,
                "full_e2e_median_ci95_low_ms": e2e_ci_low,
                "full_e2e_median_ci95_high_ms": e2e_ci_high,
                "full_e2e_pooled_p95_ms": float(np.percentile(pooled_e2e, 95)) if len(pooled_e2e) > 0 else np.nan,
                "full_e2e_pooled_std_ms": float(np.std(pooled_e2e, ddof=1)) if len(pooled_e2e) > 1 else np.nan,
            })
    return pd.DataFrame(rows)


def compute_paired_comparisons(
    raw: pd.DataFrame,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> pd.DataFrame:
    """Compute session-paired comparisons where baseline and target share identical input_hash."""
    rows: list[dict[str, Any]] = []
    sessions = sorted(raw["session_id"].unique())
    batch_sizes = sorted(int(b) for b in raw["batch_size"].unique())

    for label, m_base, col_base, m_target, col_target in COMPARISON_SPECS:
        for bs in batch_sizes:
            paired_arrays: list[tuple[np.ndarray, np.ndarray]] = []
            sess_base_meds: list[float] = []
            sess_targ_meds: list[float] = []
            all_hashes_match = True

            for sid in sessions:
                sub_b = raw[(raw["session_id"] == sid) & (raw["mode"] == m_base) & (raw["batch_size"] == bs)]
                sub_t = raw[(raw["session_id"] == sid) & (raw["mode"] == m_target) & (raw["batch_size"] == bs)]
                if sub_b.empty or sub_t.empty:
                    continue
                if str(sub_b["input_hash"].iloc[0]) != str(sub_t["input_hash"].iloc[0]):
                    all_hashes_match = False
                xb = sub_b[col_base].dropna().to_numpy(dtype=np.float64)
                yt = sub_t[col_target].dropna().to_numpy(dtype=np.float64)
                if len(xb) == 0 or len(yt) == 0:
                    continue
                paired_arrays.append((xb, yt))
                sess_base_meds.append(float(np.median(xb)))
                sess_targ_meds.append(float(np.median(yt)))

            if not paired_arrays:
                continue

            speedup, sp_ci_low, sp_ci_high = session_cluster_bootstrap_speedup_ci(
                paired_arrays, n_bootstrap=n_bootstrap, seed=bootstrap_seed
            )
            sess_speedups = np.asarray(sess_base_meds) / np.asarray(sess_targ_meds)
            sess_diffs = np.asarray(sess_base_meds) - np.asarray(sess_targ_meds)

            # Paired Wilcoxon signed-rank test on session medians (N = n_sessions)
            if len(sess_diffs) >= 2 and not np.allclose(sess_diffs, 0.0):
                _, wilcoxon_p = stats.wilcoxon(sess_base_meds, sess_targ_meds, alternative="two-sided")
                wilcoxon_p_val = float(wilcoxon_p)
            else:
                wilcoxon_p_val = np.nan

            rows.append({
                "comparison": label,
                "baseline_mode": m_base,
                "target_mode": m_target,
                "batch_size": bs,
                "n_paired_sessions": len(paired_arrays),
                "input_hashes_matched": all_hashes_match,
                "pooled_speedup_x": speedup,
                "speedup_ci95_low_x": sp_ci_low,
                "speedup_ci95_high_x": sp_ci_high,
                "session_speedup_mean_x": float(np.mean(sess_speedups)),
                "session_speedup_std_x": float(np.std(sess_speedups, ddof=1)) if len(sess_speedups) > 1 else 0.0,
                "session_speedup_min_x": float(np.min(sess_speedups)),
                "session_speedup_max_x": float(np.max(sess_speedups)),
                "session_paired_wilcoxon_p": wilcoxon_p_val,
            })
    return pd.DataFrame(rows)


def render_markdown_report(
    suite_label: str,
    metas: Sequence[dict[str, Any]],
    per_session_df: pd.DataFrame,
    pooled_df: pd.DataFrame,
    paired_df: pd.DataFrame,
    n_bootstrap: int,
    bootstrap_seed: int,
) -> str:
    n_sessions = len(metas)
    min_wilcoxon_p = 2.0 / (2 ** n_sessions) if n_sessions >= 1 else np.nan
    lines = [
        f"# Independent Multi-Session Statistical Analysis ({suite_label})",
        "",
        f"- **Independent Sessions:** {n_sessions}",
        f"- **Session-Cluster Bootstrap:** {n_bootstrap} replicates (95% percentile CI, `seed={bootstrap_seed}`)",
        "",
        "## 1. Session Inventory",
        "",
        "| Session ID | Run ID | Data Seed | Order Seed | Warmup | Repeats |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for m in metas:
        cfg = m.get("config", {})
        lines.append(
            f"| `{m.get('session_id')}` | `{m.get('run_id')}` | {cfg.get('seed')} | "
            f"{cfg.get('order_seed')} | {cfg.get('warmup')} | {cfg.get('repeats')} |"
        )

    lines.extend([
        "",
        "## 2. Pooled Estimates & 95% Session-Cluster Bootstrap CIs",
        "",
        "| Mode | Batch Size | Sessions | Total Iters | Pooled Median (ms) | 95% CI (ms) | Pooled P95 (ms) | Pooled Std (ms) |",
        "|---|---:|---:|---:|---:|---|---:|---:|",
    ])
    for _, r in pooled_df.iterrows():
        lines.append(
            f"| `{r['mode']}` | {int(r['batch_size'])} | {int(r['n_sessions'])} | {int(r['total_iterations'])} | "
            f"{r['pooled_median_ms']:.4f} | [{r['median_ci95_low_ms']:.4f}, {r['median_ci95_high_ms']:.4f}] | "
            f"{r['pooled_p95_ms']:.4f} | {r['pooled_std_ms']:.4f} |"
        )

    lines.extend([
        "",
        "## 3. Session-Paired Speedup Comparisons (Identical `input_hash` per Session)",
        "",
        "| Comparison | Batch Size | Paired Sessions | Speedup (x) | 95% CI (x) | Session Min–Max (x) | Paired Wilcoxon $p$ |",
        "|---|---:|---:|---:|---|---|---:|",
    ])
    for _, r in paired_df.iterrows():
        p_str = f"{r['session_paired_wilcoxon_p']:.4f}" if pd.notna(r["session_paired_wilcoxon_p"]) else "—"
        lines.append(
            f"| {r['comparison']} | {int(r['batch_size'])} | {int(r['n_paired_sessions'])} | "
            f"{r['pooled_speedup_x']:.2f}x | [{r['speedup_ci95_low_x']:.2f}x, {r['speedup_ci95_high_x']:.2f}x] | "
            f"{r['session_speedup_min_x']:.2f}x–{r['session_speedup_max_x']:.2f}x | {p_str} |"
        )

    lines.extend([
        "",
        "## 4. Assumptions and Limitations",
        "",
        "1. **Session-Cluster Resampling:** Bootstrap 95% CIs resample whole independent sessions with replacement, preserving within-session serial correlation and per-session `input_hash` pairing across modes. Correlated within-session iterations are never treated as independent sessions.",
        f"2. **Small Session Count ($S={n_sessions}$):** With $S={n_sessions}$ independent sessions, a two-sided Wilcoxon signed-rank test on paired session medians has a theoretical minimum achievable $p$-value of $2 / 2^{{{n_sessions}}} = {min_wilcoxon_p:.4f}$. Non-significance at $\\alpha=0.05$ under $S=5$ reflects sample-size resolution rather than absence of effect; always inspect the 95% bootstrap CIs and per-session consistency.",
        "3. **Per-Session vs. Pooled Spread:** `per_session_summary.csv` reports within-session medians, P95, and standard deviations alongside `pooled_summary.csv` (`session_median_mean_ms` and `session_median_std_ms`) to separate within-session noise from between-session variance.",
        "",
    ])
    return "\n".join(lines)


def run_analysis(
    session_dirs: Sequence[Path],
    out_dir: Path,
    suite_label: str,
    n_bootstrap: int = 2000,
    bootstrap_seed: int = 42,
) -> dict[str, Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    raw, metas = load_sessions(session_dirs)
    per_session_df = compute_per_session_summary(raw)
    pooled_df = compute_pooled_summary(raw, per_session_df, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed)
    paired_df = compute_paired_comparisons(raw, n_bootstrap=n_bootstrap, bootstrap_seed=bootstrap_seed)

    per_sess_csv = out_dir / "per_session_summary.csv"
    pooled_csv = out_dir / "pooled_summary.csv"
    paired_csv = out_dir / "paired_comparisons.csv"
    md_path = out_dir / "session_statistical_report.md"
    json_path = out_dir / "session_analysis_summary.json"

    per_session_df.to_csv(per_sess_csv, index=False)
    pooled_df.to_csv(pooled_csv, index=False)
    paired_df.to_csv(paired_csv, index=False)
    md_path.write_text(
        render_markdown_report(suite_label, metas, per_session_df, pooled_df, paired_df, n_bootstrap, bootstrap_seed),
        encoding="utf-8",
    )
    json_path.write_text(
        json.dumps({
            "suite_label": suite_label,
            "n_sessions": len(metas),
            "session_ids": [m.get("session_id") for m in metas],
            "run_ids": [m.get("run_id") for m in metas],
            "n_bootstrap": n_bootstrap,
            "bootstrap_seed": bootstrap_seed,
        }, indent=2),
        encoding="utf-8",
    )
    return {
        "per_session_summary": per_sess_csv,
        "pooled_summary": pooled_csv,
        "paired_comparisons": paired_csv,
        "markdown_report": md_path,
        "summary_json": json_path,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Statistical analysis across independent DeliverIQ benchmark sessions.")
    parser.add_argument("--suite-id", type=str, default=None, help="Suite prefix matching session directories in results/.")
    parser.add_argument("--run-dirs", nargs="+", type=str, default=None, help="Explicit list of session result directories.")
    parser.add_argument("--results-root", type=str, default=str(DEFAULT_RESULTS_ROOT))
    parser.add_argument("--output-root", type=str, default=str(DEFAULT_OUTPUT_ROOT))
    parser.add_argument("--n-bootstrap", type=int, default=2000)
    parser.add_argument("--bootstrap-seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    session_dirs = discover_session_dirs(
        run_dirs=[Path(d) for d in args.run_dirs] if args.run_dirs else None,
        suite_id=args.suite_id,
        results_root=Path(args.results_root),
    )
    suite_label = args.suite_id or "custom_sessions"
    out_dir = Path(args.output_root).resolve() / suite_label
    outputs = run_analysis(
        session_dirs=session_dirs,
        out_dir=out_dir,
        suite_label=suite_label,
        n_bootstrap=args.n_bootstrap,
        bootstrap_seed=args.bootstrap_seed,
    )
    print("SESSION_ANALYSIS_COMPLETE")
    for k, p in outputs.items():
        print(f"  - {k}: {p}")


if __name__ == "__main__":
    main()
