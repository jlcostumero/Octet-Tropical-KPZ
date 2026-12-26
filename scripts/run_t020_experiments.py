#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
run_t020_experiments.py — Production Compute, Bootstrap Inference, SSOT Metrics,
and Publication Figure Generator for OP-2026-09 (T-020).

Supports `--plot-only` to regenerate all 4 PDF/PNG figures directly from
`salidas/t020_production_data.json` in ~2 seconds.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.tri as mtri
import numpy as np
import scipy.special as sp_special

STUDY_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY_DIR / "scripts"))

from tropical_engine import (
    TAIL_FAMILIES,
    exact_fundamental_kernel,
    maslov_free_energy_logsumexp,
    run_fpp_ensemble,
    sample_eta,
    sample_x,
)

SALIDAS_DIR = STUDY_DIR / "data"
FIG_DIR = SALIDAS_DIR / "figures"


def _interp_m_star(cps: List[int], curve: np.ndarray) -> float | None:
    """Log-linear interpolation of m_* where P_spine(m_*) = 0.5."""
    for i in range(len(cps) - 1):
        p0, p1 = float(curve[i]), float(curve[i + 1])
        if p0 >= 0.5 >= p1 and p0 > p1:
            t = (p0 - 0.5) / (p0 - p1)
            return math.exp(math.log(cps[i]) + t * (math.log(cps[i + 1]) - math.log(cps[i])))
    return None


def _bootstrap_theta(
    c_vals: List[float],
    cps: List[int],
    spine_mats: List[np.ndarray],
    n_boot: int = 2000,
    seed: int = 20260999,
) -> Tuple[float, float, float, List[dict]]:
    """Non-parametric bootstrap over realizations for m_*(c) and slope theta_emp."""
    rng = np.random.default_rng(seed)
    point_m = []
    point_stats = []
    for c_val, mat in zip(c_vals, spine_mats):
        mean_curve = mat.mean(axis=0)
        m_est = _interp_m_star(cps, mean_curve)
        R = mat.shape[0]
        boot_ms = []
        for _ in range(n_boot):
            idx = rng.integers(0, R, size=R)
            bm = _interp_m_star(cps, mat[idx].mean(axis=0))
            if bm is not None:
                boot_ms.append(bm)
        ci_lo = float(np.percentile(boot_ms, 2.5)) if boot_ms else None
        ci_hi = float(np.percentile(boot_ms, 97.5)) if boot_ms else None
        point_stats.append({
            "c": c_val,
            "m_star": round(m_est, 4) if m_est is not None else None,
            "m_star_ci95_lo": round(ci_lo, 4) if ci_lo is not None else None,
            "m_star_ci95_hi": round(ci_hi, 4) if ci_hi is not None else None,
            "p_spine_curve": [round(float(v), 5) for v in mean_curve],
        })
        if m_est is not None:
            point_m.append((c_val, m_est, mat))

    # Point estimate of theta
    log_c = np.log([p[0] for p in point_m])
    log_m = np.log([p[1] for p in point_m])
    theta_est = float(-np.polyfit(log_c, log_m, 1)[0])

    # Bootstrap distribution of theta
    boot_thetas = []
    for _ in range(n_boot):
        b_lc = []
        b_lm = []
        for c_val, _, mat in point_m:
            R = mat.shape[0]
            idx = rng.integers(0, R, size=R)
            bm = _interp_m_star(cps, mat[idx].mean(axis=0))
            if bm is not None:
                b_lc.append(math.log(c_val))
                b_lm.append(math.log(bm))
        if len(b_lc) >= 2:
            boot_thetas.append(float(-np.polyfit(b_lc, b_lm, 1)[0]))
    th_lo = float(np.percentile(boot_thetas, 2.5))
    th_hi = float(np.percentile(boot_thetas, 97.5))
    return theta_est, th_lo, th_hi, point_stats


def _run_job(task: Tuple) -> Tuple[str, dict]:
    kind = task[0]
    if kind == "collapse":
        _, eta_fam, x_fam, m, c_val, R, seed = task
        res = run_fpp_ensemble(
            M=m, R=R, c=c_val, eta_family=eta_fam, x_family=x_fam,
            checkpoints=[m], backtrack="spine_only", seed=seed, chunk_size=16,
        )
        assert res.is_spine is not None
        p = float(np.mean(res.is_spine[:, 0]))
        se = math.sqrt(max(p * (1.0 - p), 0.0) / R)
        return kind, {"eta_fam": eta_fam, "m": m, "p_spine": round(p, 5), "se": round(se, 5)}

    if kind == "sweep":
        _, eta_fam, x_fam, M_max, c_val, cps, R, seed = task
        res = run_fpp_ensemble(
            M=M_max, R=R, c=c_val, eta_family=eta_fam, x_family=x_fam,
            checkpoints=cps, backtrack="spine_only", seed=seed, chunk_size=16,
        )
        assert res.is_spine is not None
        return kind, {
            "eta_fam": eta_fam,
            "c": c_val,
            "is_spine_mat": res.is_spine.astype(np.uint8).tolist(),
        }

    if kind == "transition":
        _, eta_fam, x_fam, M_tr, c_val, cps, R, seed = task
        res = run_fpp_ensemble(
            M=M_tr, R=R, c=c_val, eta_family=eta_fam, x_family=x_fam,
            checkpoints=cps, backtrack=True, seed=seed, chunk_size=16,
        )
        assert res.is_spine is not None and res.phi_oct is not None and res.delta_perp is not None
        T_end = res.T_diag[:, -1]
        mu_est = float(np.mean(T_end) / M_tr)
        mu_se = float(np.std(T_end, ddof=1) / (M_tr * math.sqrt(R)))
        p_sp = float(np.mean(res.is_spine[:, -1]))
        phi_est = float(np.mean(res.phi_oct[:, -1]))
        dp_means = np.mean(res.delta_perp, axis=0)
        stds = np.std(res.T_diag, axis=0, ddof=1)

        # Bootstrap CI for chi_eff and xi_eff on [16..M_tr]
        rng_b = np.random.default_rng(seed + 777)
        log_cps = np.log(cps)
        chi_est = float(np.polyfit(log_cps, np.log(stds + 1e-15), 1)[0])
        xi_est = float(np.polyfit(log_cps, np.log(dp_means + 1e-12), 1)[0]) if np.all(dp_means > 1e-3) else 0.0
        b_chis, b_xis = [], []
        for _ in range(1000):
            idx = rng_b.integers(0, R, size=R)
            bs = np.std(res.T_diag[idx], axis=0, ddof=1)
            b_chis.append(float(np.polyfit(log_cps, np.log(bs + 1e-15), 1)[0]))
            bd = np.mean(res.delta_perp[idx], axis=0)
            b_xis.append(float(np.polyfit(log_cps, np.log(bd + 1e-12), 1)[0]) if np.all(bd > 1e-3) else 0.0)

        return kind, {
            "eta_fam": eta_fam,
            "c_sort": c_val,
            "c": "inf" if not math.isfinite(c_val) else c_val,
            "mu": round(mu_est, 6),
            "mu_se": round(mu_se, 6),
            "p_spine": round(p_sp, 5),
            "phi_oct": round(phi_est, 5),
            "delta_perp": round(float(dp_means[-1]), 5),
            "chi_eff": round(chi_est, 4),
            "chi_ci95_lo": round(float(np.percentile(b_chis, 2.5)), 4),
            "chi_ci95_hi": round(float(np.percentile(b_chis, 97.5)), 4),
            "xi_eff": round(xi_est, 4),
            "xi_ci95_lo": round(float(np.percentile(b_xis, 2.5)), 4),
            "xi_ci95_hi": round(float(np.percentile(b_xis, 97.5)), 4),
        }
    raise ValueError(f"Unknown task {kind}")


def compute_layer_limit_shape(n_layer: int, R: int, c: float, eta_family: str, seed: int) -> np.ndarray:
    """
    Compute ensemble-averaged E[T(i, j, n-i-j)] / n on the full triangular layer
    i + j + k = n_layer using sliding-window vectorized NumPy (shape (R, n+1, n+1)).
    """
    rng = np.random.default_rng(seed)
    use_oct = math.isfinite(c)
    chunk = 30
    sum_layer = np.zeros((n_layer + 1, n_layer + 1), dtype=np.float64)

    for start in range(0, R, chunk):
        B = min(chunk, R - start)
        win = np.full((4, B, n_layer + 1, n_layer + 1), np.inf, dtype=np.float64)
        win[0, :, 0, 0] = 0.0
        for n in range(1, n_layer + 1):
            cur = win[n % 4]
            cur.fill(np.inf)
            prev1 = win[(n - 1) % 4]
            w = n + 1
            best = np.full((B, w, w), np.inf, dtype=np.float64)
            # dir 0: i >= 1
            best[:, 1:, :] = prev1[:, :n, :w] + sample_eta(rng, eta_family, (B, n, w))
            # dir 1: j >= 1
            np.minimum(best[:, :, 1:], prev1[:, :w, :n] + sample_eta(rng, eta_family, (B, w, n)), out=best[:, :, 1:])
            # dir 2: k >= 1
            np.minimum(best, prev1[:, :w, :w] + sample_eta(rng, eta_family, (B, w, w)), out=best)
            # dir 3: octahedral
            if use_oct and n >= 3:
                prev3 = win[(n - 3) % 4]
                np.minimum(best[:, 1:, 1:], prev3[:, :n, :n] + c * sample_x(rng, "exponential", (B, n, n)), out=best[:, 1:, 1:])
            # Mask i + j <= n
            ii, jj = np.meshgrid(np.arange(w), np.arange(w), indexing="ij")
            mask = (ii + jj) <= n
            cur[:, :w, :w][:, mask] = best[:, mask]
        sum_layer += np.sum(win[n_layer % 4], axis=0)

    return (sum_layer / float(R)) / float(n_layer)


def run_production() -> dict:
    t0 = time.perf_counter()
    R_collapse = 600
    R_sweep = 600
    R_trans = 400
    M_max = 128
    M_tr = 96
    m_list = [16, 32, 64, 128]
    dense_cps = [6, 8, 10, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 112, 128]
    tr_cps = [16, 24, 32, 48, 64, 80, 96]

    collapse_cfg = [
        ("weibull_half", "exponential", 3.0),
        ("exponential", "exponential", 6.0),
        ("rayleigh", "exponential", 3.0),
        ("uniform_gapped", "uniform_gapped", 3.0),
    ]
    sweep_cfg = [
        ("weibull_half", "exponential", [0.00008, 0.0002, 0.0005, 0.0012, 0.003]),
        ("exponential", "exponential", [0.004, 0.010, 0.025, 0.060, 0.140]),
        ("rayleigh", "exponential", [0.03, 0.06, 0.12, 0.24, 0.45]),
        ("uniform_gapped", "uniform_gapped", [0.22, 0.30, 0.42, 0.58, 0.80]),
    ]
    exp_tr_cs = [0.002, 0.006, 0.015, 0.04, 0.10, 0.25, 0.50, 1.0, 2.0, 3.0, 5.0, math.inf]
    unif_tr_cs = [0.25, 0.45, 0.70, 1.0, 1.5, 2.5, 3.0, 5.0, 7.0, 9.5, math.inf]

    tasks = []
    for idx, (eta_fam, x_fam, u_fixed) in enumerate(collapse_cfg):
        u_exp = TAIL_FAMILIES[eta_fam]["u_exp"]
        for m in m_list:
            tasks.append(("collapse", eta_fam, x_fam, m, u_fixed / (m ** u_exp), R_collapse, 20260902 + 100 * idx + m))
    for idx, (eta_fam, x_fam, c_vals) in enumerate(sweep_cfg):
        for ci, c_val in enumerate(c_vals):
            tasks.append(("sweep", eta_fam, x_fam, M_max, c_val, dense_cps, R_sweep, 20261902 + 100 * idx + ci))
    for ci, c_val in enumerate(exp_tr_cs):
        tasks.append(("transition", "exponential", "exponential", M_tr, c_val, tr_cps, R_trans, 20262902 + ci))
    for ci, c_val in enumerate(unif_tr_cs):
        tasks.append(("transition", "uniform_gapped", "uniform_gapped", M_tr, c_val, tr_cps, R_trans, 20263902 + ci))

    n_workers = min(14, os.cpu_count() or 4)
    print(f"[T-020] Dispatching {len(tasks)} production jobs across {n_workers} CPU workers...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_job, tasks))

    collapse_raw: Dict[str, Dict[str, dict]] = {fam: {} for fam, _, _ in collapse_cfg}
    sweep_raw: Dict[str, Dict[float, np.ndarray]] = {fam: {} for fam, _, _ in sweep_cfg}
    trans_raw: Dict[str, List[dict]] = {"exponential": [], "uniform_gapped": []}

    for kind, payload in results:
        if kind == "collapse":
            collapse_raw[payload["eta_fam"]][str(payload["m"])] = {"p_spine": payload["p_spine"], "se": payload["se"]}
        elif kind == "sweep":
            sweep_raw[payload["eta_fam"]][payload["c"]] = np.array(payload["is_spine_mat"], dtype=np.float64)
        elif kind == "transition":
            trans_raw[payload["eta_fam"]].append(payload)

    # Assemble fixed-u collapse & bootstrap theta hierarchy
    collapse_out = {}
    for eta_fam, _, u_fixed in collapse_cfg:
        collapse_out[eta_fam] = {
            "gamma": TAIL_FAMILIES[eta_fam]["gamma"],
            "theta_theory": TAIL_FAMILIES[eta_fam]["theta"],
            "u_fixed": u_fixed,
            "by_m": {str(m): collapse_raw[eta_fam][str(m)] for m in m_list},
        }

    theta_out = {}
    print("\n=== T-020 Production Theta Hierarchy (R=600, Bootstrap B=2000) ===", flush=True)
    for idx, (eta_fam, _, c_vals) in enumerate(sweep_cfg):
        mats = [sweep_raw[eta_fam][c] for c in c_vals]
        th_est, th_lo, th_hi, pt_stats = _bootstrap_theta(c_vals, dense_cps, mats, n_boot=2000, seed=20269000 + idx)
        theta_out[eta_fam] = {
            "gamma": TAIL_FAMILIES[eta_fam]["gamma"],
            "theta_theory": TAIL_FAMILIES[eta_fam]["theta"],
            "u_exp": TAIL_FAMILIES[eta_fam]["u_exp"],
            "theta_emp": round(th_est, 4),
            "theta_ci95_lo": round(th_lo, 4),
            "theta_ci95_hi": round(th_hi, 4),
            "checkpoints": dense_cps,
            "points": pt_stats,
        }
        print(f"  {eta_fam:15s}: theory={TAIL_FAMILIES[eta_fam]['theta']:.4f} | emp={th_est:.4f} [{th_lo:.4f}, {th_hi:.4f}]", flush=True)

    for fam in ("exponential", "uniform_gapped"):
        trans_raw[fam].sort(key=lambda d: d["c_sort"])
        for d in trans_raw[fam]:
            del d["c_sort"]

    # Fit small-c speed reduction c - mu(c) ~ A * c^beta (Corollary 3.3)
    exp_small = [d for d in trans_raw["exponential"] if d["c"] != "inf" and d["c"] <= 0.10]
    exp_speed_slope = float(np.polyfit(
        np.log([d["c"] for d in exp_small]),
        np.log([d["c"] - d["mu"] for d in exp_small]),
        1,
    )[0])
    unif_small = [d for d in trans_raw["uniform_gapped"] if d["c"] != "inf" and d["c"] <= 1.0 and (d["c"] - d["mu"]) > 1e-4]
    unif_speed_slope = float(np.polyfit(
        np.log([d["c"] for d in unif_small]),
        np.log([d["c"] - d["mu"] for d in unif_small]),
        1,
    )[0]) if len(unif_small) >= 2 else None

    # Renlund (2011) Bessel-Airy benchmark curve
    airy_pref = (3.0 ** (1.0 / 3.0)) * math.gamma(2.0 / 3.0) / (2.0 * math.gamma(1.0 / 3.0))
    renlund_lams = [1e-1, 3e-2, 1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5]
    renlund_curve = []
    for lam in renlund_lams:
        mu_b = 2.0 / lam
        r = float(sp_special.jve(3.0 + mu_b, mu_b) / sp_special.jve(2.0 + mu_b, mu_b))
        pi0 = ((2 * lam**2 + 4 * lam + 1) - (lam + 1) * r) / ((2 * lam**2 + 8 * lam + 5) - (lam + 3) * r)
        renlund_curve.append({
            "lambda": lam,
            "pi0": round(pi0, 8),
            "scaled_pi0": round(pi0 / (lam ** (1.0 / 3.0)), 6),
        })

    # 2D triangular layer n = 90 limit shape (R = 120)
    print("\n[T-020] Computing 2D triangular limit shape on layer n=90 (R=120)...", flush=True)
    n_ls = 90
    ls_c025 = compute_layer_limit_shape(n_ls, 120, 0.25, "exponential", seed=20264901)
    ls_cinf = compute_layer_limit_shape(n_ls, 120, math.inf, "exponential", seed=20264902)

    # Save raw arrays for limit shape cleanly in NPZ
    SALIDAS_DIR.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(SALIDAS_DIR / "limit_shape_n90.npz", ls_c025=ls_c025, ls_cinf=ls_cinf, n_layer=n_ls)

    elapsed = round(time.perf_counter() - t0, 2)
    prod_data = {
        "study_id": "OP-2026-09",
        "elapsed_seconds": elapsed,
        "R_collapse": R_collapse,
        "R_sweep": R_sweep,
        "R_transition": R_trans,
        "M_max": M_max,
        "M_transition": M_tr,
        "n_limit_shape": n_ls,
        "collapse_fixed_u": collapse_out,
        "theta_hierarchy": theta_out,
        "transitions": trans_raw,
        "speed_reduction_fits": {
            "exp_gamma1_theory": round(4.0 / 3.0, 4),
            "exp_gamma1_emp_slope": round(exp_speed_slope, 4),
            "unif_gammainf_theory": 2.0,
            "unif_gammainf_emp_slope": round(unif_speed_slope, 4) if unif_speed_slope is not None else None,
        },
        "renlund_airy": {
            "exact_prefactor": round(airy_pref, 6),
            "curve": renlund_curve,
        },
    }
    with open(SALIDAS_DIR / "t020_production_data.json", "w", encoding="utf-8") as f:
        json.dump(prod_data, f, indent=2)

    # Build flat SSOT summary_metrics.json for engine/build_math_macros.py
    exp_inf = [d for d in trans_raw["exponential"] if d["c"] == "inf"][0]
    exp_c3 = [d for d in trans_raw["exponential"] if d["c"] == 3.0][0]
    exp_c002 = [d for d in trans_raw["exponential"] if d["c"] == 0.002][0]
    exp_c015 = [d for d in trans_raw["exponential"] if d["c"] == 0.015][0]
    unif_inf = [d for d in trans_raw["uniform_gapped"] if d["c"] == "inf"][0]
    unif_c95 = [d for d in trans_raw["uniform_gapped"] if d["c"] == 9.5][0]

    summary = {
        "study_id": "OP-2026-09",
        "r_collapse": R_collapse,
        "r_transition": R_trans,
        "m_max": M_max,
        "m_transition": M_tr,
        "n_limit_shape": n_ls,
        "theta_half_emp": theta_out["weibull_half"]["theta_emp"],
        "theta_half_lo": theta_out["weibull_half"]["theta_ci95_lo"],
        "theta_half_hi": theta_out["weibull_half"]["theta_ci95_hi"],
        "theta_one_emp": theta_out["exponential"]["theta_emp"],
        "theta_one_lo": theta_out["exponential"]["theta_ci95_lo"],
        "theta_one_hi": theta_out["exponential"]["theta_ci95_hi"],
        "theta_two_emp": theta_out["rayleigh"]["theta_emp"],
        "theta_two_lo": theta_out["rayleigh"]["theta_ci95_lo"],
        "theta_two_hi": theta_out["rayleigh"]["theta_ci95_hi"],
        "theta_inf_emp": theta_out["uniform_gapped"]["theta_emp"],
        "theta_inf_lo": theta_out["uniform_gapped"]["theta_ci95_lo"],
        "theta_inf_hi": theta_out["uniform_gapped"]["theta_ci95_hi"],
        "mu_inf_exp": round(exp_inf["mu"], 4),
        "mu_inf_unif": round(unif_inf["mu"], 4),
        "phi_oct_exp_c_three": round(exp_c3["phi_oct"], 4),
        "phi_oct_unif_c_ninefive": round(unif_c95["phi_oct"], 4),
        "chi_eff_exp_inf": exp_inf["chi_eff"],
        "xi_eff_exp_inf": exp_inf["xi_eff"],
        "chi_eff_exp_pinned": exp_c002["chi_eff"],
        "chi_eff_exp_depin": exp_c015["chi_eff"],
        "exp_speed_slope": round(exp_speed_slope, 4),
        "unif_speed_slope": round(unif_speed_slope, 4) if unif_speed_slope is not None else 0.0,
        "renlund_airy_prefactor": round(airy_pref, 6),
        "renlund_scaled_tenmfive": renlund_curve[-1]["scaled_pi0"],
        "elapsed_seconds": elapsed,
    }
    with open(SALIDAS_DIR / "summary_metrics.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(f"\n[T-020] Production completed in {elapsed}s -> salidas/t020_production_data.json & summary_metrics.json", flush=True)
    return prod_data


def _simplex_xy(i: np.ndarray, j: np.ndarray, n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Map barycentric (i, j, n-i-j)/n to equilateral triangle coordinates."""
    x = (i + 0.5 * j) / float(n)
    y = (math.sqrt(3.0) / 2.0) * (j / float(n))
    return x, y


def generate_figures(data: dict) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.size": 10,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11,
        "legend.fontsize": 8.5,
        "figure.dpi": 300,
    })

    # -------------------------------------------------------------------------
    # Figure 1: Deterministic Tropical Shockwaves + Maslov Viscous Rounding
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.0))
    n_det = 60
    pts_i, pts_j = [], []
    for i in range(n_det + 1):
        for j in range(n_det - i + 1):
            pts_i.append(i)
            pts_j.append(j)
    pts_i = np.array(pts_i)
    pts_j = np.array(pts_j)
    pts_k = n_det - pts_i - pts_j
    tx, ty = _simplex_xy(pts_i, pts_j, n_det)
    triang = mtri.Triangulation(tx, ty)

    # Panel 1 & 2: shared levels [0.5, 1.0] with extend="both" so c=3.0 fills cleanly at 1.00
    shared_levels = np.linspace(0.50, 1.00, 21)
    for ax, c_val, title in [
        (axes[0], 1.5, r"Tropical shockwaves ($c = 1.5 < c_c = 3$)"),
        (axes[1], 3.0, r"Critical flat simplex ($c = c_c = 3$)"),
    ]:
        vals = np.array([float(exact_fundamental_kernel(int(i), int(j), int(k), c_val)) / n_det
                         for i, j, k in zip(pts_i, pts_j, pts_k)])
        cf = ax.tricontourf(triang, vals, levels=shared_levels, cmap="viridis", extend="max")
        if c_val < 3.0:
            ax.tricontour(triang, vals, levels=12, colors="white", linewidths=0.45, alpha=0.7)
            cx, cy = _simplex_xy(np.array([20]), np.array([20]), 60)
            for (ei, ej) in [(0, 30), (30, 0), (30, 30)]:
                ex, ey = _simplex_xy(np.array([ei]), np.array([ej]), 60)
                ax.plot([cx[0], ex[0]], [cy[0], ey[0]], "r--", lw=1.2)
        else:
            ax.text(0.5, 0.30, r"$T_3(i,j,k)/n \equiv 1$", ha="center", va="center",
                    fontsize=11, fontweight="bold", color="#1b1b1b",
                    bbox=dict(boxstyle="round,pad=0.3", facecolor="white", alpha=0.85, edgecolor="none"))
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title)
        cb = fig.colorbar(cf, ax=ax, fraction=0.042, pad=0.02, ticks=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
        cb.set_label(r"$T_c(i,j,k)/n$")

    # Panel 3: Maslov viscous rounding across the shock plane i = j at k = 20 (n = 60)
    i_prof = np.arange(0, 41)
    j_prof = 40 - i_prof
    k_prof = np.full_like(i_prof, 20)
    x_coord = (i_prof - j_prof) / 60.0
    t_exact = np.array([float(exact_fundamental_kernel(int(i), int(j), int(k), 1.5)) / 60.0
                        for i, j, k in zip(i_prof, j_prof, k_prof)])
    axes[2].plot(x_coord, t_exact, "k-", lw=2.0, label=r"Tropical ($\varepsilon \to 0^+$)")
    for eps, col in [(0.05, "#d62728"), (0.15, "#1f77b4"), (0.35, "#2ca02c")]:
        f_prof = [maslov_free_energy_logsumexp(int(i), int(j), int(k), 1.5, eps)
                  for i, j, k in zip(i_prof, j_prof, k_prof)]
        axes[2].plot(x_coord, f_prof, color=col, lw=1.4, label=rf"Maslov $\varepsilon = {eps}$")
    axes[2].axvline(0.0, color="gray", ls=":", lw=1.0)
    axes[2].set_xlabel(r"Transverse coordinate $(i - j)/n$ at $k = n/3$")
    axes[2].set_ylabel(r"Free energy $f_\varepsilon(x,y,z)$")
    axes[2].set_title(r"Maslov viscous rounding ($c=1.5, n=60$)")
    axes[2].legend(frameon=False, loc="upper center")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig1_tropical_maslov_shockwaves.{ext}", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 2: HERO — 4-Tail Master Collapse in u_gamma + Theta Hierarchy
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(11.2, 8.2))
    fam_meta = [
        ("weibull_half", r"Weibull $\gamma = 1/2$ ($\theta = 2/5$, $u = c\,m^{5/2}$)", "#1f77b4"),
        ("exponential", r"Exponential $\gamma = 1$ ($\theta = 2/3$, $u = c\,m^{3/2}$)", "#d62728"),
        ("rayleigh", r"Rayleigh $\gamma = 2$ ($\theta = 1$, $u = c\,m^{1}$)", "#2ca02c"),
        ("uniform_gapped", r"Uniform$[0.5,1.5]$ $\gamma = \infty$ ($\theta = 2$, $u = c\,m^{1/2}$)", "#9467bd"),
    ]
    markers = ["o", "s", "^", "D", "v"]
    for ax, (fam, label, base_col) in zip(axes.flat, fam_meta):
        info = data["theta_hierarchy"][fam]
        cps = info["checkpoints"]
        u_exp = info["u_exp"]
        cmap = plt.cm.viridis(np.linspace(0.12, 0.88, len(info["points"])))
        for idx, pt in enumerate(info["points"]):
            c_val = pt["c"]
            u_vals = [c_val * (m ** u_exp) for m in cps]
            ax.plot(u_vals, pt["p_spine_curve"], marker=markers[idx % len(markers)],
                    ms=4.2, lw=1.2, color=cmap[idx], label=rf"$c={c_val:g}$")
        ax.set_xscale("log")
        ax.set_ylim(-0.04, 1.04)
        ax.axhline(0.5, color="gray", ls="--", lw=0.8)
        ax.set_xlabel(r"Scaling variable $u_\gamma = c \, m^{1/2 + 1/\gamma}$")
        ax.set_ylabel(r"Exact spine survival $P_{\mathrm{spine}}(m, c)$")
        ax.set_title(
            f"{label}\n"
            rf"$\hat{{\theta}}_{{\mathrm{{emp}}}} = {info['theta_emp']:.3f}$ "
            rf"[{info['theta_ci95_lo']:.3f}, {info['theta_ci95_hi']:.3f}]"
        )
        ax.legend(frameon=False, ncol=2, loc="lower left")
        ax.grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig2_lower_tail_depinning_collapse.{ext}", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 3: Shortcut Transition, Corollary 3.3 Speed Reduction & Renlund Airy
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    exp_tr = [d for d in data["transitions"]["exponential"] if d["c"] != "inf"]
    unif_tr = [d for d in data["transitions"]["uniform_gapped"] if d["c"] != "inf"]

    # Panel A: phi_oct(c)
    axes[0].plot([d["c"] for d in exp_tr], [d["phi_oct"] for d in exp_tr], "o-", color="#d62728", lw=1.6, label=r"Exp(1) ($\gamma=1$)")
    axes[0].plot([d["c"] for d in unif_tr], [d["phi_oct"] for d in unif_tr], "s-", color="#9467bd", lw=1.6, label=r"Uniform$[0.5,1.5]$ ($\gamma=\infty$)")
    axes[0].step([1e-3, 3.0, 3.0, 10.0], [1.0, 1.0, 0.0, 0.0], where="post", color="black", ls="--", lw=1.2, label=r"Deterministic ($c_c = 3$)")
    axes[0].axvline(3.0, color="gray", ls=":", lw=0.9)
    axes[0].axvline(9.0, color="#9467bd", ls=":", lw=0.9)
    axes[0].set_xscale("log")
    axes[0].set_xlabel(r"Octahedral shortcut mean scale $c$")
    axes[0].set_ylabel(r"Shortcut fraction $\phi_{\mathrm{oct}}(c)$")
    axes[0].set_title(r"Disorder smearing vs. hard-core cutoff ($c=9$)")
    axes[0].legend(frameon=False, loc="lower left")
    axes[0].grid(alpha=0.25)

    # Panel B: c - mu(c) power law (Corollary 3.3) in the depinned window (P_spine < 0.05)
    exp_s = [d for d in exp_tr if d["c"] <= 0.25]
    exp_fit = [d for d in exp_s if d["p_spine"] < 0.05]
    unif_s = [d for d in unif_tr if d["c"] <= 1.5 and (d["c"] - d["mu"]) > 1e-4]
    unif_fit = [d for d in unif_s if d["p_spine"] < 0.05]

    exp_sl = float(np.polyfit(np.log([d["c"] for d in exp_fit]), np.log([d["c"] - d["mu"] for d in exp_fit]), 1)[0])
    unif_sl = float(np.polyfit(np.log([d["c"] for d in unif_fit]), np.log([d["c"] - d["mu"] for d in unif_fit]), 1)[0])

    cx_e = np.array([d["c"] for d in exp_s])
    dy_e = np.array([d["c"] - d["mu"] for d in exp_s])
    axes[1].loglog(cx_e, dy_e, "o-", color="#d62728", lw=1.6,
                   label=rf"Exp(1) depinned: slope ${exp_sl:.2f}$ (th. $4/3$)")
    cx_ef = np.array([d["c"] for d in exp_fit])
    axes[1].loglog(cx_ef, 0.88 * (cx_ef ** (4.0 / 3.0)), "--", color="#d62728", alpha=0.65, lw=1.2)

    cx_u = np.array([d["c"] for d in unif_s])
    dy_u = np.array([d["c"] - d["mu"] for d in unif_s])
    axes[1].loglog(cx_u, dy_u, "s-", color="#9467bd", lw=1.6,
                   label=rf"Uniform$[0.5,1.5]$: slope ${unif_sl:.2f}$ (th. $2$)")
    cx_uf = np.array([d["c"] for d in unif_fit])
    axes[1].loglog(cx_uf, 0.145 * (cx_uf ** 2.0), "--", color="#9467bd", alpha=0.65, lw=1.2)
    axes[1].set_xlabel(r"Octahedral shortcut scale $c$")
    axes[1].set_ylabel(r"Speed reduction $c - \mu(c; 1,1,1)$")
    axes[1].set_title(r"Non-analytic speed gain (Corollary 3.3)")
    axes[1].legend(frameon=False, loc="upper left", fontsize=8)
    axes[1].grid(alpha=0.25)

    # Panel C: Renlund (2011) Bessel-Airy convergence
    rc = data["renlund_airy"]["curve"]
    lams = [p["lambda"] for p in rc]
    sc = [p["scaled_pi0"] for p in rc]
    pref = data["renlund_airy"]["exact_prefactor"]
    axes[2].semilogx(lams, sc, "D-", color="#1f77b4", lw=1.6, label=r"Renlund Eq. (14): $\pi_0(\lambda)/\lambda^{1/3}$")
    axes[2].axhline(pref, color="black", ls="--", lw=1.2,
                    label=rf"Airy-Olver limit ${pref:.4f}$")
    axes[2].invert_xaxis()
    axes[2].set_xlabel(r"Ladder rung rate $\lambda$ (decreasing $\to 0^+$)")
    axes[2].set_ylabel(r"$\pi_0(\lambda) / \lambda^{1/3}$")
    axes[2].set_title(r"Independent Airy-Olver check (Renlund 2011)")
    axes[2].legend(frameon=False, loc="upper right")
    axes[2].grid(alpha=0.25)

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig3_speed_reduction_and_renlund.{ext}", bbox_inches="tight")
    plt.close(fig)

    # -------------------------------------------------------------------------
    # Figure 4: Scale Separation (m_* vs m_KPZ) + 2D Triangular Limit Shape n=90
    # -------------------------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.1))
    exp_inf = [d for d in data["transitions"]["exponential"] if d["c"] == "inf"][0]
    cs_e = [d["c"] for d in exp_tr]

    # Panel A: Scale separation P_spine & chi_eff (left) vs transverse wandering Delta_perp (right)
    ax0 = axes[0]
    l1 = ax0.plot(cs_e, [d["p_spine"] for d in exp_tr], "k^-", lw=1.5, label=r"$P_{\mathrm{spine}}(96)$")
    l2 = ax0.errorbar(
        cs_e,
        [d["chi_eff"] for d in exp_tr],
        yerr=[[d["chi_eff"] - d["chi_ci95_lo"] for d in exp_tr], [d["chi_ci95_hi"] - d["chi_eff"] for d in exp_tr]],
        fmt="o-", color="#d62728", lw=1.5, capsize=2.5, label=r"$\chi_{\mathrm{eff}}(16..96)$",
    )
    ax0.axhline(exp_inf["chi_eff"], color="#d62728", ls=":", lw=1.0)
    ax0.axhline(0.5, color="gray", ls="--", lw=0.9)
    ax0.set_xscale("log")
    ax0.set_ylim(-0.04, 0.85)
    ax0.set_xlabel(r"Octahedral shortcut scale $c$ (Exp(1))")
    ax0.set_ylabel(r"$P_{\mathrm{spine}}$ / Effective exponent $\chi_{\mathrm{eff}}$")
    ax0.set_title(r"Scale separation: $m_*$ vs. wandering ($M=96$)")
    ax0.grid(alpha=0.25)

    ax0r = ax0.twinx()
    l3 = ax0r.plot(cs_e, [d["delta_perp"] for d in exp_tr], "s--", color="#1f77b4", lw=1.5, label=r"$\Delta_\perp(96)$ (right)")
    ax0r.set_ylabel(r"Transverse wandering $\Delta_\perp(96)$", color="#1f77b4")
    ax0r.tick_params(axis="y", labelcolor="#1f77b4")
    ax0r.set_ylim(0.0, 8.5)

    handles = [l1[0], l2, l3[0]]
    labels = [r"$P_{\mathrm{spine}}(96)$", r"$\chi_{\mathrm{eff}}(16..96)$", r"$\Delta_\perp(96)$ (right)"]
    ax0.legend(handles, labels, frameon=False, loc="upper center", fontsize=8)

    # Panels B & C: 2D Triangular Limit Shape on layer n = 90
    npz = np.load(SALIDAS_DIR / "limit_shape_n90.npz")
    n_ls = int(npz["n_layer"])
    ls_c025 = npz["ls_c025"]
    ls_cinf = npz["ls_cinf"]
    li, lj = [], []
    v_025, v_inf = [], []
    for i in range(n_ls + 1):
        for j in range(n_ls - i + 1):
            li.append(i)
            lj.append(j)
            v_025.append(ls_c025[i, j])
            v_inf.append(ls_cinf[i, j])
    lx, ly = _simplex_xy(np.array(li), np.array(lj), n_ls)
    tri_ls = mtri.Triangulation(lx, ly)

    shared_ls_levels = np.linspace(0.05, 1.05, 21)
    for ax, vals, ttl in [
        (axes[1], np.array(v_025), r"Disordered limit shape ($c=0.25, n=90$)"),
        (axes[2], np.array(v_inf), r"Pure tetrahedral baseline ($c=\infty, n=90$)"),
    ]:
        cf = ax.tricontourf(tri_ls, vals, levels=shared_ls_levels, cmap="plasma", extend="both")
        ax.tricontour(tri_ls, vals, levels=shared_ls_levels[::2], colors="white", linewidths=0.5, alpha=0.7)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(ttl)
        cb = fig.colorbar(cf, ax=ax, fraction=0.042, pad=0.02, ticks=[0.1, 0.3, 0.5, 0.7, 0.9, 1.05])
        cb.set_label(r"$\mathbb{E}[T(i,j,k)]/n$")

    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"fig4_scale_separation_and_limit_shape.{ext}", bbox_inches="tight")
    plt.close(fig)
    print(f"[T-020] Saved 4 publication figures (PDF + PNG 300 dpi) to {FIG_DIR}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="OP-2026-09 T-020 production runner & figure generator.")
    parser.add_argument("--plot-only", action="store_true", help="Regenerate figures from saved JSON/NPZ without re-running MC.")
    args = parser.parse_args()

    if args.plot_only:
        with open(SALIDAS_DIR / "t020_production_data.json", encoding="utf-8") as f:
            data = json.load(f)
    else:
        data = run_production()
    generate_figures(data)


if __name__ == "__main__":
    main()
