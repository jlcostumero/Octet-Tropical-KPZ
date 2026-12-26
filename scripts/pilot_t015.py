#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pilot_t015.py — Calibrated 4-Tail Fail-Fast Pilot for OP-2026-09 (T-015).

Uses ProcessPoolExecutor across available CPU cores for fast reproducible Monte Carlo.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, List, Tuple

import numpy as np

STUDY_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(STUDY_DIR / "scripts"))

from tropical_engine import TAIL_FAMILIES, run_fpp_ensemble


def estimate_m_star(checkpoints: List[int], p_spine_curve: List[float]) -> float | None:
    """Log-linear interpolation of m_* where P_spine(m_*) = 0.5."""
    for idx in range(len(checkpoints) - 1):
        p0, p1 = p_spine_curve[idx], p_spine_curve[idx + 1]
        if p0 >= 0.5 >= p1 and p0 > p1:
            t = (p0 - 0.5) / (p0 - p1)
            log_m = math.log(checkpoints[idx]) + t * (math.log(checkpoints[idx + 1]) - math.log(checkpoints[idx]))
            return math.exp(log_m)
    return None


def _run_job(task: Tuple) -> Tuple[str, dict]:
    kind = task[0]
    if kind == "collapse":
        _, eta_fam, x_fam, m, c_val, R, seed = task
        res = run_fpp_ensemble(
            M=m, R=R, c=c_val, eta_family=eta_fam, x_family=x_fam,
            checkpoints=[m], backtrack="spine_only", seed=seed, chunk_size=16,
        )
        assert res.is_spine is not None
        return kind, {"eta_fam": eta_fam, "m": m, "p_spine": round(float(np.mean(res.is_spine[:, 0])), 4)}

    if kind == "sweep":
        _, eta_fam, x_fam, M_max, c_val, cps, R, seed = task
        res = run_fpp_ensemble(
            M=M_max, R=R, c=c_val, eta_family=eta_fam, x_family=x_fam,
            checkpoints=cps, backtrack="spine_only", seed=seed, chunk_size=16,
        )
        assert res.is_spine is not None
        curve = [float(np.mean(res.is_spine[:, j])) for j in range(len(cps))]
        m_star = estimate_m_star(cps, curve)
        return kind, {
            "eta_fam": eta_fam,
            "c": c_val,
            "m_star": round(m_star, 3) if m_star else None,
            "p_spine_m128": round(curve[-1], 4),
        }

    if kind == "diag":
        _, M_max, c_val, cps, R, seed = task
        res = run_fpp_ensemble(
            M=M_max, R=R, c=c_val, eta_family="exponential", x_family="exponential",
            checkpoints=cps, backtrack=True, seed=seed, chunk_size=16,
        )
        assert res.is_spine is not None and res.phi_oct is not None and res.delta_perp is not None
        stds = np.std(res.T_diag, axis=0, ddof=1)
        chi_eff = float(np.polyfit(np.log(cps), np.log(stds), 1)[0])
        dp_means = np.mean(res.delta_perp, axis=0)
        xi_eff = float(np.polyfit(np.log(cps), np.log(dp_means + 1e-12), 1)[0]) if np.all(dp_means > 1e-3) else 0.0
        return kind, {
            "c_sort": c_val,
            "c": "inf" if not math.isfinite(c_val) else c_val,
            "mu_m128": round(float(np.mean(res.T_diag[:, -1]) / M_max), 5),
            "p_spine_m128": round(float(np.mean(res.is_spine[:, -1])), 4),
            "phi_oct_m128": round(float(np.mean(res.phi_oct[:, -1])), 4),
            "delta_perp_m128": round(float(dp_means[-1]), 4),
            "chi_eff_16_128": round(chi_eff, 4),
            "xi_eff_16_128": round(xi_eff, 4),
        }
    raise ValueError(f"Unknown task kind {kind}")


def main() -> None:
    t0 = time.perf_counter()
    R = 200
    M_max = 128
    m_list = [16, 32, 64, 128]
    dense_cps = [8, 12, 16, 24, 32, 48, 64, 96, 128]
    diag_cps = [16, 32, 64, 96, 128]

    collapse_cfg = [
        ("weibull_half", "exponential", 3.0),
        ("exponential", "exponential", 6.0),
        ("rayleigh", "exponential", 3.0),
        ("uniform_gapped", "uniform_gapped", 3.0),
    ]
    sweep_cfg = [
        ("weibull_half", "exponential", [0.00015, 0.0006, 0.0025, 0.01]),
        ("exponential", "exponential", [0.005, 0.015, 0.04, 0.10]),
        ("rayleigh", "exponential", [0.04, 0.08, 0.16, 0.32]),
        ("uniform_gapped", "uniform_gapped", [0.22, 0.32, 0.45, 0.65]),
    ]
    diag_cs = [0.002, 0.015, 0.06, 0.25, 0.50, 1.5, 3.0, math.inf]

    tasks = []
    for idx, (eta_fam, x_fam, u_fixed) in enumerate(collapse_cfg):
        u_exp = TAIL_FAMILIES[eta_fam]["u_exp"]
        for m in m_list:
            tasks.append(("collapse", eta_fam, x_fam, m, u_fixed / (m ** u_exp), R, 20260901 + 100 * idx + m))
    for idx, (eta_fam, x_fam, c_vals) in enumerate(sweep_cfg):
        for ci, c_val in enumerate(c_vals):
            tasks.append(("sweep", eta_fam, x_fam, M_max, c_val, dense_cps, R, 20261901 + 100 * idx + ci))
    for ci, c_val in enumerate(diag_cs):
        tasks.append(("diag", M_max, c_val, diag_cps, R, 20262901 + ci))

    n_workers = min(16, os.cpu_count() or 4)
    print(f"Dispatching {len(tasks)} pilot jobs across {n_workers} CPU workers (R={R}, M_max={M_max})...", flush=True)
    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        results = list(pool.map(_run_job, tasks))

    collapse_map: Dict[str, Dict[str, float]] = {fam: {} for fam, _, _ in collapse_cfg}
    sweep_map: Dict[str, List[dict]] = {fam: [] for fam, _, _ in sweep_cfg}
    diag_results: List[dict] = []

    for kind, payload in results:
        if kind == "collapse":
            collapse_map[payload["eta_fam"]][str(payload["m"])] = payload["p_spine"]
        elif kind == "sweep":
            sweep_map[payload["eta_fam"]].append({
                "c": payload["c"], "m_star": payload["m_star"], "p_spine_m128": payload["p_spine_m128"]
            })
        elif kind == "diag":
            diag_results.append(payload)

    collapse_results: Dict[str, dict] = {}
    print(f"\n=== 1. Fixed-u_gamma Collapse Pilot (R={R}) ===", flush=True)
    for eta_fam, _, u_fixed in collapse_cfg:
        ordered = {str(m): collapse_map[eta_fam][str(m)] for m in m_list}
        collapse_results[eta_fam] = {
            "gamma": TAIL_FAMILIES[eta_fam]["gamma"],
            "theta_theory": TAIL_FAMILIES[eta_fam]["theta"],
            "u_fixed": u_fixed,
            "p_spine_by_m": ordered,
        }
        print(f"  {eta_fam:15s} (u={u_fixed}): {ordered}", flush=True)

    theta_results: Dict[str, dict] = {}
    print(f"\n=== 2. Empirical m_*(c; gamma) & Slope theta_emp (R={R}) ===", flush=True)
    for eta_fam, _, _ in sweep_cfg:
        pts = sorted(sweep_map[eta_fam], key=lambda d: d["c"])
        valid = [(p["c"], p["m_star"]) for p in pts if p["m_star"] is not None]
        theta_emp = float(-np.polyfit(np.log([v[0] for v in valid]), np.log([v[1] for v in valid]), 1)[0]) if len(valid) >= 2 else None
        theta_results[eta_fam] = {
            "theta_theory": TAIL_FAMILIES[eta_fam]["theta"],
            "theta_emp_pilot": round(theta_emp, 4) if theta_emp is not None else None,
            "points": pts,
        }
        print(f"  {eta_fam:15s}: theta_theory={TAIL_FAMILIES[eta_fam]['theta']:.4f} | theta_emp={theta_emp} | pts={[(p['c'], p['m_star']) for p in pts]}", flush=True)

    diag_results.sort(key=lambda d: d["c_sort"])
    for d in diag_results:
        del d["c_sort"]
    print(f"\n=== 3. Diagnostic Scale Separation m_* vs m_KPZ in Exp(1) (M={M_max}, R={R}) ===", flush=True)
    for rec in diag_results:
        print(
            f"  c={str(rec['c']):>5s} | mu={rec['mu_m128']:.4f} | P_spine={rec['p_spine_m128']:.3f} | "
            f"phi_oct={rec['phi_oct_m128']:.3f} | D_perp={rec['delta_perp_m128']:.3f} | "
            f"chi_eff={rec['chi_eff_16_128']:.3f} | xi_eff={rec['xi_eff_16_128']:.3f}",
            flush=True,
        )

    elapsed = round(time.perf_counter() - t0, 2)
    out = {
        "study_id": "OP-2026-09",
        "phase": "T-015_pilot",
        "elapsed_seconds": elapsed,
        "R": R,
        "M_max": M_max,
        "collapse_fixed_u": collapse_results,
        "theta_hierarchy": theta_results,
        "exp_scale_separation": diag_results,
    }
    out_path = STUDY_DIR / "salidas" / "pilot_t015_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
    print(f"\nPilot completed in {elapsed}s -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
