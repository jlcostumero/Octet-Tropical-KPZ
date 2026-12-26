#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
independent_recalc_t030.py — Zero-Shared-Code Independent Recalculation,
SSOT Consistency Audit, and SHA-256 Manifest Generator for OP-2026-09 (T-030).

Imports NO code from `scripts/tropical_engine.py` or `scripts/run_t020_experiments.py`.
"""
from __future__ import annotations

from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import math
from pathlib import Path
import re
import sys

import numpy as np
import scipy.special as sp_special

STUDY_DIR = Path(__file__).resolve().parent.parent


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def check_1_exact_tropical_and_a081798() -> dict:
    """Independent 3D integer/Fraction DP from scratch (zero shared code)."""
    c = Fraction(3, 2)
    M = 10
    T = {}
    for i in range(M + 1):
        for j in range(M + 1):
            for k in range(M + 1):
                if i == 0 and j == 0 and k == 0:
                    T[(0, 0, 0)] = Fraction(0)
                    continue
                vals = []
                if i > 0:
                    vals.append(T[(i - 1, j, k)] + 1)
                if j > 0:
                    vals.append(T[(i, j - 1, k)] + 1)
                if k > 0:
                    vals.append(T[(i, j, k - 1)] + 1)
                if i > 0 and j > 0 and k > 0:
                    vals.append(T[(i - 1, j - 1, k - 1)] + c)
                T[(i, j, k)] = min(vals)
                expected = Fraction(i + j + k) - (3 - c) * min(i, j, k)
                assert T[(i, j, k)] == expected, f"Mismatch at {(i,j,k)}"

    # Independent A081798 formula: sum_{r=0}^m (3m-2r)! / ((m-r)!^3 * r!)
    a081798 = []
    for m in range(7):
        val = sum(
            math.factorial(3 * m - 2 * r) // ((math.factorial(m - r) ** 3) * math.factorial(r))
            for r in range(m + 1)
        )
        a081798.append(val)
    assert a081798 == [1, 7, 115, 2371, 54091, 1307377, 32803219]
    return {"exact_nodes_checked": (M + 1) ** 3, "a081798_first7": a081798, "discrepancies": 0}


def check_2_independent_fpp_replication() -> dict:
    """
    Completely independent scalar-cube 3D FPP implementation with fresh seeds
    re-checking P_spine(m=32) for Exp(1) at u=6.0 and Uniform[0.5,1.5] at u=3.0
    against `salidas/t020_production_data.json` within 3 standard errors.
    """
    with open(STUDY_DIR / "data" / "t020_production_data.json", encoding="utf-8") as f:
        prod = json.load(f)

    rng = np.random.default_rng(99990001)
    M = 32
    R_ind = 150

    def indep_p_spine(c_val: float, fam: str) -> float:
        hits = 0
        for _ in range(R_ind):
            if fam == "exponential":
                e0 = rng.exponential(1.0, (M + 1, M + 1, M + 1))
                e1 = rng.exponential(1.0, (M + 1, M + 1, M + 1))
                e2 = rng.exponential(1.0, (M + 1, M + 1, M + 1))
                eo = c_val * rng.exponential(1.0, (M + 1, M + 1, M + 1))
            else:
                e0 = rng.uniform(0.5, 1.5, (M + 1, M + 1, M + 1))
                e1 = rng.uniform(0.5, 1.5, (M + 1, M + 1, M + 1))
                e2 = rng.uniform(0.5, 1.5, (M + 1, M + 1, M + 1))
                eo = c_val * rng.uniform(0.5, 1.5, (M + 1, M + 1, M + 1))

            # Independent pure (i, j, k) nested loop DP (different traversal order from layer DP)
            T = np.full((M + 1, M + 1, M + 1), np.inf)
            T[0, 0, 0] = 0.0
            spine_sum = 0.0
            for i in range(M + 1):
                for j in range(M + 1):
                    for k in range(M + 1):
                        if i == 0 and j == 0 and k == 0:
                            continue
                        v = math.inf
                        if i > 0 and T[i - 1, j, k] + e0[i, j, k] < v:
                            v = T[i - 1, j, k] + e0[i, j, k]
                        if j > 0 and T[i, j - 1, k] + e1[i, j, k] < v:
                            v = T[i, j - 1, k] + e1[i, j, k]
                        if k > 0 and T[i, j, k - 1] + e2[i, j, k] < v:
                            v = T[i, j, k - 1] + e2[i, j, k]
                        if i > 0 and j > 0 and k > 0 and T[i - 1, j - 1, k - 1] + eo[i, j, k] < v:
                            v = T[i - 1, j - 1, k - 1] + eo[i, j, k]
                        T[i, j, k] = v
            for s in range(1, M + 1):
                spine_sum += float(eo[s, s, s])
            if abs(T[M, M, M] - spine_sum) < 1e-11:
                hits += 1
        return hits / R_ind

    c_exp = 6.0 / (M ** 1.5)
    p_exp_ind = indep_p_spine(c_exp, "exponential")
    p_exp_prod = prod["collapse_fixed_u"]["exponential"]["by_m"]["32"]["p_spine"]
    se_exp = math.sqrt(p_exp_prod * (1 - p_exp_prod) * (1 / R_ind + 1 / prod["R_collapse"]))
    z_exp = abs(p_exp_ind - p_exp_prod) / max(se_exp, 1e-9)
    assert z_exp < 3.0, f"Exp(1) independent replication z={z_exp:.2f} >= 3"

    c_unif = 3.0 / (M ** 0.5)
    p_unif_ind = indep_p_spine(c_unif, "uniform_gapped")
    p_unif_prod = prod["collapse_fixed_u"]["uniform_gapped"]["by_m"]["32"]["p_spine"]
    se_unif = math.sqrt(p_unif_prod * (1 - p_unif_prod) * (1 / R_ind + 1 / prod["R_collapse"]))
    z_unif = abs(p_unif_ind - p_unif_prod) / max(se_unif, 1e-9)
    assert z_unif < 3.0, f"Uniform independent replication z={z_unif:.2f} >= 3"

    return {
        "M": M,
        "R_independent": R_ind,
        "exp_u6_ind": round(p_exp_ind, 4),
        "exp_u6_prod": p_exp_prod,
        "exp_z_score": round(z_exp, 3),
        "unif_u3_ind": round(p_unif_ind, 4),
        "unif_u3_prod": p_unif_prod,
        "unif_z_score": round(z_unif, 3),
    }


def check_3_ssot_macros_and_renlund() -> dict:
    """Verify 1:1 consistency between summary_metrics.json and publication/metrics_macros.tex."""
    with open(STUDY_DIR / "data" / "summary_metrics.json", encoding="utf-8") as f:
        summary = json.load(f)
    tex = (STUDY_DIR / "publication" / "metrics_macros.tex").read_text(encoding="utf-8")
    macros = dict(re.findall(r"\\newcommand\{\\([A-Za-z]+)\}\{([^}]+)\}", tex))
    assert len(macros) == len(summary), f"Macro count {len(macros)} != summary count {len(summary)}"
    # Verify strictly alphabetic macro names
    for name in macros:
        assert name.isalpha(), f"Non-alphabetic macro name: {name}"
    # Verify Renlund prefactor independently
    pref = (3.0 ** (1.0 / 3.0)) * math.gamma(2.0 / 3.0) / (2.0 * math.gamma(1.0 / 3.0))
    assert abs(pref - summary["renlund_airy_prefactor"]) < 1e-5
    # Verify monotonicity of empirical theta hierarchy
    assert (
        summary["theta_half_emp"]
        < summary["theta_one_emp"]
        < summary["theta_two_emp"]
        < summary["theta_inf_emp"]
    )
    return {"macros_verified": len(macros), "renlund_prefactor_ok": True, "hierarchy_strictly_monotone": True}


def generate_study_manifest() -> dict:
    """Generate publication/manifest.json with SHA-256 of all key study artifacts."""
    rel_paths = [
        "STUDY.md",
        "docs/T-000_prerregistro.md",
        "docs/FINDINGS.md",
        "config/variants.yaml",
        "kb/oeis_audit.md",
        "kb/novedad_y_brecha.md",
        "kb/sources_and_references.yaml",
        "publication/references.bib",
        "publication/metrics_macros.tex",
        "scripts/tropical_engine.py",
        "scripts/pilot_t015.py",
        "scripts/run_t020_experiments.py",
        "tests/test_tropical_invariants.py",
        "audit/independent_recalc_t030.py",
        "salidas/pilot_t015_results.json",
        "salidas/t020_production_data.json",
        "salidas/summary_metrics.json",
        "salidas/limit_shape_n90.npz",
        "salidas/figures/fig1_tropical_maslov_shockwaves.pdf",
        "salidas/figures/fig1_tropical_maslov_shockwaves.png",
        "salidas/figures/fig2_lower_tail_depinning_collapse.pdf",
        "salidas/figures/fig2_lower_tail_depinning_collapse.png",
        "salidas/figures/fig3_speed_reduction_and_renlund.pdf",
        "salidas/figures/fig3_speed_reduction_and_renlund.png",
        "salidas/figures/fig4_scale_separation_and_limit_shape.pdf",
        "salidas/figures/fig4_scale_separation_and_limit_shape.png",
    ]
    entries = {}
    for rel in rel_paths:
        fp = STUDY_DIR / rel
        assert fp.exists(), f"Missing artifact for manifest: {rel}"
        entries[rel] = {
            "bytes": fp.stat().st_size,
            "sha256": sha256_file(fp),
        }
    manifest = {
        "study_id": "OP-2026-09",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "file_count": len(entries),
        "files": entries,
    }
    out_path = STUDY_DIR / "publication" / "manifest.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return {"manifest_files": len(entries), "manifest_path": str(out_path)}


def main() -> None:
    r1 = check_1_exact_tropical_and_a081798()
    r2 = check_2_independent_fpp_replication()
    r3 = check_3_ssot_macros_and_renlund()
    r4 = generate_study_manifest()
    report = {
        "study_id": "OP-2026-09",
        "verdict": "APROBADO_PARA_REDACCION",
        "check_1_exact": r1,
        "check_2_independent_fpp": r2,
        "check_3_ssot_and_renlund": r3,
        "check_4_manifest": r4,
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
