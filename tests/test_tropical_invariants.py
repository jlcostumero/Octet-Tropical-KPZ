#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
test_tropical_invariants.py — Dual unittest / pytest Invariant Suite for OP-2026-09.

Compatible with both `python -m unittest` (no pytest required on Windows) and `pytest`.
Covers all exact deterministic, symbolic (SymPy), Bessel-Airy (Renlund 2011),
and stochastic FPP invariants preregistered in docs/T-000_prerregistro.md.
"""
from __future__ import annotations

from fractions import Fraction
import math
from pathlib import Path
import sys
import unittest

import numpy as np
import scipy.special as sp_special
import sympy as sp

STUDY_DIR = Path(__file__).resolve().parent.parent
REPO_ROOT = STUDY_DIR if (STUDY_DIR / 'core').exists() else STUDY_DIR.parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(STUDY_DIR / "scripts"))

from core.recurrence_engine import extract_sequences, run_unified_recurrence
from tropical_engine import (
    exact_fundamental_kernel,
    exact_hopf_lax_boundary,
    exact_tropical_dp,
    maslov_free_energy_logsumexp,
    run_fpp_ensemble,
    run_single_realization_with_weights,
)


class TestTropicalAndFPPInvariants(unittest.TestCase):
    """Exact and stochastic validation invariants for OP-2026-09 (T-015)."""

    def test_exact_deterministic_tropical_formula_rational_and_negative(self) -> None:
        """Exact int/Fraction equality T_c(i,j,k) == (i+j+k) - max(0,3-c)*min(i,j,k)."""
        test_cs = [
            -1,
            0,
            Fraction(3, 2),
            2,
            Fraction(5, 2),
            3,
            Fraction(7, 2),
        ]
        M = 12
        for c in test_cs:
            T, _ = exact_tropical_dp(M, M, M, c)
            for i in range(M + 1):
                for j in range(M + 1):
                    for k in range(M + 1):
                        expected = exact_fundamental_kernel(i, j, k, c)
                        self.assertEqual(T[(i, j, k)], expected)

    def test_exact_hopf_lax_inhomogeneous_boundary(self) -> None:
        """Exact infimal convolution on compatible 1-Lipschitz rational boundary data psi."""
        def psi(i: int, j: int, k: int) -> Fraction:
            return Fraction(min(i, 2) + 2 * j + 3 * k, 4)

        c = Fraction(3, 2)
        M = 6
        T, _ = exact_tropical_dp(M, M, M, c, boundary_fn=psi)
        for i in range(M + 1):
            for j in range(M + 1):
                for k in range(M + 1):
                    hl = exact_hopf_lax_boundary(i, j, k, c, psi)
                    self.assertEqual(T[(i, j, k)], hl)

    def test_exact_geodesic_degeneracy_collapse_and_oeis(self) -> None:
        """
        Verify exact diagonal optimal geodesic counts:
          - c > 3: A006480 = (3m)! / (m!)^3
          - c = 3: A081798 = V_{-1}(m, m, m) cross-checked against core/recurrence_engine.py
          - c < 3: 1 (complete collapse to unique central spine)
        """
        M = 6
        # Cross-check against shared core SSOT engine at alpha = -1
        summaries, _ = run_unified_recurrence(max_n=3 * M, gamma=1, beta=0, alpha=-1)
        _, c_core_minus1 = extract_sequences(summaries)
        expected_a081798 = [1, 7, 115, 2371, 54091, 1307377, 32803219]
        self.assertEqual(c_core_minus1, expected_a081798)

        _, cnt_gt3 = exact_tropical_dp(M, M, M, Fraction(7, 2))
        _, cnt_eq3 = exact_tropical_dp(M, M, M, 3)
        _, cnt_lt3 = exact_tropical_dp(M, M, M, Fraction(5, 2))

        for m in range(M + 1):
            a006480 = math.factorial(3 * m) // (math.factorial(m) ** 3)
            self.assertEqual(cnt_gt3[(m, m, m)], a006480)
            self.assertEqual(cnt_eq3[(m, m, m)], expected_a081798[m])
            self.assertEqual(cnt_lt3[(m, m, m)], 1)

    def test_maslov_dequantization_uniform_bound_and_sympy_saddle(self) -> None:
        """Verify |f_eps - T_c/n| <= eps * ln(4) and SymPy saddle-point derivative."""
        # 1. Uniform combinatorial sandwich bound
        for c in (1.5, 2.5, 3.0, 4.0):
            for eps in (0.5, 0.2, 0.05):
                for (i, j, k) in ((10, 10, 10), (6, 12, 18), (15, 5, 10)):
                    n = i + j + k
                    f_eps = maslov_free_energy_logsumexp(i, j, k, c, eps)
                    t_det = float(exact_fundamental_kernel(i, j, k, Fraction(str(c)))) / n
                    diff = abs(f_eps - t_det)
                    self.assertLessEqual(diff, eps * math.log(4.0) + 1e-12)

        # 2. SymPy verification of the saddle-point equation d/drho [1 + (c-3)*rho - eps*s(rho)] = 0
        x, y, z, rho, c_sym, eps_sym = sp.symbols("x y z rho c eps", positive=True)
        s_rho = (
            (1 - 2 * rho) * sp.log(1 - 2 * rho)
            - (x - rho) * sp.log(x - rho)
            - (y - rho) * sp.log(y - rho)
            - (z - rho) * sp.log(z - rho)
            - rho * sp.log(rho)
        )
        # Substitute x + y + z = 1 in derivative
        df = sp.diff(1 + (c_sym - 3) * rho - eps_sym * s_rho, rho)
        # Collect log terms: d/drho [1 + (c-3)*rho - eps*s(rho)] = (c-3) - eps*log((x-rho)(y-rho)(z-rho)/(rho*(1-2*rho)^2))
        lhs_expected = (c_sym - 3) - eps_sym * sp.log(((x - rho) * (y - rho) * (z - rho)) / (rho * (1 - 2 * rho) ** 2))
        self.assertEqual(sp.simplify(sp.logcombine(df - lhs_expected, force=True)), 0)

    def test_renlund_2011_airy_turning_point_asymptotic(self) -> None:
        """Verify Proposition 3.4: Renlund's Bessel ratio satisfies pi_0(lam)/lam^(1/3) -> 0.364508..."""
        exact_prefactor = (3.0 ** (1.0 / 3.0)) * math.gamma(2.0 / 3.0) / (2.0 * math.gamma(1.0 / 3.0))
        lam = 1e-5
        mu = 2.0 / lam
        ratio = float(sp_special.jve(3.0 + mu, mu) / sp_special.jve(2.0 + mu, mu))
        num = (2.0 * lam * lam + 4.0 * lam + 1.0) - (lam + 1.0) * ratio
        den = (2.0 * lam * lam + 8.0 * lam + 5.0) - (lam + 3.0) * ratio
        pi0 = num / den
        rel_err = abs((pi0 / (lam ** (1.0 / 3.0))) - exact_prefactor) / exact_prefactor
        self.assertLess(rel_err, 0.01)

    def test_backtracker_exact_weight_sum_and_lemma_3_1(self) -> None:
        """Verify geodesic weight sum == T(M,M,M) to <1e-12 and n_tet == 3*(M - n_oct)."""
        for fam in ("exponential", "weibull_half", "rayleigh", "uniform_gapped"):
            for c in (0.15, 0.8, 3.0, math.inf):
                t_dp, t_path, n_tet, n_oct = run_single_realization_with_weights(
                    M=14, c=c, eta_family=fam, x_family="exponential", seed=202609
                )
                self.assertAlmostEqual(t_dp, t_path, delta=1e-12)
                self.assertEqual(n_tet, 3 * (14 - n_oct))

    def test_uniform_gapped_exact_inactive_phase_above_c_9(self) -> None:
        """For eta, X ~ Uniform[0.5, 1.5], c*0.5 >= 3*1.5 (c >= 9) forces phi_oct == 0 identically."""
        res = run_fpp_ensemble(
            M=20,
            R=20,
            c=9.5,
            eta_family="uniform_gapped",
            x_family="uniform_gapped",
            checkpoints=[10, 20],
            backtrack=True,
            seed=20260901,
            chunk_size=20,
        )
        assert res.phi_oct is not None and res.n_tet is not None and res.n_oct is not None
        self.assertEqual(float(np.max(res.phi_oct)), 0.0)
        self.assertTrue(np.all(res.n_tet[:, 0] == 30))
        self.assertTrue(np.all(res.n_tet[:, 1] == 60))


if __name__ == "__main__":
    unittest.main()
