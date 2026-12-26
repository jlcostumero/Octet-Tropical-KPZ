#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
tropical_engine.py — Exact Deterministic Min-Plus Engine & Batched Vectorized
(2+1)D Directed First-Passage Percolation Engine on the 3D Octet Truss.

Study: OP-2026-09 (Lower-Tail Depinning Scaling, Tropical Shockwaves, and
(2+1)D Directed FPP on the Octet Truss).

Exact arithmetic policy (AGENTS.md):
- All deterministic tropical recurrences, Hopf-Lax boundary convolutions, and
  optimal geodesic counts use exact Python `int` or `fractions.Fraction`.
- Vectorized `numpy.float64` (and `uint8` parent pointers) is used strictly for
  reproducible Monte Carlo FPP ensembles and finite-temperature Maslov checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

ExactScalar = Union[int, Fraction]


# =============================================================================
# 1. Exact Deterministic Tropical Engine (int / Fraction — Zero Float)
# =============================================================================

def exact_tropical_dp(
    max_i: int,
    max_j: int,
    max_k: int,
    c: ExactScalar,
    boundary_fn: Optional[Callable[[int, int, int], ExactScalar]] = None,
) -> Tuple[Dict[Tuple[int, int, int], ExactScalar], Dict[Tuple[int, int, int], int]]:
    """
    Exact (min, +) dynamic programming on [0, max_i] x [0, max_j] x [0, max_k]
    using arbitrary-precision `int` or `Fraction`.

    Also computes the exact number of optimal geodesics `counts[(i,j,k)]`
    attaining the minimum arrival time T_c(i,j,k).

    If `boundary_fn` is None, uses the standard point source T_c(0,0,0) = 0
    (and free propagation along boundary walls with unit tetrahedral edges).
    If `boundary_fn` is provided, fixes T_c(i,j,k) = boundary_fn(i,j,k) on the
    coordinate walls i*j*k == 0 (for testing exact Hopf-Lax infimal convolution).
    """
    use_frac = isinstance(c, Fraction)
    one: ExactScalar = Fraction(1) if use_frac else 1
    zero: ExactScalar = Fraction(0) if use_frac else 0

    T: Dict[Tuple[int, int, int], ExactScalar] = {}
    counts: Dict[Tuple[int, int, int], int] = {}

    for i in range(max_i + 1):
        for j in range(max_j + 1):
            for k in range(max_k + 1):
                if boundary_fn is not None and (i == 0 or j == 0 or k == 0):
                    val = boundary_fn(i, j, k)
                    if use_frac and not isinstance(val, Fraction):
                        val = Fraction(val)
                    T[(i, j, k)] = val
                    counts[(i, j, k)] = 1
                    continue

                if i == 0 and j == 0 and k == 0:
                    T[(0, 0, 0)] = zero
                    counts[(0, 0, 0)] = 1
                    continue

                candidates: List[Tuple[ExactScalar, int]] = []
                if i > 0:
                    candidates.append((T[(i - 1, j, k)] + one, counts[(i - 1, j, k)]))
                if j > 0:
                    candidates.append((T[(i, j - 1, k)] + one, counts[(i, j - 1, k)]))
                if k > 0:
                    candidates.append((T[(i, j, k - 1)] + one, counts[(i, j, k - 1)]))
                if i > 0 and j > 0 and k > 0:
                    candidates.append((T[(i - 1, j - 1, k - 1)] + c, counts[(i - 1, j - 1, k - 1)]))

                best = min(val for val, _ in candidates)
                total_cnt = sum(cnt for val, cnt in candidates if val == best)
                T[(i, j, k)] = best
                counts[(i, j, k)] = total_cnt

    return T, counts


def exact_fundamental_kernel(i: int, j: int, k: int, c: ExactScalar) -> ExactScalar:
    """Exact closed-form tropical kernel T_c(i,j,k) = (i+j+k) - max(0, 3-c)*min(i,j,k)."""
    zero: ExactScalar = Fraction(0) if isinstance(c, Fraction) else 0
    three: ExactScalar = Fraction(3) if isinstance(c, Fraction) else 3
    gain = three - c
    if gain < zero:
        gain = zero
    return (i + j + k) - gain * min(i, j, k)


def exact_hopf_lax_boundary(
    i: int,
    j: int,
    k: int,
    c: ExactScalar,
    boundary_fn: Callable[[int, int, int], ExactScalar],
) -> ExactScalar:
    """
    Exact discrete Hopf-Lax infimal convolution over boundary points
    b in {i=0} U {j=0} U {k=0} with b <= (i, j, k).
    """
    best: Optional[ExactScalar] = None
    for bi in range(i + 1):
        for bj in range(j + 1):
            for bk in range(k + 1):
                if bi == 0 or bj == 0 or bk == 0:
                    val = boundary_fn(bi, bj, bk) + exact_fundamental_kernel(i - bi, j - bj, k - bk, c)
                    if best is None or val < best:
                        best = val
    assert best is not None
    return best


def maslov_free_energy_logsumexp(i: int, j: int, k: int, c: float, eps: float) -> float:
    """
    Compute -eps * ln Z_eps(i,j,k) / (i+j+k) exactly via log-sum-exp over the
    4-nomial path counts N(i,j,k; r) = (i+j+k-2r)! / ((i-r)!(j-r)!(k-r)! r!).
    """
    n = i + j + k
    if n == 0:
        return 0.0
    rmax = min(i, j, k)
    log_terms = np.empty(rmax + 1, dtype=np.float64)
    for r in range(rmax + 1):
        log_mult = (
            math.lgamma(n - 2 * r + 1)
            - math.lgamma(i - r + 1)
            - math.lgamma(j - r + 1)
            - math.lgamma(k - r + 1)
            - math.lgamma(r + 1)
        )
        log_terms[r] = log_mult - (n + (c - 3.0) * r) / eps
    m_max = float(np.max(log_terms))
    log_z = m_max + math.log(float(np.sum(np.exp(log_terms - m_max))))
    return -eps * log_z / n


# =============================================================================
# 2. Lower-Tail Disorder Samplers (All Normalized to E[eta] = 1)
# =============================================================================

TAIL_FAMILIES: Dict[str, Dict[str, float]] = {
    "weibull_half": {"gamma": 0.5, "theta": 0.4, "u_exp": 2.5},
    "exponential": {"gamma": 1.0, "theta": 2.0 / 3.0, "u_exp": 1.5},
    "rayleigh": {"gamma": 2.0, "theta": 1.0, "u_exp": 1.0},
    "uniform_gapped": {"gamma": float("inf"), "theta": 2.0, "u_exp": 0.5},
}


def sample_eta(rng: np.random.Generator, family: str, size: Tuple[int, ...]) -> np.ndarray:
    """Sample i.i.d. tetrahedral edge weights with E[eta] = 1 and lower-tail index gamma."""
    if family == "exponential":
        return rng.exponential(scale=1.0, size=size)
    if family == "weibull_half":
        e = rng.exponential(scale=1.0, size=size)
        return 0.5 * (e * e)
    if family == "rayleigh":
        e = rng.exponential(scale=1.0, size=size)
        return (2.0 / math.sqrt(math.pi)) * np.sqrt(e)
    if family == "uniform_gapped":
        return rng.uniform(0.5, 1.5, size=size)
    raise ValueError(f"Unknown tail family: {family}")


def sample_x(rng: np.random.Generator, x_family: str, size: Tuple[int, ...]) -> np.ndarray:
    """Sample i.i.d. base octahedral weights X >= 0 with E[X] = 1."""
    if x_family == "exponential":
        return rng.exponential(scale=1.0, size=size)
    if x_family == "uniform_gapped":
        return rng.uniform(0.5, 1.5, size=size)
    raise ValueError(f"Unknown X family: {x_family}")


# =============================================================================
# 3. Batched Vectorized Stochastic (2+1)D Directed FPP Engine on [0, M]^3
# =============================================================================

@dataclass
class FPPBatchResult:
    """Summary observables over R independent realizations on [0, M]^3."""
    M: int
    R: int
    c: float
    eta_family: str
    x_family: str
    checkpoints: List[int]
    T_diag: np.ndarray               # shape (R, len(checkpoints))
    is_spine: Optional[np.ndarray]   # shape (R, len(checkpoints)), bool
    phi_oct: Optional[np.ndarray]    # shape (R, len(checkpoints)), float64
    delta_perp: Optional[np.ndarray] # shape (R, len(checkpoints)), float64
    n_tet: Optional[np.ndarray]      # shape (R, len(checkpoints)), int32
    n_oct: Optional[np.ndarray]      # shape (R, len(checkpoints)), int32


def _precompute_layer_indices(M: int) -> List[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """Precompute valid (i, j, k) coordinates in [0, M]^3 for each layer n = 0..3M."""
    layers: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    grid_i, grid_j = np.meshgrid(np.arange(M + 1, dtype=np.int32),
                                 np.arange(M + 1, dtype=np.int32),
                                 indexing="ij")
    sum_ij = grid_i + grid_j
    for n in range(3 * M + 1):
        k = n - sum_ij
        mask = (k >= 0) & (k <= M)
        ii = grid_i[mask]
        jj = grid_j[mask]
        kk = k[mask]
        layers.append((ii, jj, kk))
    return layers


def _backtrack_chunk(
    parents: np.ndarray,
    checkpoints: Sequence[int],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Backtrack optimal geodesics from (m, m, m) to (0, 0, 0) for each m in
    `checkpoints` across a chunk of B realizations.

    Parent codes: 0 -> (i-1,j,k), 1 -> (i,j-1,k), 2 -> (i,j,k-1), 3 -> (i-1,j-1,k-1).
    """
    B = parents.shape[0]
    C = len(checkpoints)
    is_spine = np.zeros((B, C), dtype=bool)
    phi_oct = np.zeros((B, C), dtype=np.float64)
    delta_perp = np.zeros((B, C), dtype=np.float64)
    n_tet_arr = np.zeros((B, C), dtype=np.int32)
    n_oct_arr = np.zeros((B, C), dtype=np.int32)

    # Fast exact spine check for every checkpoint: parent[b, s, s, s] == 3 for all 1 <= s <= m
    diag_codes = np.stack([parents[:, s, s, s] for s in range(1, max(checkpoints) + 1)], axis=1)
    cum_spine = np.cumprod(diag_codes == 3, axis=1, dtype=bool)
    for ci, m in enumerate(checkpoints):
        is_spine[:, ci] = cum_spine[:, m - 1]

    # Full vectorized backtracking for non-spine realizations
    for ci, m in enumerate(checkpoints):
        # Spine realizations have exact known values: n_oct=m, n_tet=0, phi_oct=1, delta_perp=0
        sp_mask = is_spine[:, ci]
        n_oct_arr[sp_mask, ci] = m
        n_tet_arr[sp_mask, ci] = 0
        phi_oct[sp_mask, ci] = 1.0
        delta_perp[sp_mask, ci] = 0.0

        active = np.nonzero(~sp_mask)[0]
        if active.size == 0:
            continue

        ci_pos = np.full(active.size, m, dtype=np.int32)
        cj_pos = np.full(active.size, m, dtype=np.int32)
        ck_pos = np.full(active.size, m, dtype=np.int32)
        oct_cnt = np.zeros(active.size, dtype=np.int32)
        tet_cnt = np.zeros(active.size, dtype=np.int32)
        perp_sq_sum = np.zeros(active.size, dtype=np.float64)
        node_cnt = np.zeros(active.size, dtype=np.int32)

        alive = np.ones(active.size, dtype=bool)
        while np.any(alive):
            idx = np.nonzero(alive)[0]
            b_idx = active[idx]
            ii = ci_pos[idx]
            jj = cj_pos[idx]
            kk = ck_pos[idx]

            # Transverse squared distance from diagonal i = j = k:
            # ||r - ((i+j+k)/3)(1,1,1)||^2 = ((i-j)^2 + (j-k)^2 + (k-i)^2) / 3
            di = ii - jj
            dj = jj - kk
            dk = kk - ii
            perp_sq_sum[idx] += (di * di + dj * dj + dk * dk) / 3.0
            node_cnt[idx] += 1

            code = parents[b_idx, ii, jj, kk]
            m0 = code == 0
            m1 = code == 1
            m2 = code == 2
            m3 = code == 3

            ci_pos[idx[m0]] -= 1
            cj_pos[idx[m1]] -= 1
            ck_pos[idx[m2]] -= 1
            ci_pos[idx[m3]] -= 1
            cj_pos[idx[m3]] -= 1
            ck_pos[idx[m3]] -= 1

            tet_cnt[idx[m0 | m1 | m2]] += 1
            oct_cnt[idx[m3]] += 1

            done = (ci_pos[idx] == 0) & (cj_pos[idx] == 0) & (ck_pos[idx] == 0)
            alive[idx[done]] = False

        n_oct_arr[active, ci] = oct_cnt
        n_tet_arr[active, ci] = tet_cnt
        # Step-weighted octahedral fraction: 3*n_oct / (3*n_oct + n_tet) = n_oct / m
        phi_oct[active, ci] = oct_cnt / float(m)
        delta_perp[active, ci] = np.sqrt(perp_sq_sum / np.maximum(node_cnt, 1))

    return is_spine, phi_oct, delta_perp, n_tet_arr, n_oct_arr


def run_fpp_ensemble(
    M: int,
    R: int,
    c: float,
    eta_family: str = "exponential",
    x_family: str = "exponential",
    checkpoints: Optional[Sequence[int]] = None,
    backtrack: Union[bool, str] = True,
    seed: int = 20260901,
    chunk_size: int = 16,
) -> FPPBatchResult:
    """
    Run R independent realizations of (2+1)D directed FPP on the causal cube [0, M]^3.

    Parameters
    ----------
    backtrack : bool or {"spine_only"}
        - True: stores uint8 parent pointers and backtracks full geodesics (phi_oct, delta_perp, is_spine).
        - "spine_only": tracks exact diagonal spine optimality O(B*M) with zero 3D parent array and in-place SIMD np.minimum.
        - False: computes T(m, m, m) only (fastest).
    """
    if checkpoints is None:
        cp_list = [M]
    else:
        cp_list = sorted(set(int(m) for m in checkpoints))
        if any(m < 1 or m > M for m in cp_list):
            raise ValueError("All checkpoints must satisfy 1 <= m <= M")

    full_bt = (backtrack is True)
    spine_only = (backtrack == "spine_only")
    track_spine = full_bt or spine_only

    rng = np.random.default_rng(seed)
    layers = _precompute_layer_indices(M)
    use_oct = math.isfinite(c)

    T_diag_all = np.empty((R, len(cp_list)), dtype=np.float64)
    is_spine_all = np.empty((R, len(cp_list)), dtype=bool) if track_spine else None
    phi_oct_all = np.empty((R, len(cp_list)), dtype=np.float64) if full_bt else None
    delta_perp_all = np.empty((R, len(cp_list)), dtype=np.float64) if full_bt else None
    n_tet_all = np.empty((R, len(cp_list)), dtype=np.int32) if full_bt else None
    n_oct_all = np.empty((R, len(cp_list)), dtype=np.int32) if full_bt else None

    cp_map = {m: idx for idx, m in enumerate(cp_list)}
    max_cp = max(cp_list)

    for start in range(0, R, chunk_size):
        B = min(chunk_size, R - start)
        win = np.full((4, B, M + 1, M + 1), np.inf, dtype=np.float64)
        win[0, :, 0, 0] = 0.0

        parents = np.zeros((B, M + 1, M + 1, M + 1), dtype=np.uint8) if full_bt else None
        diag_is_oct = np.zeros((B, max_cp), dtype=bool) if spine_only else None

        for n in range(1, 3 * M + 1):
            cur = win[n % 4]
            cur.fill(np.inf)
            prev1 = win[(n - 1) % 4]

            lo = max(0, n - 2 * M)
            hi = min(M, n)
            w = hi - lo + 1

            best = np.full((B, w, w), np.inf, dtype=np.float64)
            best_code = np.zeros((B, w, w), dtype=np.uint8) if full_bt else None

            # Direction 0: from (i-1, j, k)
            i0_lo = max(1, lo)
            if i0_lo <= hi:
                s0 = i0_lo - lo
                cand0 = prev1[:, i0_lo - 1 : hi, lo : hi + 1] + sample_eta(rng, eta_family, (B, hi - i0_lo + 1, w))
                best[:, s0:, :] = cand0
                if full_bt:
                    best_code[:, s0:, :] = 0

            # Direction 1: from (i, j-1, k)
            j1_lo = max(1, lo)
            if j1_lo <= hi:
                s1 = j1_lo - lo
                cand1 = prev1[:, lo : hi + 1, j1_lo - 1 : hi] + sample_eta(rng, eta_family, (B, w, hi - j1_lo + 1))
                if full_bt:
                    imp1 = cand1 < best[:, :, s1:]
                    best[:, :, s1:] = np.where(imp1, cand1, best[:, :, s1:])
                    best_code[:, :, s1:] = np.where(imp1, np.uint8(1), best_code[:, :, s1:])
                else:
                    np.minimum(best[:, :, s1:], cand1, out=best[:, :, s1:])

            # Direction 2: from (i, j, k-1)
            cand2 = prev1[:, lo : hi + 1, lo : hi + 1] + sample_eta(rng, eta_family, (B, w, w))
            if full_bt:
                imp2 = cand2 < best
                best = np.where(imp2, cand2, best)
                best_code = np.where(imp2, np.uint8(2), best_code)
            else:
                np.minimum(best, cand2, out=best)

            # Direction 3: octahedral shortcut from (i-1, j-1, k-1)
            if use_oct and n >= 3:
                p3_lo = max(1, lo)
                if p3_lo <= hi:
                    s3 = p3_lo - lo
                    prev3 = win[(n - 3) % 4]
                    cand3 = prev3[:, p3_lo - 1 : hi, p3_lo - 1 : hi] + c * sample_x(
                        rng, x_family, (B, hi - p3_lo + 1, hi - p3_lo + 1)
                    )
                    if full_bt:
                        imp3 = cand3 < best[:, s3:, s3:]
                        best[:, s3:, s3:] = np.where(imp3, cand3, best[:, s3:, s3:])
                        best_code[:, s3:, s3:] = np.where(imp3, np.uint8(3), best_code[:, s3:, s3:])
                    else:
                        if spine_only and (n % 3 == 0):
                            m_d = n // 3
                            if m_d <= max_cp:
                                diag_is_oct[:, m_d - 1] = cand3[:, m_d - p3_lo, m_d - p3_lo] < best[:, m_d - lo, m_d - lo]
                        np.minimum(best[:, s3:, s3:], cand3, out=best[:, s3:, s3:])

            ii, jj, kk = layers[n]
            cur[:, ii, jj] = best[:, ii - lo, jj - lo]
            if full_bt:
                parents[:, ii, jj, kk] = best_code[:, ii - lo, jj - lo]

            if n % 3 == 0:
                m_diag = n // 3
                if m_diag in cp_map:
                    T_diag_all[start : start + B, cp_map[m_diag]] = cur[:, m_diag, m_diag]

        if full_bt:
            sp, ph, dp, nt, no = _backtrack_chunk(parents, cp_list)
            is_spine_all[start : start + B] = sp
            phi_oct_all[start : start + B] = ph
            delta_perp_all[start : start + B] = dp
            n_tet_all[start : start + B] = nt
            n_oct_all[start : start + B] = no
        elif spine_only:
            cum_sp = np.cumprod(diag_is_oct, axis=1, dtype=bool)
            for ci, m in enumerate(cp_list):
                is_spine_all[start : start + B, ci] = cum_sp[:, m - 1]

    return FPPBatchResult(
        M=M,
        R=R,
        c=c,
        eta_family=eta_family,
        x_family=x_family,
        checkpoints=cp_list,
        T_diag=T_diag_all,
        is_spine=is_spine_all,
        phi_oct=phi_oct_all,
        delta_perp=delta_perp_all,
        n_tet=n_tet_all,
        n_oct=n_oct_all,
    )


def run_single_realization_with_weights(
    M: int,
    c: float,
    eta_family: str = "exponential",
    x_family: str = "exponential",
    seed: int = 12345,
) -> Tuple[float, float, int, int]:
    """
    Single-realization verifier storing explicit edge weights to assert exact
    equality between T(M, M, M) and the sum of edge weights along the backtracked
    geodesic (to < 1e-12).
    """
    rng = np.random.default_rng(seed)
    w0 = sample_eta(rng, eta_family, (M + 1, M + 1, M + 1))
    w1 = sample_eta(rng, eta_family, (M + 1, M + 1, M + 1))
    w2 = sample_eta(rng, eta_family, (M + 1, M + 1, M + 1))
    w3 = c * sample_x(rng, x_family, (M + 1, M + 1, M + 1)) if math.isfinite(c) else np.full((M + 1, M + 1, M + 1), np.inf)

    T = np.full((M + 1, M + 1, M + 1), np.inf, dtype=np.float64)
    P = np.zeros((M + 1, M + 1, M + 1), dtype=np.uint8)
    T[0, 0, 0] = 0.0

    for i in range(M + 1):
        for j in range(M + 1):
            for k in range(M + 1):
                if i == 0 and j == 0 and k == 0:
                    continue
                best = math.inf
                code = 0
                if i > 0:
                    v = T[i - 1, j, k] + w0[i, j, k]
                    if v < best:
                        best, code = v, 0
                if j > 0:
                    v = T[i, j - 1, k] + w1[i, j, k]
                    if v < best:
                        best, code = v, 1
                if k > 0:
                    v = T[i, j, k - 1] + w2[i, j, k]
                    if v < best:
                        best, code = v, 2
                if i > 0 and j > 0 and k > 0 and math.isfinite(c):
                    v = T[i - 1, j - 1, k - 1] + w3[i, j, k]
                    if v < best:
                        best, code = v, 3
                T[i, j, k] = best
                P[i, j, k] = code

    # Reconstruct geodesic and sum its exact weights
    i, j, k = M, M, M
    path_sum = 0.0
    n_tet = 0
    n_oct = 0
    while (i, j, k) != (0, 0, 0):
        code = int(P[i, j, k])
        if code == 0:
            path_sum += float(w0[i, j, k])
            i -= 1
            n_tet += 1
        elif code == 1:
            path_sum += float(w1[i, j, k])
            j -= 1
            n_tet += 1
        elif code == 2:
            path_sum += float(w2[i, j, k])
            k -= 1
            n_tet += 1
        else:
            path_sum += float(w3[i, j, k])
            i -= 1
            j -= 1
            k -= 1
            n_oct += 1

    return float(T[M, M, M]), path_sum, n_tet, n_oct
