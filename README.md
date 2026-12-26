# Lower-Tail Depinning Scaling, Tropical Shockwaves ($c_c = 3$), and $(2+1)$D Directed First-Passage Percolation on the Octet Truss (`OP-2026-09`)

[![License: CC BY 4.0](https://img.shields.io/badge/License-CC_BY_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by/4.0/)

**Author:** José Luis Costumero Burgos ([ORCID: 0009-0009-6913-6954](https://orcid.org/0009-0009-6913-6954))  
**Parent Study:** `OP-2026-01` ([Zenodo Concept DOI: `10.5281/zenodo.25465861`](https://doi.org/10.5281/zenodo.25465861))  
**Manuscript PDF:** [`publication/OP-2026-09_paper.pdf`](publication/OP-2026-09_paper.pdf)

---

## Overview

This repository archives the complete reproducible codebase, exact arithmetic verifiers, Monte Carlo datasets, vector figures, SHA-256 manifest, and LaTeX source for **OP-2026-09**, investigating $(2+1)$D directed first-passage percolation (FPP) and its deterministic $(\min,+)$ tropical limit on the directed three-dimensional Octet Truss $\mathbb{Z}_{\ge 0}^3$.

### Key Results
1. **Deterministic Tropical Baseline (`Propositions 2.1–2.2`):** Exact `int`/`Fraction` verification of the $c_c = 3$ threshold, compatible $1$-Lipschitz Hopf--Lax infimal convolution, Wulff subdifferential $2$-simplex bifurcation, diagonal geodesic degeneracy collapse (`A006480` $\to$ `A081798` $\to$ `1`), and Maslov dequantization of the positive Boltzmann sector.
2. **Lower-Tail Depinning Theorem (`Theorem 3.2` & `Corollary 3.3`):** Via an edge-disjoint $K$-block decomposition, for tetrahedral edge weights with lower tail $\mathbb{P}(\eta \le u) \asymp u^\gamma$ ($\gamma \in (0,\infty]$) and octahedral shortcuts $\omega = c X$ ($\operatorname{Var}(X) > 0$),
   $$P_{\mathrm{spine}}(m, c) \le C \exp\!\left(-\kappa \, c^{\theta(\gamma)} m\right), \qquad \theta(\gamma) = \frac{2\gamma}{\gamma+2}, \qquad c - \mu(c; 1,1,1) \ge \kappa' \, c^{\frac{2(\gamma+1)}{\gamma+2}},$$
   ruling out permanent spine pinning at any fixed $c > 0$ for every distribution of $\eta$.
3. **Solvable Ladder Analogy (`Proposition 3.4`):** Turning-point asymptotics of Renlund's exact Bessel formula on the undirected $2$-rail exponential ladder (`arXiv:1102.4744`, Eq. 14 & Footnote 2) yield $\pi_0(\lambda) \sim \frac{3^{1/3}\Gamma(2/3)}{2\Gamma(1/3)}\lambda^{1/3} \approx 0.364506\,\lambda^{1/3}$, exhibiting the same $c^{4/3}$ exponent at $\gamma = 1$.
4. **Four-Tail Monte Carlo Collapse & Wandering Diagnostics (`Section 4`):** Across $\gamma \in \{1/2, 1, 2, \infty\}$ ($R = 600$, $M \le 128$, $B = 2000$ bootstrap resamples), $P_{\mathrm{spine}}(m,c)$ collapses onto master curves in $u_\gamma = c\,m^{1/2+1/\gamma}$ with strict empirical ordering $\hat{\theta}_{\mathrm{emp}} = 0.4392, 0.6951, 1.0115, 1.8383$, and exact spine survival vanishes while transverse wandering $\Delta_\perp$ remains $O(1)$.

---

## Repository Structure

```text
.
├── core/                      # Shared exact recurrence & OEIS verifier modules
├── scripts/                   # tropical_engine.py, pilot_t015.py, run_t020_experiments.py
├── tests/                     # Dual unittest / pytest invariant suite (7/7 PASS)
├── audit/                     # Zero-shared-code independent recalculation (T-030)
├── data/                      # Production JSON/NPZ datasets & SSOT summary_metrics.json
├── config/                    # variants.yaml parameterization
├── kb/                        # Verified CrossRef/DataCite DOI registry
├── publication/               # OP-2026-09_paper.pdf, .tex, references.bib, metrics_macros.tex, figures/, manifest.json
├── CITATION.cff               # Citation metadata
├── .zenodo.json               # Zenodo archive metadata
└── LICENSE                    # Multi-license notice (CC-BY-4.0 / MIT)
```

---

## Reproducibility Quick Start

```bash
pip install -r requirements.txt

# 1. Run exact deterministic, symbolic (SymPy), Airy-Olver, and FPP invariant tests (7/7 PASS)
python -m unittest discover -s tests -v

# 2. Regenerate all 4 vector figures (PDF + PNG 300 dpi) from archived data in ~2 seconds
python scripts/run_t020_experiments.py --plot-only

# 3. Run zero-shared-code independent recalculation audit
python audit/independent_recalc_t030.py
```
