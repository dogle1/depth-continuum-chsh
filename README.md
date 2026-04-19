# Depth-Coordinate CHSH Simulation

Supplementary code for the manuscript:

> Ogle, D. *A Depth-Coordinate Proposal for Measurement, Entanglement,
> and Wave-Particle Duality.* (Manuscript, 2026)

This repository contains the simulation code used to produce the CHSH
numerical result and Figure 1 reported in Section 6 of the paper.

## What this code does

It numerically evaluates the Satyalogos Transform (equations 5–6 of the
paper) for the specific angle-dependent ansatz:

```
R(u, θ) = 1 + sin(2πu + θ) · exp(-u/τ)
```

at the singlet-optimal CHSH measurement angles:

```
θ_A  = 0        θ_A' = π/4
θ_B  = π/8      θ_B' = 3π/8
```

Under the parameter choice specified in the paper (τ = 5, κ = 0.3, Δ = 0.5),
the simulation produces:

- **S ≈ −2.32** (violates the classical CHSH bound |S| ≤ 2)
- **|S| < 2√2 ≈ 2.828** (below the Tsirelson bound)
- Endpoint correlations consistent with the quantum-mechanical
  singlet prediction: E(0, 0) ≈ −1.000 and E(0, π) ≈ +1.000
- Substantial deviation from −cos(θ) at intermediate angles, with
  maximum deviation ≈ 0.79

These results are reported honestly in the paper, including the
deviation from the quantum-mechanical singlet prediction. The
numerical outcome is *evidence of partial promise, not success*; see
Sections 6.3–6.5 of the paper for full interpretation.

## What this code does not claim

This simulation is **not** a demonstration that local hidden variables
violate Bell's theorem. The depth coordinate δ is proposed as a
non-local structural parameter shared by correlated particles. The
framework is intended to remain outside the class of local
hidden-variable models ruled out by Bell-type results; a rigorous
classification relative to those results is identified in Section 8
of the paper as open work.

The code implements a specific ansatz — it tests that ansatz, not the
abstract possibility of a depth coordinate.

## Requirements

- Python 3.9 or later
- NumPy
- SciPy

## Installation

```bash
pip install numpy scipy
```

## Usage

Run the full CHSH test and correlation-curve output:

```bash
python depth_continuum_chsh.py
```

Output includes:
- Analytical correlations at the four CHSH angle configurations
- Monte Carlo CHSH result (10,000 trials, 80% detection efficiency)
- Comparison against classical and Tsirelson bounds
- Correlation-curve table E(0, θ) vs. QM prediction −cos(θ)
- Maximum deviation from QM prediction

Programmatic use:

```python
from depth_continuum_chsh import compute_chsh, correlation_curve

# CHSH parameter via direct integration
result = compute_chsh(method='analytical')
print(f"S = {result['S']:.4f}")

# CHSH via Monte Carlo (matches the procedure in Appendix A of the paper)
result_mc = compute_chsh(method='monte_carlo')
print(f"S (MC) = {result_mc['S']:.4f}")

# Correlation curve data for plotting
thetas, e_depth, e_qm = correlation_curve(n_points=101)
```

## Figure 1

To regenerate the correlation curve shown in Figure 1 of the paper:

```python
import matplotlib.pyplot as plt
import numpy as np
from depth_continuum_chsh import correlation_curve

thetas, e_depth, e_qm = correlation_curve(n_points=201)

plt.plot(thetas / np.pi, e_qm, 'k--', label=r'$E_{QM}(\theta) = -\cos(\theta)$')
plt.plot(thetas / np.pi, e_depth, 'b-', label=r'$E_{depth}(\theta)$ (Satyalogos Transform)')
plt.fill_between(thetas / np.pi, e_qm, e_depth, alpha=0.2, label='Deviation')
plt.axvline(1/8, color='red', linestyle=':', alpha=0.5)
plt.axvline(3/8, color='red', linestyle=':', alpha=0.5)
plt.xlabel(r'$\theta / \pi$')
plt.ylabel(r'$E(0, \theta)$')
plt.title('Correlation Curve: Depth Continuum vs. Quantum Mechanics')
plt.legend()
plt.grid(alpha=0.3)
plt.savefig('bell_correlation_curve.pdf')
```

## Reproducibility

The Monte Carlo procedure uses a fixed random seed (42) for
reproducibility. Running the script should always produce the same
numerical values.

Analytical results are fully deterministic (no randomness).

## Citation

If you use this code, please cite:

> Ogle, D. *A Depth-Coordinate Proposal for Measurement, Entanglement,
> and Wave-Particle Duality.* (Manuscript, 2026).
> Code: https://github.com/dogle1/depth-continuum-chsh
> Archived: https://doi.org/10.5281/zenodo.19650508

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.19650508.svg)](https://doi.org/10.5281/zenodo.19650508)

## License

MIT License — see `LICENSE`.

## Contact

Dustin Ogle — dustin@satyalogos.org
Satyalogos Research
