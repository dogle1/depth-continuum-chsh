"""
depth_continuum_chsh.py

Numerical CHSH/Bell test via classical integration over the depth
coordinate, as described in:

    Ogle, D. "A Depth-Coordinate Proposal for Measurement,
    Entanglement, and Wave-Particle Duality." (Manuscript, 2026)

This code implements the Satyalogos Transform (equations 5-6 of the
paper) for the specific angle-dependent resonance ansatz:

    R(u, theta) = 1 + sin(2*pi*u + theta) * exp(-u/tau)

and computes the CHSH parameter S at the singlet-optimal angles:

    theta_A  = 0,      theta_A' = pi/4
    theta_B  = pi/8,   theta_B' = 3*pi/8

Under the parameter choice (tau=5, kappa=0.3, Delta=0.5) specified
in the paper, the code produces:

    S ~ -2.32     (violates classical bound |S| <= 2)
    |S| < 2*sqrt(2) ~ 2.828 (below Tsirelson bound)

The correlation function E(0, theta) deviates substantially from
the quantum-mechanical singlet prediction -cos(theta) at intermediate
angles; this deviation is an honest outcome of the present ansatz
and is discussed in Section 6.4 of the paper.

The code also outputs data for reproducing Figure 1 of the paper
(correlation curve vs. QM prediction).

The depth coordinate delta is proposed as a non-local structural
parameter shared by correlated particles. The framework is intended
to remain outside the class of local hidden-variable models ruled
out by Bell-type no-go results; a rigorous classification of the
framework relative to those results is identified in Section 8 of
the paper as open work.

Author:  Dustin Ogle
Contact: dustin@satyalogos.org
License: MIT (see LICENSE)
"""

import numpy as np
from scipy import integrate


# ------------------------------------------------------------------
# Framework parameters (as specified in Section 6 of the paper)
# ------------------------------------------------------------------
TAU = 5.0            # resonance decay scale
KAPPA = 0.3          # depth-attenuation constant
DELTA_SHIFT = 0.5    # entanglement depth offset (Delta in the paper)
DELTA_MAX = 20.0     # integration upper bound (exp(-kappa*delta) negligible beyond this)
PSI_0 = 1.0          # wavefunction normalization
N_TRIALS = 10000     # Monte Carlo trials per angle configuration
DETECTION_EFF = 0.80 # detector efficiency (fair-sampling model)
RNG_SEED = 42        # for reproducibility


# ------------------------------------------------------------------
# Governing ansatzes
# ------------------------------------------------------------------
def R(u, theta=0.0):
    """
    Angle-dependent Resonance Function (equation 9 in the paper).

        R(u, theta) = 1 + sin(2*pi*u + theta) * exp(-u/tau)

    This is one admissible kernel satisfying the structural
    requirements described in Section 2.2 of the paper (periodic,
    convergent, asymptotic). The functional form is not uniquely
    derived; alternative kernels may prove preferable.
    """
    return 1.0 + np.sin(2.0 * np.pi * u + theta) * np.exp(-u / TAU)


def phase_integral(delta, theta):
    """Accumulated phase along the depth axis: integral of R(u, theta) from 0 to delta."""
    result, _ = integrate.quad(R, 0, delta, args=(theta,))
    return result


def psi(delta, theta):
    """
    Depth wavefunction psi(delta, theta) (equation 4 in the paper).

        psi(delta) = psi_0 * exp(i * integral R(u,theta) du) * exp(-kappa*delta/2)

    Oscillatory phase from R combined with exponential decay.
    """
    phase = phase_integral(delta, theta)
    return PSI_0 * np.exp(1j * phase) * np.exp(-KAPPA * delta / 2.0)


def psi_entangled(delta, theta_a, theta_b):
    """
    Joint depth-entangled state (equation 8 in the paper).

        psi_AB(delta) = (1/sqrt(2)) * [psi_A(delta)*psi_B(delta+Delta)
                                       - psi_A(delta+Delta)*psi_B(delta)]

    The anti-symmetric combination represents the singlet-like
    depth-domain structure. Both particles are associated with
    overlapping support on the shared depth coordinate.
    """
    psi_a1 = psi(delta, theta_a)
    psi_b1 = psi(delta + DELTA_SHIFT, theta_b)
    psi_a2 = psi(delta + DELTA_SHIFT, theta_a)
    psi_b2 = psi(delta, theta_b)
    return (psi_a1 * psi_b1 - psi_a2 * psi_b2) / np.sqrt(2.0)


def satyalogos_transform_probability(theta_a, theta_b):
    """
    Satyalogos Transform probability (equations 5-6 in the paper).

        P(a,b | theta_A, theta_B) = |integral psi_AB(delta,...) * exp(-kappa*delta) d(delta)|^2

    Numerical integration over the depth coordinate. The exponential
    damping factor suppresses contributions from large delta.
    """
    def integrand_real(delta):
        val = psi_entangled(delta, theta_a, theta_b) * np.exp(-KAPPA * delta)
        return np.real(val)

    def integrand_imag(delta):
        val = psi_entangled(delta, theta_a, theta_b) * np.exp(-KAPPA * delta)
        return np.imag(val)

    real_part, _ = integrate.quad(integrand_real, 0, DELTA_MAX, limit=200)
    imag_part, _ = integrate.quad(integrand_imag, 0, DELTA_MAX, limit=200)

    amplitude = complex(real_part, imag_part)
    return abs(amplitude) ** 2


# ------------------------------------------------------------------
# Correlation functions
# ------------------------------------------------------------------
def analytical_correlation(theta_a, theta_b):
    """
    Direct analytical correlation E(theta_a, theta_b) via depth integration.

    E = (P_same - P_diff) / (P_same + P_diff)

    where P_same is the Satyalogos-Transform probability at (theta_A, theta_B)
    and P_diff is the probability at (theta_A, theta_B + pi) (opposite outcome).

    This is the correlation function plotted in Figure 1 of the paper.
    """
    p_same = satyalogos_transform_probability(theta_a, theta_b)
    p_diff = satyalogos_transform_probability(theta_a, theta_b + np.pi)

    p_total = p_same + p_diff
    if p_total < 1e-12:
        return 0.0

    return (p_same - p_diff) / p_total


def monte_carlo_correlation(theta_a, theta_b, n_trials=N_TRIALS,
                            detection_eff=DETECTION_EFF, seed=RNG_SEED):
    """
    Monte Carlo correlation with simulated detector inefficiency.

    For each trial:
      1. Compute P(same) from the Satyalogos Transform at (theta_a, theta_b).
      2. Sample correlated outcomes (+1, -1) per particle according to P(same).
      3. Apply fair-sampling detection inefficiency.
      4. Accumulate <a*b> over retained events.
    """
    p_same_raw = satyalogos_transform_probability(theta_a, theta_b)
    p_diff_raw = satyalogos_transform_probability(theta_a, theta_b + np.pi)

    p_total = p_same_raw + p_diff_raw
    if p_total < 1e-12:
        return 0.0
    p_same = p_same_raw / p_total

    rng = np.random.default_rng(seed)

    products = []
    for _ in range(n_trials):
        # Fair-sampling detector gate
        if rng.random() > detection_eff:
            continue

        # Correlated outcome sampling
        if rng.random() < p_same:
            # Same outcome for both particles
            outcome = 1 if rng.random() < 0.5 else -1
            a_outcome = outcome
            b_outcome = outcome
        else:
            # Opposite outcomes
            outcome = 1 if rng.random() < 0.5 else -1
            a_outcome = outcome
            b_outcome = -outcome

        products.append(a_outcome * b_outcome)

    if not products:
        return 0.0
    return float(np.mean(products))


# ------------------------------------------------------------------
# CHSH test
# ------------------------------------------------------------------
def compute_chsh(method='analytical'):
    """
    Compute the CHSH parameter S at singlet-optimal angles.

        S = E(a,b) - E(a,b') + E(a',b) + E(a',b')

    with (a, a', b, b') = (0, pi/4, pi/8, 3*pi/8).

    Parameters
    ----------
    method : str
        'analytical' uses analytical_correlation (direct integration).
        'monte_carlo' uses Monte Carlo sampling with detector inefficiency.

    Returns
    -------
    dict with keys: 'S', 'E_ab', 'E_ab_prime', 'E_a_prime_b', 'E_a_prime_b_prime'
    """
    a = 0.0
    a_prime = np.pi / 4.0
    b = np.pi / 8.0
    b_prime = 3.0 * np.pi / 8.0

    if method == 'analytical':
        corr = analytical_correlation
    elif method == 'monte_carlo':
        corr = monte_carlo_correlation
    else:
        raise ValueError(f"Unknown method: {method}")

    E_ab = corr(a, b)
    E_ab_prime = corr(a, b_prime)
    E_a_prime_b = corr(a_prime, b)
    E_a_prime_b_prime = corr(a_prime, b_prime)

    S = E_ab - E_ab_prime + E_a_prime_b + E_a_prime_b_prime

    return {
        'S': S,
        'E_ab': E_ab,
        'E_ab_prime': E_ab_prime,
        'E_a_prime_b': E_a_prime_b,
        'E_a_prime_b_prime': E_a_prime_b_prime,
        'method': method,
    }


def correlation_curve(n_points=37):
    """
    Compute E(0, theta) across theta in [0, pi] for Figure 1.

    Returns
    -------
    thetas : ndarray
    e_depth : ndarray  (framework prediction)
    e_qm : ndarray  (QM singlet prediction, -cos(theta))
    """
    thetas = np.linspace(0, np.pi, n_points)
    e_depth = np.array([analytical_correlation(0, th) for th in thetas])
    e_qm = -np.cos(thetas)
    return thetas, e_depth, e_qm


# ------------------------------------------------------------------
# Command-line entry point
# ------------------------------------------------------------------
def main():
    print("=" * 64)
    print("CHSH test via depth-coordinate integration")
    print("(Satyalogos Transform, Ogle 2026)")
    print("=" * 64)
    print()
    print("Parameters:")
    print(f"  tau   = {TAU}")
    print(f"  kappa = {KAPPA}")
    print(f"  Delta = {DELTA_SHIFT}")
    print(f"  delta_max (integration bound) = {DELTA_MAX}")
    print()

    # --- Analytical result ---
    result_a = compute_chsh(method='analytical')
    print("Analytical correlations (direct integration):")
    print(f"  E(0,   pi/8)   = {result_a['E_ab']:+.6f}")
    print(f"  E(0,   3pi/8)  = {result_a['E_ab_prime']:+.6f}")
    print(f"  E(pi/4, pi/8)  = {result_a['E_a_prime_b']:+.6f}")
    print(f"  E(pi/4, 3pi/8) = {result_a['E_a_prime_b_prime']:+.6f}")
    print(f"  S (analytical) = {result_a['S']:+.6f}")
    print()

    # --- Monte Carlo result ---
    result_mc = compute_chsh(method='monte_carlo')
    print(f"Monte Carlo result ({N_TRIALS} trials, "
          f"{int(DETECTION_EFF*100)}% detection efficiency):")
    print(f"  S (Monte Carlo) = {result_mc['S']:+.6f}")
    print()

    # --- Bound comparison ---
    S = result_a['S']
    print("Bound comparison:")
    print(f"  Classical (Bell)     : |S| <= 2.000000")
    print(f"  Quantum (Tsirelson)  : |S| <= {2*np.sqrt(2):.6f}")
    print(f"  Present ansatz       : |S|  = {abs(S):.6f}")
    print()
    if abs(S) > 2.0:
        print(f"  Violates classical bound by {abs(S) - 2.0:.4f}.")
    else:
        print(f"  Does NOT violate classical bound.")
    if abs(S) <= 2*np.sqrt(2) + 1e-6:
        print(f"  Below Tsirelson bound (gap: {2*np.sqrt(2) - abs(S):.4f}).")
    else:
        print(f"  EXCEEDS Tsirelson bound.")
    print()

    # --- Correlation curve table ---
    print("Correlation curve E(0, theta) vs. QM singlet prediction:")
    print(f"  {'theta/pi':>10s}  {'E_depth':>10s}  {'E_QM':>10s}  "
          f"{'deviation':>10s}")
    print(f"  {'-'*10}  {'-'*10}  {'-'*10}  {'-'*10}")
    for theta_frac in np.linspace(0, 1, 17):
        theta = theta_frac * np.pi
        e_depth = analytical_correlation(0, theta)
        e_qm = -np.cos(theta)
        print(f"  {theta_frac:10.4f}  {e_depth:+10.6f}  {e_qm:+10.6f}  "
              f"{e_depth - e_qm:+10.6f}")
    print()
    print("Maximum |deviation|:")
    _, e_depth, e_qm = correlation_curve(n_points=201)
    max_dev = float(np.max(np.abs(e_depth - e_qm)))
    print(f"  max |E_depth - E_QM| = {max_dev:.4f}")
    print()
    print("=" * 64)
    print("See paper Sections 6.3-6.5 for interpretation.")
    print("=" * 64)


if __name__ == "__main__":
    main()
