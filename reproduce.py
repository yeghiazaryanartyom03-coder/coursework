#!/usr/bin/env python3
"""
Reproduce the finite-sample calculations for the coursework.

Requirements:
    python -m pip install numpy scipy pandas matplotlib

Run from this directory:
    python reproduce.py

Outputs:
    results/finite_n_table.csv
    results/normal_approximation.png
    results/error_probabilities.png
    results/monte_carlo_check.txt
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom, norm

OUT = Path("results")
OUT.mkdir(exist_ok=True)

P0, P1 = 0.5, 0.6
ALPHA_LIMIT = 0.05
SEED = 20261108
N_MC = 500_000


def kl_bernoulli(p, q):
    """KL divergence in bits."""
    return p * np.log2(p / q) + (1 - p) * np.log2((1 - p) / (1 - q))


def rejection_threshold(n, alpha_limit=ALPHA_LIMIT):
    """
    NP test: reject H0 when S_n > k.
    Choose the largest integer k for which P0(S_n > k) <= alpha_limit.
    """
    candidates = np.arange(n + 1)
    tails = binom.sf(candidates, n, P0)
    valid = candidates[tails <= alpha_limit]
    return int(valid[0]) if len(valid) else n


def finite_sample_row(n):
    k = rejection_threshold(n)
    alpha = float(binom.sf(k, n, P0))
    beta = float(binom.cdf(k, n, P1))
    d01 = kl_bernoulli(P0, P1)
    d10 = kl_bernoulli(P1, P0)

    # Pinsker + Le Cam: alpha + beta >= 1 - TV(P0^n,P1^n),
    # TV <= sqrt(KL_nats/2) = sqrt(n * D_bits * ln(2) / 2).
    pinsker_tv_upper = min(1.0, np.sqrt(n * d01 * np.log(2) / 2))
    sum_error_lower = max(0.0, 1.0 - pinsker_tv_upper)

    # CLT for the binomial lower tail, with continuity correction.
    beta_normal = float(norm.cdf((k + 0.5 - n * P1) /
                                np.sqrt(n * P1 * (1 - P1))))

    return {
        "n": n, "threshold_k": k, "alpha_exact": alpha,
        "beta_exact": beta, "alpha_plus_beta": alpha + beta,
        "beta_normal_approx": beta_normal,
        "pinsker_le_cam_lower_bound_sum_error": sum_error_lower,
        "-log2(beta)/n": -np.log2(beta) / n if beta > 0 else np.nan,
    }


def main():
    ns = [10, 20, 30, 50, 75, 100, 150, 200, 300, 500, 750, 1000]
    df = pd.DataFrame([finite_sample_row(n) for n in ns])
    df.to_csv(OUT / "finite_n_table.csv", index=False, float_format="%.10g")

    # Figure 1: exact beta and normal approximation.
    grid = np.unique(np.geomspace(10, 1000, 100).astype(int))
    exact, approx = [], []
    for n in grid:
        row = finite_sample_row(int(n))
        exact.append(row["beta_exact"])
        approx.append(row["beta_normal_approx"])
    plt.figure(figsize=(8.5, 5))
    plt.plot(grid, exact, label="Exact binomial probability")
    plt.plot(grid, approx, "--", label="Normal approximation (continuity correction)")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Sample size n")
    plt.ylabel("Type-II error β")
    plt.title("Finite-sample Type-II error under H1")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "normal_approximation.png", dpi=180)
    plt.close()

    # Figure 2: both errors for the exact NP threshold.
    alpha_values, beta_values = [], []
    for n in grid:
        r = finite_sample_row(int(n))
        alpha_values.append(r["alpha_exact"])
        beta_values.append(r["beta_exact"])
    plt.figure(figsize=(8.5, 5))
    plt.plot(grid, alpha_values, label="Type-I error α")
    plt.plot(grid, beta_values, label="Type-II error β")
    plt.axhline(ALPHA_LIMIT, linestyle=":", label="α limit = 0.05")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Sample size n")
    plt.ylabel("Error probability")
    plt.title("Exact Neyman–Pearson errors")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(OUT / "error_probabilities.png", dpi=180)
    plt.close()

    # Monte Carlo validation at n=100.
    rng = np.random.default_rng(SEED)
    n = 100
    k = rejection_threshold(n)
    x0 = rng.binomial(n, P0, size=N_MC)
    x1 = rng.binomial(n, P1, size=N_MC)
    mc_alpha = np.mean(x0 > k)
    mc_beta = np.mean(x1 <= k)
    exact_alpha = binom.sf(k, n, P0)
    exact_beta = binom.cdf(k, n, P1)
    se_alpha = np.sqrt(exact_alpha * (1 - exact_alpha) / N_MC)
    se_beta = np.sqrt(exact_beta * (1 - exact_beta) / N_MC)
    report = (
        f"Seed: {SEED}\nReplications per hypothesis: {N_MC}\nn: {n}\n"
        f"NP threshold: reject H0 if S_n > {k}\n\n"
        f"alpha exact = {exact_alpha:.8f}; Monte Carlo = {mc_alpha:.8f}; "
        f"MC standard error ≈ {se_alpha:.8f}\n"
        f"beta exact  = {exact_beta:.8f}; Monte Carlo = {mc_beta:.8f}; "
        f"MC standard error ≈ {se_beta:.8f}\n"
    )
    (OUT / "monte_carlo_check.txt").write_text(report, encoding="utf-8")

    print(df.to_string(index=False))
    print("\n" + report)
    print(f"Files saved in: {OUT.resolve()}")


if __name__ == "__main__":
    main()
