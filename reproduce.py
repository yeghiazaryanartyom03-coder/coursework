#!/usr/bin/env python3
"""
Reproduce the finite-sample calculations for the coursework.

Requirements:
    python -m pip install -r requirements.txt

Run from this directory:
    python reproduce.py

Outputs:
    results/finite_n_table.csv
    results/normal_approximation.png
    results/error_probabilities.png
    results/monte_carlo_check.txt
    figures/fig_pmf.{pdf,png}, fig_exponent.{pdf,png}, fig_asym.{pdf,png}
    figures/fig_roc.{pdf,png}, fig_beta_alternatives.{pdf,png}, fig_payload.{pdf,png}
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.stats import binom, norm
from scipy.optimize import brentq, minimize_scalar
from matplotlib import font_manager as fm

OUT = Path("results")
OUT.mkdir(exist_ok=True)
FIG = Path("figures")
FIG.mkdir(exist_ok=True)

# Binary feature in a message: X_i = 1 when the selected feature is present.
# H0: cover-image LSB; H1: half the positions replaced by random payload bits.
P0, P1 = 0.40, 0.45
ALPHA_LIMIT = 0.05
SEED = 20261108
N_MC = 500_000


def kl_bernoulli(p, q):
    """KL divergence in bits."""
    return p * np.log2(p / q) + (1 - p) * np.log2((1 - p) / (1 - q))


def rejection_threshold(n, alpha_limit=ALPHA_LIMIT):
    """
    NP test: reject H0 when S_n > k, i.e. S_n >= t = k + 1 (t as in the text).
    Choose the smallest integer k for which P0(S_n > k) <= alpha_limit.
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

    # Pinsker + Le Cam: alpha + beta >= 1 - TV(P0^n,P1^n),
    # TV <= sqrt(KL_nats/2) = sqrt(n * D_bits * ln(2) / 2).
    pinsker_tv_upper = min(1.0, np.sqrt(n * d01 * np.log(2) / 2))
    sum_error_lower = max(0.0, 1.0 - pinsker_tv_upper)

    # CLT for the binomial lower tail, with continuity correction.
    beta_normal = float(norm.cdf((k + 0.5 - n * P1) /
                                np.sqrt(n * P1 * (1 - P1))))

    return {
        "n": n, "threshold_t": k + 1, "alpha_exact": alpha,
        "beta_exact": beta, "alpha_plus_beta": alpha + beta,
        "beta_normal_approx": beta_normal,
        "pinsker_le_cam_lower_bound_sum_error": sum_error_lower,
        "-log2(beta)/n": -np.log2(beta) / n if beta > 0 else np.nan,
    }


def chernoff_information(p, q):
    f = lambda l: np.log2(p**l * q**(1 - l) + (1 - p)**l * (1 - q)**(1 - l))
    r = minimize_scalar(f, bounds=(0, 1), method="bounded")
    return -r.fun, r.x


def setup_style():
    """Armenian font and common style for every figure."""
    fp = Path("ArmenianText.ttf")
    if fp.exists():
        fm.fontManager.addfont(str(fp))
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
    plt.rcParams.update({"mathtext.fontset": "stix", "axes.spines.top": False,
                         "axes.spines.right": False})


def make_thesis_figures():
    """Figures used in coursework.tex (Armenian labels, ArmenianText.ttf)."""
    blue, red = "#5b7fb5", "#d9826b"

    def save(name):
        plt.tight_layout()
        plt.savefig(FIG / f"{name}.pdf")
        plt.savefig(FIG / f"{name}.png", dpi=200)
        plt.close()

    # PMF of S_100 under both hypotheses and the NP threshold
    n = 100
    t = rejection_threshold(n) + 1
    j = np.arange(20, 66)
    plt.figure(figsize=(7.5, 4))
    plt.bar(j, binom.pmf(j, n, P0), width=1, color=blue, alpha=.75,
            label=r"$H_0$: Bin(100; 0,40)")
    plt.bar(j, binom.pmf(j, n, P1), width=1, color=red, alpha=.75,
            label=r"$H_1$: Bin(100; 0,45)")
    plt.axvline(t - 0.5, color="k", ls="--", lw=1)
    plt.text(t - 0.1, plt.ylim()[1] * 0.93, rf"$t_{{100}}={t}$", fontsize=11)
    plt.xlabel(r"$S_{100}$")
    plt.ylabel("հավանականություն")
    plt.legend(frameon=False)
    save("fig_pmf")

    # exponent -log2(beta)/n versus n
    grid = np.unique(np.geomspace(10, 2000, 200).astype(int))
    ex = [finite_sample_row(int(m))["-log2(beta)/n"] for m in grid]
    D01 = kl_bernoulli(P0, P1)
    plt.figure(figsize=(7.5, 4))
    plt.plot(grid, ex, color=blue, lw=1.6, label=r"$-\frac{1}{n}\log_2\beta_n$")
    plt.axhline(D01, color=red, ls="--", label=rf"$D(P_0\Vert P_1)={D01:.4f}$")
    plt.xscale("log")
    plt.xlabel(r"$n$")
    plt.legend(frameon=False)
    save("fig_exponent")

    # asymmetry of D for Bern(P0) against Bern(q)
    q = np.linspace(0.20, 0.65, 400)
    plt.figure(figsize=(7.5, 4))
    plt.plot(q, kl_bernoulli(P0, q), color=blue, label=r"$D(\mathrm{Bern}(0{,}40)\Vert\mathrm{Bern}(q))$")
    plt.plot(q, kl_bernoulli(q, P0), color=red, label=r"$D(\mathrm{Bern}(q)\Vert\mathrm{Bern}(0{,}40))$")
    plt.axvline(P1, color="k", ls=":", lw=1)
    plt.text(P1 + 0.005, 0.02, r"$q=0{,}45$", fontsize=10)
    plt.xlabel(r"$q$")
    plt.ylabel("բիթ")
    plt.legend(frameon=False)
    save("fig_asym")

    # ROC for the non-randomized likelihood-ratio test, n=1000.
    n = 1000
    thresholds = np.arange(n + 1)
    plt.figure(figsize=(7.5, 4))
    plt.plot(binom.sf(thresholds, n, P0), binom.sf(thresholds, n, P1), color=blue)
    plt.plot([0, 1], [0, 1], '--', color='gray')
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.xlabel(r'$\alpha$'); plt.ylabel(r'$1-\beta$')
    save('fig_roc')

    grid = np.unique(np.geomspace(50, 5000, 180).astype(int))
    plt.figure(figsize=(7.5, 4))
    for alt in (0.42, 0.45, 0.50):
        betas = [binom.cdf(rejection_threshold(int(n)), int(n), alt) for n in grid]
        plt.plot(grid, betas, label=rf'$p_1={alt:.2f}$')
    plt.axhline(.05, color='gray', ls='--')
    plt.xscale('log'); plt.yscale('log')
    plt.xlabel(r'$n$'); plt.ylabel(r'$\beta$'); plt.legend(frameon=False)
    save('fig_beta_alternatives')

    replacement = np.linspace(0, 1, 101)
    alt_probs = (1-replacement)*P0 + replacement*.5
    k = rejection_threshold(1000)
    plt.figure(figsize=(7.5, 4))
    plt.plot(replacement, binom.cdf(k, 1000, alt_probs), color=blue)
    plt.axvline(.5, color='gray', ls='--')
    plt.xlabel(r'$\rho$'); plt.ylabel(r'$\beta$')
    save('fig_payload')


def main():
    setup_style()
    ns = [10, 25, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000]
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
    plt.plot(grid, exact, label="Ճշգրիտ բինոմային արժեք")
    plt.plot(grid, approx, "--", label="Նորմալ մոտարկում (շարունակականության ուղղմամբ)")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Ընտրանքի ծավալ $n$")
    plt.ylabel("II տեսակի սխալ $\\beta$")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    for folder in (OUT, FIG):
        plt.savefig(folder / "normal_approximation.png", dpi=180)
    plt.close()

    # Figure 2: both errors for the exact NP threshold.
    alpha_values, beta_values = [], []
    for n in grid:
        r = finite_sample_row(int(n))
        alpha_values.append(r["alpha_exact"])
        beta_values.append(r["beta_exact"])
    plt.figure(figsize=(8.5, 5))
    plt.plot(grid, alpha_values, label="I տեսակի սխալ $\\alpha$")
    plt.plot(grid, beta_values, label="II տեսակի սխալ $\\beta$")
    plt.axhline(ALPHA_LIMIT, linestyle=":", label="$\\alpha=0.05$ սահման")
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Ընտրանքի ծավալ $n$")
    plt.ylabel("Սխալի հավանականություն")
    plt.grid(True, which="both", alpha=0.25)
    plt.legend()
    plt.tight_layout()
    for folder in (OUT, FIG):
        plt.savefig(folder / "error_probabilities.png", dpi=180)
    plt.close()

    make_thesis_figures()
    c, lam = chernoff_information(P0, P1)
    print(f"Chernoff information = {c:.5f} bits (lambda = {lam:.3f})")
    for exponent in (0.001, 0.002):
        t = brentq(lambda x: kl_bernoulli(x, P0) - exponent, P0, P1)
        print(f"Tradeoff: E_alpha={exponent:.3f}, t={t:.6f}, "
              f"E_beta={kl_bernoulli(t, P1):.6f}")

    # Exact first n meeting alpha<=.05 and beta<=.05; discreteness makes
    # the power non-monotone, so search every n rather than binary-searching.
    for n in range(1, 10001):
        row = finite_sample_row(n)
        if row['beta_exact'] <= 0.05:
            print(f"First n with both errors <= 0.05: n={n}, "
                  f"threshold={row['threshold_t']}, "
                  f"alpha={row['alpha_exact']:.8f}, beta={row['beta_exact']:.8f}")
            break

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
        f"NP threshold: reject H0 if S_n >= {k + 1}\n\n"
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
