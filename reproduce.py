#!/usr/bin/env python3
"""
Reproduce the finite-sample calculations for the coursework.

Requirements:
    python -m pip install -r requirements.txt

Run from this directory:
    python reproduce.py

Outputs:
    results/finite_n_table.csv
    results/sample_sizes.csv, results/threshold_levels.csv, results/five_trials.csv
    results/error_exponents.csv, results/concentration.csv, results/type_thresholds.csv
    results/normal_approximation.png
    results/error_probabilities.png
    results/monte_carlo_check.txt
    figures/fig_pmf.{pdf,png}, fig_exponent.{pdf,png}, fig_asym.{pdf,png}
    figures/fig_roc.{pdf,png}, fig_beta_alternatives.{pdf,png}, fig_payload.{pdf,png}
    figures/fig_concentration.{pdf,png}, fig_levels.{pdf,png}
"""
from itertools import product
from math import comb, log2, prod
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")  # This script saves figures and runs without a window system.
import matplotlib.pyplot as plt
from scipy.stats import binom, norm
from scipy.special import rel_entr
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
    """KL in bits, including empirical types with zero or all ones."""
    return (rel_entr(p, q) + rel_entr(1 - p, 1 - q)) / np.log(2)


def rejection_threshold(n, alpha_limit=ALPHA_LIMIT):
    """
    NP test: reject H0 when S_n > k, i.e. S_n >= t = k + 1 (t as in the text).
    Choose the smallest integer k for which P0(S_n > k) <= alpha_limit.
    """
    return int(binom.ppf(1 - alpha_limit, n, P0))


def finite_sample_row(n, alt=P1, alpha_limit=ALPHA_LIMIT):
    k = rejection_threshold(n, alpha_limit)
    alpha = float(binom.sf(k, n, P0))
    beta = float(binom.cdf(k, n, alt))

    # CLT for the binomial lower tail, with continuity correction.
    beta_normal = float(norm.cdf((k + 0.5 - n * alt) /
                                np.sqrt(n * alt * (1 - alt))))

    return {
        "n": n, "threshold_t": k + 1, "alpha_exact": alpha,
        "beta_exact": beta, "alpha_plus_beta": alpha + beta,
        "beta_normal_approx": beta_normal,
        "-log2(beta)/n": -np.log2(beta) / n if beta > 0 else np.nan,
    }


def verify_five_bits():
    """Check class sizes, probabilities, KL scores and errors by enumerating strings."""
    sizes = np.zeros(6, dtype=int)
    masses = np.zeros((2, 6))
    for bits in product((0, 1), repeat=5):
        k = sum(bits)
        sizes[k] += 1
        probabilities = [prod(p if bit else 1 - p for bit in bits) for p in (P0, P1)]
        masses[:, k] += probabilities
        score = kl_bernoulli(k / 5, P0) - kl_bernoulli(k / 5, P1)
        np.testing.assert_allclose(log2(probabilities[1] / probabilities[0]) / 5, score)
        for p, probability in zip((P0, P1), probabilities):
            np.testing.assert_allclose(probability, binom.pmf(k, 5, p) / comb(5, k))

    np.testing.assert_array_equal(sizes, [1, 5, 10, 10, 5, 1])
    for mass, p in zip(masses, (P0, P1)):
        np.testing.assert_allclose(mass, binom.pmf(np.arange(6), 5, p))
    threshold = rejection_threshold(5) + 1
    np.testing.assert_allclose(masses[0, threshold:].sum(), binom.sf(threshold - 1, 5, P0))
    np.testing.assert_allclose(masses[1, :threshold].sum(), binom.cdf(threshold - 1, 5, P1))


def write_examples():
    n = 5
    successes = np.arange(n + 1)
    q = successes / n
    mass0 = binom.pmf(successes, n, P0)
    mass1 = binom.pmf(successes, n, P1)
    pd.DataFrame({
        "s": successes, "prob_H0": mass0, "prob_H1": mass1,
        "likelihood_ratio": mass1 / mass0, "q": q,
        "class_size": [comb(n, k) for k in successes],
    }).to_csv(OUT / "five_trials.csv", index=False)

    # Reproduce chapter 3 by summing whole type classes on either side of k.
    n = 1000
    counts = np.arange(n + 1)
    alpha = np.cumsum(binom.pmf(counts, n, P0)[::-1])[::-1]
    beta = np.r_[0.0, np.cumsum(binom.pmf(counts, n, P1)[:-1])]
    t = int(counts[alpha <= ALPHA_LIMIT][0])
    k = np.array([t - 1, t, 430])
    q = k / n
    d0, d1 = kl_bernoulli(q, P0), kl_bernoulli(q, P1)
    pd.DataFrame({
        "n": n, "k": k, "q": q, "D_Q_P0_bits": d0, "D_Q_P1_bits": d1,
        "log2_LR_per_bit": d0 - d1, "alpha_if_threshold_k": alpha[k],
        "beta_if_threshold_k": beta[k], "reject_at_selected_threshold": k >= t,
    }).to_csv(OUT / "type_thresholds.csv", index=False)

    levels = [dict(alpha_limit=a, **finite_sample_row(1000, alpha_limit=a))
              for a in (0.05, 0.01)]
    pd.DataFrame(levels).to_csv(OUT / "threshold_levels.csv", index=False)

    # Check every integer n. Exact power can drop when the integer threshold jumps.
    ns = np.arange(1, 10001)
    ks = binom.ppf(1 - ALPHA_LIMIT, ns, P0)
    allowed = binom.sf(ks, ns, P0) <= ALPHA_LIMIT
    rows = []
    for alt in (0.42, 0.45, 0.50):
        hits = ns[allowed & (binom.cdf(ks, ns, alt) <= 0.05)]
        if not len(hits):
            raise ValueError(f"No qualifying n up to {ns[-1]} for p1={alt}")
        rows.append(dict(p1=alt, kl_bits=kl_bernoulli(P0, alt),
                         **finite_sample_row(int(hits[0]), alt)))
    pd.DataFrame(rows).to_csv(OUT / "sample_sizes.csv", index=False)
    return rows


def setup_style():
    """Armenian font and common style for every figure."""
    fp = Path("ArmenianText.ttf")
    if fp.exists():
        fm.fontManager.addfont(str(fp))
        plt.rcParams["font.family"] = fm.FontProperties(fname=str(fp)).get_name()
    plt.rcParams.update({"mathtext.fontset": "stix", "axes.spines.top": False,
                         "axes.spines.right": False})


def make_thesis_figures(sample_sizes):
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
    j = np.arange(n + 1)
    fig, axes = plt.subplots(2, 1, figsize=(7.5, 4.3), sharex=True, sharey=True)
    for index, (ax, p, error, color, symbol) in enumerate([
        (axes[0], P0, j >= t, blue, r"\alpha"),
        (axes[1], P1, j < t, red, r"\beta"),
    ]):
        mass = binom.pmf(j, n, p)
        ax.bar(j, mass, width=0.95, color="#dee3ea")
        ax.bar(j[error], mass[error], width=0.95, color=color)
        ax.axvline(t - 0.5, color="black", ls="--", lw=1)
        ax.set_xlim(13, 70)
        ax.text(.015, .78, rf"$H_{index}: p={p:.2f}$", transform=ax.transAxes)
        ax.text(.015, .52, rf"${symbol}={mass[error].sum():.4f}$",
                color=color, transform=ax.transAxes, fontsize=12)
    axes[0].text(t + 0.6, .07, rf"$t={t}$")
    axes[1].set_xlabel(r"$S_{100}$")
    fig.supylabel("հավանականություն", fontsize=10)
    save("fig_pmf")

    # Use the actual integer threshold for each n, including all cited points.
    grid = np.unique(np.r_[np.geomspace(100, 100000, 450).astype(int), 1000, 2000, 10000])
    thresholds = binom.ppf(1 - ALPHA_LIMIT, grid, P0).astype(int) + 1
    ex = -np.log2(binom.cdf(thresholds - 1, grid, P1)) / grid
    D01 = kl_bernoulli(P0, P1)
    pd.DataFrame({"n": grid, "threshold_t": thresholds, "-log2(beta)/n": ex,
                  "D_P0_P1_bits": D01}).to_csv(OUT / "error_exponents.csv", index=False)
    plt.figure(figsize=(7.5, 4))
    plt.plot(grid, ex, color=blue, lw=1.6, label=r"$-\frac{1}{n}\log_2\beta_n$")
    plt.axhline(D01, color=red, ls="--", label=rf"$D(P_0\Vert P_1)={D01:.5f}$")
    for n in [1000, 10000, 100000]:
        value = ex[np.searchsorted(grid, n)]
        plt.scatter(n, value, color=blue)
        plt.annotate(f"{value:.5f}", (n, value), xytext=(-4, 9),
                     textcoords="offset points", ha="right")
    plt.xscale("log")
    plt.xticks([100, 1000, 10000, 100000], ["100", "1000", "10 000", "100 000"])
    plt.ylim(.003, .00785)
    plt.xlabel(r"$n$")
    plt.ylabel("բիթ / դիտարկում")
    plt.legend(frameon=False, loc="lower right")
    save("fig_exponent")

    # asymmetry of D for Bern(P0) against Bern(q)
    q = np.linspace(0.20, 0.65, 400)
    plt.figure(figsize=(7.5, 4))
    plt.plot(q, kl_bernoulli(P0, q), color=blue, label=r"$D(\mathrm{Bern}(0.40)\Vert\mathrm{Bern}(q))$")
    plt.plot(q, kl_bernoulli(q, P0), color=red, label=r"$D(\mathrm{Bern}(q)\Vert\mathrm{Bern}(0.40))$")
    plt.axvline(P1, color="k", ls=":", lw=1)
    plt.text(P1 + 0.005, 0.02, r"$q=0.45$", fontsize=10)
    plt.xlabel(r"$q$")
    plt.ylabel("բիթ")
    plt.legend(frameon=False)
    save("fig_asym")

    # Each marker is an integer threshold; the segments allow boundary randomization.
    n = 1000
    thresholds = np.arange(-1, n + 1)
    plt.figure(figsize=(7.5, 4))
    plt.plot(binom.sf(thresholds, n, P0), binom.sf(thresholds, n, P1),
             color=blue, linewidth=1, marker=".", markersize=3)
    plt.plot([0, 1], [0, 1], '--', color='gray')
    for limit in (0.01, 0.05):
        row = finite_sample_row(n, alpha_limit=limit)
        plt.scatter(row["alpha_exact"], 1 - row["beta_exact"],
                    label=rf'$t={row["threshold_t"]}$', zorder=3)
    plt.legend(frameon=False)
    plt.xlim(0, 1); plt.ylim(0, 1)
    plt.xlabel(r'$\alpha$'); plt.ylabel(r'$1-\beta$')
    save('fig_roc')

    grid = np.arange(50, 8001)
    k = binom.ppf(1 - ALPHA_LIMIT, grid, P0)
    plt.figure(figsize=(7.5, 4))
    for row in sample_sizes:
        alt, n = row["p1"], row["n"]
        line, = plt.plot(grid, binom.cdf(k, grid, alt), lw=1, label=rf'$p_1={alt:.2f}$')
        plt.scatter(n, row["beta_exact"], color=line.get_color(), zorder=4)
        plt.annotate(str(n), (n, row["beta_exact"]), xytext=(-7, -15),
                     textcoords="offset points", ha="right", color=line.get_color())
    plt.axhline(.05, color='gray', ls='--', label=r'$\beta=0.05$')
    plt.xscale('log')
    plt.yscale('log')
    plt.xlim(50, 8000)
    plt.ylim(.01, 1)
    ticks = [50, 100, 200, 500, 1000, 2000, 4000, 8000]
    plt.xticks(ticks, ticks)
    plt.xlabel(r'$n$')
    plt.ylabel(r'$\beta$')
    plt.legend(frameon=False)
    save('fig_beta_alternatives')

    replacement = np.linspace(0, 1, 101)
    alt_probs = (1-replacement)*P0 + replacement*.5
    k = rejection_threshold(1000)
    plt.figure(figsize=(7.5, 4))
    plt.plot(replacement, binom.cdf(k, 1000, alt_probs), color=blue)
    plt.axvline(.5, color='gray', ls='--')
    plt.xlabel(r'$\rho$'); plt.ylabel(r'$\beta$')
    save('fig_payload')

    # Exact masses of L_n, grouped in equal-width intervals on a common scale.
    z1, z0 = np.log2(P0 / P1), np.log2((1 - P0) / (1 - P1))
    bins = np.linspace(z1 - .002, z0 + .002, 55)
    fig, axes = plt.subplots(3, 1, figsize=(7.5, 5.2), sharex=True, sharey=True)
    concentration = []
    for ax, n in zip(axes, (10, 100, 1000)):
        s = np.arange(n + 1)
        log_ratios = z0 + (s / n) * (z1 - z0)
        weights = binom.pmf(s, n, P0)
        inside = np.abs(log_ratios - D01) <= 0.01
        concentration.append(dict(n=n, s_min=s[inside].min(), s_max=s[inside].max(),
                                  probability=weights[inside].sum()))
        ax.hist(log_ratios, bins=bins, weights=weights,
                color=blue, label=rf'$n={n}$')
        ax.axvline(D01, color=red, ls='--', label=r'$D(P_0\Vert P_1)$')
        ax.legend(frameon=False, loc='upper left', ncol=2)
    axes[1].set_ylabel('հավանականություն')
    axes[-1].set_xlabel(r'$L_n$ (բիթ)')
    save('fig_concentration')
    pd.DataFrame(concentration).to_csv(OUT / "concentration.csv", index=False)

    grid = np.unique(np.geomspace(50, 2000, 160).astype(int))
    plt.figure(figsize=(7.5, 4))
    for limit in (0.05, 0.01):
        k = binom.ppf(1 - limit, grid, P0)
        plt.plot(grid, binom.cdf(k, grid, P1), label=rf'$\alpha\leq {limit:.2f}$')
    plt.xlabel(r'$n$')
    plt.ylabel(r'$\beta_n$')
    plt.yscale('log')
    plt.legend(frameon=False)
    save('fig_levels')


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

    verify_five_bits()
    sample_sizes = write_examples()
    make_thesis_figures(sample_sizes)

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
