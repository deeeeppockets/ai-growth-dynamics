"""Analysis 1: how fast is AI training compute growing?

Model: dC/dt = r C  =>  C(t) = C0 e^(rt)  =>  log10 C = a + b t  (b = r / ln 10)
A straight-line fit of log10(compute) against time gives the growth rate.
    growth factor per year = 10^b
    doubling time          = log10(2) / b   years

Steps
1. Fit one line to all models, and separate lines before / from 2010.
2. Scan the break year (2000-2018) to check that 2010 is a reasonable split.
3. Check the post-2010 rate on "record-setters" only (models that were the most
   compute-intensive ever when published).

Run from the repo root:  python src/analysis_growth.py
Outputs:
    results/growth_fits.csv       slope, growth factor, doubling time, R^2 per fit
    results/break_year_scan.csv   residual sum of squares per candidate break year
    figures/fig1_compute_growth.pdf
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from common import BLUE, INK, INK2, ORANGE, ROOT, load_models, save

BREAK = 2010
LABELS = ["Perceptron Mark I", "AlexNet", "GPT-3 175B (davinci)", "GPT-4 (Mar 2023)", "GPT-6 Astra"]


def line_fit(t, y):
    """Least-squares line y = a + b t. Returns a, b, R^2, RSS."""
    b, a = np.polyfit(t, y, 1)
    rss = float(np.sum((y - (a + b * t)) ** 2))
    r2 = 1 - rss / float(np.sum((y - y.mean()) ** 2))
    return a, b, r2, rss


def describe(name, s):
    a, b, r2, rss = line_fit(s.t.to_numpy(), s.log_c.to_numpy())
    return dict(fit=name, n=len(s), first_year=round(s.t.min(), 1), last_year=round(s.t.max(), 1),
                slope_log10_per_year=b, growth_factor_per_year=10 ** b,
                doubling_time_months=12 * np.log10(2) / b, r2=r2, rss=rss, intercept=a)


def record_setters(d):
    """Models that set a new all-time compute record when published."""
    return d[d.log_c >= d.log_c.cummax()]


def fig_growth(d, fits):
    fig, ax = plt.subplots(figsize=(9, 5.2))
    pre, post = d[d.t < BREAK], d[d.t >= BREAK]
    ax.scatter(pre.t, pre.log_c, s=12, color=ORANGE, alpha=0.6, lw=0, label=f"Before {BREAK} ({len(pre)} models)")
    ax.scatter(post.t, post.log_c, s=12, color=BLUE, alpha=0.45, lw=0, label=f"From {BREAK} ({len(post)} models)")
    for name, col, lo, hi in [(f"before {BREAK}", ORANGE, d.t.min(), BREAK), (f"from {BREAK}", BLUE, BREAK, d.t.max())]:
        f = fits.set_index("fit").loc[name]
        tt = np.linspace(lo, hi, 50)
        ax.plot(tt, f.intercept + f.slope_log10_per_year * tt, color=col, lw=2.4)
    for m in LABELS:
        r = d[d.Model == m]
        if len(r):
            r = r.iloc[0]
            short = m.replace(" 175B (davinci)", "").replace(" (Mar 2023)", "").replace(" Mark I", "")
            ax.plot(r.t, r.log_c, "o", ms=6, mfc="none", mec=INK, mew=1.2)
            ax.annotate(short, (r.t, r.log_c), xytext=(-6, 6), textcoords="offset points",
                        fontsize=8.5, color=INK, ha="right", fontweight="bold")
    fb = fits.set_index("fit").loc[f"before {BREAK}"]
    fa = fits.set_index("fit").loc[f"from {BREAK}"]
    ax.text(1966, 2.0, f"×{fb.growth_factor_per_year:.1f} per year\ndoubling every {fb.doubling_time_months:.0f} months",
            color=ORANGE, fontsize=9, fontweight="bold")
    ax.text(1986, 21.5, f"×{fa.growth_factor_per_year:.1f} per year\ndoubling every {fa.doubling_time_months:.1f} months",
            color=BLUE, fontsize=9, fontweight="bold")
    ax.axvline(BREAK, color=INK2, lw=0.8, ls=":")
    ax.set_yticks(range(0, 30, 3))
    ax.set_yticklabels([f"10$^{{{k}}}$" for k in range(0, 30, 3)])
    ax.set_xlabel("Publication date")
    ax.set_ylabel("Training compute (FLOP, log scale)\neach step up = 1,000× more")
    ax.set_title(f"Since {BREAK}, the compute used to train AI has grown about {fa.growth_factor_per_year:.0f}× every year", loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.text(0.01, -0.02, "Data: Epoch AI, Notable AI Models (CC BY 4.0). Straight lines on a log scale = exponential growth, dC/dt = rC.",
             fontsize=7.5, color=INK2)
    fig.tight_layout()
    save(fig, "fig1_compute_growth")


def main():
    d = load_models()
    fits = pd.DataFrame([
        describe("all models", d),
        describe(f"before {BREAK}", d[d.t < BREAK]),
        describe(f"from {BREAK}", d[d.t >= BREAK]),
        describe(f"record-setters from {BREAK}", record_setters(d)[lambda x: x.t >= BREAK]),
    ])
    scan = []
    for b in range(2000, 2019):
        rss = sum(line_fit(s.t.to_numpy(), s.log_c.to_numpy())[3] for s in (d[d.t < b], d[d.t >= b]))
        scan.append(dict(break_year=b, rss_two_lines=rss))
    scan = pd.DataFrame(scan)
    (ROOT / "results").mkdir(exist_ok=True)
    fits.round(4).to_csv(ROOT / "results/growth_fits.csv", index=False)
    scan.round(2).to_csv(ROOT / "results/break_year_scan.csv", index=False)
    fig_growth(d, fits)

    pd.set_option("display.width", 200)
    print(fits[["fit", "n", "growth_factor_per_year", "doubling_time_months", "r2", "rss"]].round(2).to_string(index=False))
    best = scan.loc[scan.rss_two_lines.idxmin()]
    at = scan.set_index("break_year").loc[BREAK, "rss_two_lines"]
    one = fits.set_index("fit").loc["all models", "rss"]
    print(f"\nBest break year {int(best.break_year)} (RSS {best.rss_two_lines:.0f}); {BREAK}: RSS {at:.0f} "
          f"({100 * (at / best.rss_two_lines - 1):.1f}% higher); one line: RSS {one:.0f} "
          f"(two lines at {BREAK} cut it by {100 * (1 - at / one):.0f}%)")


if __name__ == "__main__":
    main()
