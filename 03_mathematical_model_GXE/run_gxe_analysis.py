"""STEP 3 - Statistical G x E analysis of the cleaned training data.

Answers, from the data alone (no DNA, no weather yet):
  1. Overall genotype performance       -> outputs/03_gxe/hybrid_stability.csv (mean_perf)
  2. Environment effects                -> outputs/03_gxe/env_effects.csv
  3. How big G x E is vs genotype/noise -> results/03_variance_components.csv
  4-5. Consistency and stability        -> hybrid_stability.csv (ge_sd, ecovalence, FW slope)
  6. Adaptation patterns (AMMI)         -> results/03_ammi_summary.csv + biplots
Plain-English summary                   -> results/03_gxe_report.md

This is ANALYSIS of 2014-2025 data. Nothing here touches 2026 or is used for predictions yet.
When these quantities become model inputs, the functions in gxe_stats.py are re-run inside
each validation fold on training years only.

Usage:
    python 03_mathematical_model_GXE/run_gxe_analysis.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import gxe_stats as gx  # noqa: E402
from common.paths import ENV_TRIAL_INFO, OUTPUTS_DIR, PROCESSED_DIR, RESULTS_DIR, YIELD_CLEAN  # noqa: E402
from common.targets import within_env_zscore  # noqa: E402

OUT = OUTPUTS_DIR / "03_gxe"


def biplot(env_scores: pd.DataFrame, hyb_scores: pd.DataFrame, year: int, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(hyb_scores.IPCA1, hyb_scores.IPCA2, c=hyb_scores.G, cmap="viridis", s=8, alpha=0.6)
    fig.colorbar(sc, label="hybrid average (z)")
    for env, (x, y) in env_scores[["IPCA1", "IPCA2"]].iterrows():
        ax.annotate("", (x, y), (0, 0), arrowprops=dict(arrowstyle="->", color="crimson", lw=0.8))
        ax.text(x, y, env.split("_")[0], fontsize=7, color="crimson")
    pts = pd.concat([env_scores[["IPCA1", "IPCA2"]], hyb_scores[["IPCA1", "IPCA2"]]])
    pad = 0.1 * (pts.abs().max().max() + 1e-9)
    ax.set_xlim(pts.IPCA1.min() - pad, pts.IPCA1.max() + pad)
    ax.set_ylim(pts.IPCA2.min() - pad, pts.IPCA2.max() + pad)
    ax.axhline(0, color="grey", lw=0.5)
    ax.axvline(0, color="grey", lw=0.5)
    ax.set(title=f"AMMI biplot {year}: fields pointing the same way rank hybrids alike",
           xlabel="G x E axis 1", ylabel="G x E axis 2")
    fig.savefig(path, dpi=120, bbox_inches="tight")
    plt.close(fig)


def load_with_target() -> pd.DataFrame:
    """yield_clean (step 2a) + the within-Env z target. z only uses the Env's own yields."""
    df = pd.read_parquet(PROCESSED_DIR / YIELD_CLEAN)
    df["Year"] = df["Year"].astype(int)
    z, keep = within_env_zscore(df)
    df["z"] = z
    df["env_sd"] = df.groupby("Env")["Yield_Mg_ha"].transform("std")
    return df[keep].copy()


def main() -> None:
    df = load_with_target()
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    # 3. Variance components, per year and pooled
    vc = [{"year": y, **gx.variance_components(d)} for y, d in df.groupby("Year")]
    vc.append({"year": "all", **gx.variance_components(df)})
    vc = pd.DataFrame(vc)
    vc.round(4).to_csv(RESULTS_DIR / "03_variance_components.csv", index=False)
    print("Variance components (z scale):")
    print(vc[["year", "envs", "hybrids", "fill", "share_G", "share_GE", "share_noise",
              "ceiling_G", "ceiling_G_GE"]].round(3).to_string(index=False))

    # 1, 4, 5. Hybrid performance and stability
    st = gx.hybrid_stability(df)
    st.round(4).to_csv(OUT / "hybrid_stability.csv")
    print(f"\nHybrid stability table: {len(st):,} hybrids -> {OUT / 'hybrid_stability.csv'}")

    # 2. Environment effects
    env = pd.read_parquet(PROCESSED_DIR / ENV_TRIAL_INFO).set_index("Env").join(gx.env_effects(df).drop(columns="n_hybrids"))
    env.to_csv(OUT / "env_effects.csv", float_format="%.4f")

    # 6. AMMI per year
    rows = []
    for y, d in df.groupby("Year"):
        summary, env_s, hyb_s = gx.ammi_year(d)
        rows.append({"year": y, **summary})
        env_s.round(4).to_csv(OUT / f"ammi_env_scores_{y}.csv")
        biplot(env_s, hyb_s, y, OUT / f"ammi_biplot_{y}.png")
    am = pd.DataFrame(rows)
    am.round(4).to_csv(RESULTS_DIR / "03_ammi_summary.csv", index=False)
    print("\nAMMI per year:")
    print(am.round(3).to_string(index=False))

    write_report(vc, st, env, am)
    print(f"\nReport -> {RESULTS_DIR / '03_gxe_report.md'}")


def write_report(vc: pd.DataFrame, st: pd.DataFrame, env: pd.DataFrame, am: pd.DataFrame) -> None:
    pooled = vc[vc.year == "all"].iloc[0]
    yearly = vc[vc.year != "all"]
    best_k = max((1, 2, 3), key=lambda k: am[f"holdout_r_{k}"].mean())
    stable_top = st[(st.n_envs >= 10)].nsmallest(1, "rank_lam0")
    worst_env = env.dropna(subset=["representativeness"]).nsmallest(5, "representativeness")
    lines = [
        "# Step 3 - G x E analysis report",
        "",
        "Generated by `03_mathematical_model_GXE/run_gxe_analysis.py` from 2014-2025 training data.",
        "All numbers are on the within-field z scale (what the competition scores).",
        "",
        "## How big is G x E?",
        "",
        "| | Genotype (G) | G x E | Plot noise |",
        "|---|---|---|---|",
        f"| Share of within-field variance, per-year median | {yearly.share_G.median():.0%} "
        f"| {yearly.share_GE.median():.0%} | {yearly.share_noise.median():.0%} |",
        f"| All years pooled | {pooled.share_G:.0%} | {pooled.share_GE:.0%} | {pooled.share_noise:.0%} |",
        "",
        f"- Best possible within-field r for a perfect **genotype-only** model: "
        f"~{yearly.ceiling_G.median():.2f} (per-year median).",
        f"- Best possible if G x E were also predicted perfectly: ~{yearly.ceiling_G_GE.median():.2f}.",
        "- The gap between the two is the most G x E modelling could add. Real models recover only part of it.",
        "",
        "## Is G x E a learnable pattern or noise? (AMMI, per year)",
        "",
        f"- Held-out G x E cells predicted from a rank-{best_k} AMMI pattern: mean r = "
        f"{am[f'holdout_r_{best_k}'].mean():.3f} across years "
        f"(range {am[f'holdout_r_{best_k}'].min():.3f} to {am[f'holdout_r_{best_k}'].max():.3f}).",
        f"- Rank-{best_k} pattern explains {am[f'insample_{best_k}'].mean():.0%} of G x E in-sample vs "
        f"{am[f'permuted_{best_k}'].mean():.0%} on shuffled (pure noise) data.",
        "- This test uses hybrids and fields that are both in the data. In 2026 both are mostly new, so",
        "  the pattern must be predicted from DNA (hybrid side) and weather/soil (field side).",
        "",
        "## Fields that rank hybrids most unlike the rest (lowest representativeness)",
        "",
        "| Env | representativeness | hybrids |",
        "|---|---|---|",
        *[f"| {e} | {r.representativeness:.2f} | {int(r.env_n_hybrids)} |" for e, r in worst_env.iterrows()],
        "",
        "## Hybrid stability table",
        "",
        f"`outputs/03_gxe/hybrid_stability.csv`: {len(st):,} hybrids with performance (shrunk), its",
        "uncertainty, G x E spread, ecovalence, Finlay-Wilkinson slope, stability scores",
        "S = mean_perf - lambda x ge_sd for lambda = 0, 0.5, 1, and a plain-English profile.",
    ]
    if len(stable_top):
        h = stable_top.index[0]
        r = stable_top.iloc[0]
        lines += ["", f"Example: top hybrid with >= 10 fields is **{h}** ({int(r.n_envs)} fields): {r.profile}."]
    (RESULTS_DIR / "03_gxe_report.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
