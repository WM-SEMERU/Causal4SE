"""CausalSE re-analysis of the prompt-engineering case study.

Reproduces every number that the CausalSE paper (JSEP submission) adds to the
original analysis of notebook 02:

  * Table 2  - snippet attributes as median [IQR], min, max
  * Table 4  - prompt (i_*) and generated-code (e_*) features per template
  * Stage 1  - balance check: the template is independent of snippet attributes
  * Stage 3  - paired total effects with 95% bootstrap CIs, effect sizes,
               paired vs. unpaired standard errors, and conditional effects by
               complexity (median split)
  * Stage 4  - placebo (within-snippet label swap) and random half-sample refutations
  * Sec. 7.3 - snippets needed for 80% power, paired vs. unpaired design

Data: the `semeru/causal-se` dataset (treatments.parquet), the same input that
notebook 02 uses. The outcome is the Levenshtein distance `y_po_lev`, min-max
normalized over the whole dataset exactly as in notebook 02.

Usage:
    python 03_causalse_reanalysis.py [--cache-dir ../../datax] [--parquet treatments.parquet]
"""
import argparse
import math

import numpy as np
import pandas as pd
from datasets import load_dataset

SEED = 20261111
N_BOOT = 10_000
N_REFUTE = 2_000
ARMS = ["T1", "T2"]  # each compared with the control template T0
TABLE2_FEATURES = [  # in the row order of Table 2
    "d_n_whitespaces", "d_vocab_size", "w_n_whitespaces", "w_vocab_size", "w_n_words",
    "w_n_ast_nodes", "w_ast_levels", "w_n_identifiers", "w_n_ast_errors",
    "w_complexity", "w_nloc", "w_token_counts",
]
TABLE4_FEATURES = ["i_n_whitespaces", "i_n_words", "i_vocab_size",
                   "e_n_whitespaces", "e_n_words", "e_vocab_size"]


def load(cache_dir, parquet=None):
    if parquet:  # local copy of semeru/causal-se treatments.parquet, for offline use
        df = pd.read_parquet(parquet)
    else:
        ds = load_dataset("semeru/causal-se", data_files="treatments.parquet",
                          cache_dir=cache_dir, revision="main")
        ds.set_format(type="pandas")
        df = ds["train"][:]
    y = df["y_po_lev"]
    df["y_norm"] = (y - y.min()) / (y.max() - y.min())
    # docstring features are nested in the `documentation` field
    for k in ["n_whitespaces", "vocab_size"]:
        df["d_" + k] = df["documentation"].map(lambda d: d.get(k) if isinstance(d, dict) else np.nan)
    return df


def med_iqr(s):
    s = pd.to_numeric(s, errors="coerce").dropna()
    q1, q2, q3 = s.quantile([0.25, 0.5, 0.75])
    return f"{q2:g} [{q1:g}, {q3:g}]  min={s.min():g}  max={s.max():g}"


def boot_ci(d, rng, n=N_BOOT):
    idx = rng.integers(0, len(d), (n, len(d)))
    means = d[idx].mean(axis=1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--cache-dir", default="../../datax", help="Hugging Face datasets cache")
    ap.add_argument("--parquet", help="local copy of semeru/causal-se treatments.parquet (skips the download)")
    args = ap.parse_args()
    rng = np.random.default_rng(SEED)

    df = load(args.cache_dir, args.parquet)
    ctrl = df[df.treatment == "control"]
    print(f"rows={len(df)}  snippets per arm={df.groupby('treatment')['id'].nunique().to_dict()}")

    print("\n== Table 2: snippet attributes, median [IQR] (one row per snippet)")
    for c in TABLE2_FEATURES:
        print(f"  {c:16s} {med_iqr(ctrl[c])}")

    print("\n== Table 4: prompt and generated-code features per template, median [IQR]")
    for t in ["control"] + ARMS:
        for c in TABLE4_FEATURES:
            print(f"  {t:7s} {c:16s} {med_iqr(df[df.treatment == t][c])}")

    print("\n== Stage 1: balance check (identical means across arms => template independent of W)")
    print(df.groupby("treatment")[["w_complexity", "w_nloc", "w_token_counts"]].mean().round(3).to_string())

    wide = df.pivot_table(index="id", columns="treatment", values=["y_norm", "y_po_lev"], aggfunc="first")
    cx = ctrl.set_index("id")["w_complexity"].reindex(wide.index)
    cx_med = cx.median()
    base = wide[("y_norm", "control")].mean()

    print("\n== Stage 3: paired total effects on normalized Levenshtein distance (vs. control)")
    diffs = {}
    for t in ARMS:
        d = (wide[("y_norm", t)] - wide[("y_norm", "control")]).to_numpy(float)
        raw = (wide[("y_po_lev", t)] - wide[("y_po_lev", "control")]).to_numpy(float)
        diffs[t] = d
        m, lo, hi = boot_ci(d, rng)
        se_paired = d.std(ddof=1) / math.sqrt(len(d))
        se_unpaired = math.sqrt(wide[("y_norm", t)].var(ddof=1) / len(d)
                                + wide[("y_norm", "control")].var(ddof=1) / len(d))
        print(f"  {t}: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  relative={m / base:+.1%}  "
              f"median raw diff={np.median(raw):+.0f} chars  SE paired={se_paired:.4f} unpaired={se_unpaired:.4f}")
        for label, mask in [("low", cx <= cx_med), ("high", cx > cx_med)]:
            m, lo, hi = boot_ci(d[mask.to_numpy()], rng)
            print(f"      CATE {label:4s} complexity (split at median {cx_med:g}): {m:+.4f}  [{lo:+.4f}, {hi:+.4f}]")
        # effect modification: CI for the difference between the two CATEs
        # (own generator, so the numbers printed elsewhere do not change)
        rng_mod = np.random.default_rng(SEED + 1)
        d_lo, d_hi = d[(cx <= cx_med).to_numpy()], d[(cx > cx_med).to_numpy()]
        bd = (rng_mod.choice(d_lo, (N_BOOT, len(d_lo))).mean(axis=1)
              - rng_mod.choice(d_hi, (N_BOOT, len(d_hi))).mean(axis=1))
        print(f"      CATE difference low - high: {d_lo.mean() - d_hi.mean():+.4f}  "
              f"[{np.percentile(bd, 2.5):+.4f}, {np.percentile(bd, 97.5):+.4f}]")

    print("\n== Stage 4: refutations of the paired estimates")
    for t, d in diffs.items():
        placebo = np.array([(d * rng.choice([-1, 1], len(d))).mean() for _ in range(N_REFUTE)])
        p = (np.sum(np.abs(placebo) >= abs(d.mean())) + 1) / (N_REFUTE + 1)
        halves = np.array([d[rng.choice(len(d), len(d) // 2, replace=False)].mean() for _ in range(N_REFUTE)])
        print(f"  {t}: placebo mean={placebo.mean():+.5f}  95% range [{np.percentile(placebo, 2.5):+.4f}, "
              f"{np.percentile(placebo, 97.5):+.4f}]  permutation p={p:.4f}")
        print(f"      half-sample estimates 95% range [{np.percentile(halves, 2.5):+.4f}, {np.percentile(halves, 97.5):+.4f}]")

    print("\n== Sec. 7.3: snippets needed for 80% power at alpha = 0.05 (two-sided)")
    z = 1.959964 + 0.841621
    for t, d in diffs.items():
        delta, sd = abs(d.mean()), d.std(ddof=1)
        sp = math.sqrt((wide[("y_norm", t)].var(ddof=1) + wide[("y_norm", "control")].var(ddof=1)) / 2)
        n_paired = math.ceil((z * sd / delta) ** 2)
        n_unpaired = math.ceil(2 * (z * sp / delta) ** 2)
        print(f"  {t}: paired={n_paired} snippets; unpaired={n_unpaired} per arm ({2 * n_unpaired} total)")


if __name__ == "__main__":
    main()
