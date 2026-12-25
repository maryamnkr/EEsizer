"""Regenerate every table and figure of the Deliverable 3 report from the raw result files.

Usage (Colab or any Python 3 with pandas, numpy, scipy, matplotlib):
    python make_results.py --logs /content/drive/MyDrive/EEsizer_logs --out results

Inputs (all written by the experiment notebooks):
    <logs>/d3/attempts_d3.csv                 one row per agent run (free Flash-Lite models)
    <logs>/d3/iterations_<batch>.csv          one row per iteration of every agent run
    <logs>/d3/baselines_d3.csv                Bayesian optimisation and random search runs
    <logs>/attempts_summary_paid.csv          reproduction runs, Gemini 3.6 Flash (optional)
    <logs>/attempts_summary_novelty.csv       novelty v1 runs, Gemini 3.6 Flash (optional)

Outputs in <out>/:
    table1_main_results.csv / .tex      success rate, iterations, calls, tokens, cost, time per method
    table2_significance.csv / .tex      Fisher exact test (success) and Mann-Whitney U (iterations) vs baseline
    table3_failures.csv / .tex          why each failed run failed (which check was still failing)
    fig1_success_rate.pdf / .png        success rate with 95% Wilson intervals
    fig2_iterations.pdf / .png          iterations to success, one dot per run
    fig3_gain_trajectories.pdf / .png   gain over iterations, median and individual runs
    fig4_cost.pdf / .png                LLM calls and estimated cost per successful design
    fig5_model_size.pdf / .png          success rate of the same method with a larger and a smaller model
    table4_diagnostics.csv / .tex       failure categories and search-stability measures per condition
    table5_cost_per_success.csv / .tex  LLM calls, tokens, estimated cost and time per successful design
    run_diagnostics.csv                 the per-run measures behind table 4
"""
import re
import argparse, glob, os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7.5, "axes.titlesize": 8.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42})
from scipy.stats import fisher_exact, mannwhitneyu

METHOD = {
    ("flag", "authors"): "EEsizer (authors' feedback)",
    ("flag", "neutral"): "EEsizer, neutral prompts",
    ("op_direction", "authors"): "OP feedback v1 (direction)",
    ("op_window", "authors"): "OP feedback v2 (target window)",
    "bayes_opt": "Bayesian optimisation",
    "random_search": "Random search",
}
ORDER = ["EEsizer (authors' feedback)", "EEsizer, neutral prompts", "OP feedback v1 (direction)",
         "OP feedback v2 (target window)", "Bayesian optimisation", "Random search"]
COLOR = {"EEsizer (authors' feedback)": "#1F4E79", "EEsizer, neutral prompts": "#6B8EB5",
         "OP feedback v1 (direction)": "#C9842B", "OP feedback v2 (target window)": "#B4500E",
         "Bayesian optimisation": "#5A7D5A", "Random search": "#9A9A9A"}
CIRCUIT = {"rload": "R-load amplifier", "ota": "5T-OTA"}
MODEL_SHORT = {"gemini-3.5-flash-lite": "3.5 Flash-Lite", "gemini-3.1-flash-lite": "3.1 Flash-Lite", "gemini-3.6-flash": "3.6 Flash"}
MAX_ITER = 20


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def load(logs):
    d3 = os.path.join(logs, "d3")
    runs = pd.read_csv(os.path.join(d3, "attempts_d3.csv"))
    runs["method"] = [METHOD[(f, p)] for f, p in zip(runs["feedback"], runs["prompts"])]
    runs["source"] = "free"
    # earlier paid runs (Gemini 3.6 Flash) on the R-load amplifier
    extra = []
    for fname, method in [("attempts_summary_paid.csv", "EEsizer (authors' feedback)"),
                          ("attempts_summary_novelty.csv", "OP feedback v1 (direction)")]:
        p = os.path.join(logs, fname)
        if os.path.exists(p):
            e = pd.read_csv(p)
            e = e.assign(circuit="rload", model="gemini-3.6-flash", method=method, source="paid",
                         wall_time_s=np.nan, tokens_in=np.nan, tokens_out=np.nan,
                         cost_if_paid_usd=e.get("cost_usd_estimate", np.nan))
            extra.append(e)
    if extra:
        runs = pd.concat([runs] + extra, ignore_index=True)
    runs["converged"] = runs["converged"].astype(str).str.lower().eq("true")
    its = []
    for f in glob.glob(os.path.join(d3, "iterations_*.csv")):
        it = pd.read_csv(f)
        its.append(it)
    iters = pd.concat(its, ignore_index=True) if its else pd.DataFrame()
    bl_path = os.path.join(d3, "baselines_d3.csv")
    bl = pd.read_csv(bl_path) if os.path.exists(bl_path) else pd.DataFrame()
    if len(bl):
        bl["converged"] = bl["converged"].astype(str).str.lower().eq("true")
        bl["method_name"] = bl["method"].map(METHOD)
    return runs, iters, bl


def table1(runs, bl):
    rows = []
    for (circ, model, method), g in runs.groupby(["circuit", "model", "method"]):
        ok = g[g["converged"]]
        lo, hi = wilson(len(ok), len(g))
        rows.append({"circuit": CIRCUIT[circ], "model": model, "method": method, "runs": len(g),
                     "success": f"{len(ok)}/{len(g)}", "success_rate": len(ok) / len(g),
                     "success_ci95": f"[{lo:.2f}, {hi:.2f}]",
                     "iterations_mean": ok["iterations"].mean(), "iterations_std": ok["iterations"].std(ddof=1),
                     "llm_calls_mean": g["llm_calls"].mean(), "llm_calls_std": g["llm_calls"].std(ddof=1),
                     "tokens_per_run": (g["tokens_in"] + g["tokens_out"]).mean(),
                     "cost_if_paid_usd_per_run": g["cost_if_paid_usd"].mean(),
                     "minutes_per_run": g["wall_time_s"].mean() / 60})
    for (circ, method), g in (bl.groupby(["circuit", "method_name"]) if len(bl) else []):
        ok = g[g["converged"]]
        lo, hi = wilson(len(ok), len(g))
        rows.append({"circuit": CIRCUIT[circ], "model": "none", "method": method, "runs": len(g),
                     "success": f"{len(ok)}/{len(g)}", "success_rate": len(ok) / len(g),
                     "success_ci95": f"[{lo:.2f}, {hi:.2f}]",
                     "iterations_mean": ok["simulations_to_success"].mean(),
                     "iterations_std": ok["simulations_to_success"].std(ddof=1),
                     "llm_calls_mean": 0, "llm_calls_std": 0, "tokens_per_run": 0,
                     "cost_if_paid_usd_per_run": 0, "minutes_per_run": g["wall_time_s"].mean() / 60})
    t = pd.DataFrame(rows)
    t["order"] = t["method"].map({m: i for i, m in enumerate(ORDER)})
    return t.sort_values(["circuit", "model", "order"]).drop(columns="order")


def table2(runs):
    rows = []
    for (circ, model), g in runs.groupby(["circuit", "model"]):
        base = g[g["method"] == "EEsizer (authors' feedback)"]
        if base.empty:
            continue
        for method, h in g.groupby("method"):
            if method == "EEsizer (authors' feedback)":
                continue
            k1, n1, k2, n2 = int(base["converged"].sum()), len(base), int(h["converged"].sum()), len(h)
            _, p_f = fisher_exact([[k1, n1 - k1], [k2, n2 - k2]])
            a, b = base.loc[base["converged"], "iterations"], h.loc[h["converged"], "iterations"]
            p_u = mannwhitneyu(a, b, alternative="two-sided").pvalue if len(a) > 1 and len(b) > 1 else np.nan
            rows.append({"circuit": CIRCUIT[circ], "model": model, "method": method,
                         "success_vs_baseline": f"{k2}/{n2} vs {k1}/{n1}", "fisher_p": p_f,
                         "iterations_vs_baseline": f"{b.mean():.1f} vs {a.mean():.1f}", "mannwhitney_p": p_u})
    return pd.DataFrame(rows)


def table3(runs, iters):
    rows = []
    failed = runs[(~runs["converged"]) & (runs["source"] == "free")]
    for _, r in failed.iterrows():
        it = iters[(iters["batch"] == r["batch"]) & (iters["attempt"] == r["attempt"])]
        if it.empty:
            continue
        last = it.sort_values("iteration").iloc[-1]
        reasons = [name for name, col in [("gain", "gain_pass"), ("bandwidth", "bandwidth_pass"),
                                          ("phase margin", "phase_margin_pass"),
                                          ("operating point", "operating_point_pass")]
                   if str(last[col]).lower() != "true"]
        best_gain = pd.to_numeric(it["gain_dB"], errors="coerce").max()
        rows.append({"circuit": CIRCUIT[r["circuit"]], "method": r["method"], "attempt": r["attempt"],
                     "still_failing_at_end": ", ".join(reasons) or "none", "final_gain_dB": last["gain_dB"],
                     "best_gain_dB": best_gain, "simulation_failures": r["simulation_failures"]})
    return pd.DataFrame(rows)


def save_table(t, out, name, cols_fmt=None):
    t.to_csv(os.path.join(out, f"{name}.csv"), index=False)
    with open(os.path.join(out, f"{name}.tex"), "w") as f:
        f.write(t.to_latex(index=False, float_format=lambda x: f"{x:.2f}", na_rep="--"))


def fig1(t, out):
    t = t[t["model"].isin(["gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "none"])]
    circs = [c for c in ["R-load amplifier", "5T-OTA"] if c in set(t["circuit"])]
    fig, axes = plt.subplots(1, len(circs), figsize=(3.6 * len(circs), 3.1), squeeze=False)
    for ax, c in zip(axes[0], circs):
        g = t[t["circuit"] == c]
        x = np.arange(len(g))
        lo = [float(s.strip("[]").split(",")[0]) for s in g["success_ci95"]]
        hi = [float(s.strip("[]").split(",")[1]) for s in g["success_ci95"]]
        y = g["success_rate"].values
        ax.bar(x, y, color=[COLOR[m] for m in g["method"]])
        ax.errorbar(x, y, yerr=[y - np.array(lo), np.array(hi) - y], fmt="none", ecolor="black", capsize=4)
        for xi, h, s in zip(x, hi, g["success"]):
            ax.text(xi, h + 0.03, s, ha="center", fontsize=6.5)
        ax.set_xticks(x); ax.set_xticklabels(g["method"], rotation=30, ha="right", fontsize=6.5)
        ax.set_ylim(0, 1.18); ax.set_ylabel("Success rate (higher is better)"); ax.set_title(c)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig1_success_rate.{ext}"), dpi=200)


def fig2(runs, bl, out):
    free = runs[runs["source"] == "free"]
    circs = [c for c in ["rload", "ota"] if c in set(free["circuit"])]
    fig, axes = plt.subplots(1, len(circs), figsize=(3.6 * len(circs), 3.1), squeeze=False)
    rng = np.random.default_rng(0)
    for ax, c in zip(axes[0], circs):
        methods = [m for m in ORDER if m in set(free[free["circuit"] == c]["method"])
                   or (len(bl) and m in set(bl[bl["circuit"] == c]["method_name"]))]
        for i, m in enumerate(methods):
            if m in ("Bayesian optimisation", "Random search"):
                g = bl[(bl["circuit"] == c) & (bl["method_name"] == m)]
                vals, okm = g["simulations_to_success"].fillna(MAX_ITER + 1), g["converged"]
            else:
                g = free[(free["circuit"] == c) & (free["method"] == m)]
                vals, okm = np.where(g["converged"], g["iterations"], MAX_ITER + 1), g["converged"]
            vals = np.asarray(vals, float); okm = np.asarray(okm, bool)
            jitter = rng.uniform(-0.15, 0.15, len(vals))
            ax.scatter(i + jitter[okm], vals[okm], color=COLOR[m], s=28, zorder=3)
            ax.scatter(i + jitter[~okm], vals[~okm], color=COLOR[m], marker="x", s=40, zorder=3)
            if okm.any():
                ax.hlines(np.mean(vals[okm]), i - 0.3, i + 0.3, color="black", lw=1.5)
        ax.axhline(MAX_ITER + 0.5, color="grey", ls=":", lw=1)
        ax.set_xticks(range(len(methods))); ax.set_xticklabels(methods, rotation=30, ha="right", fontsize=6.5)
        ax.set_ylabel("Iterations or simulations to success\n(lower is better; \u00d7 = failed)")
        ax.set_title(CIRCUIT[c])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig2_iterations.{ext}"), dpi=200)


def fig3(runs, iters, out):
    free = runs[runs["source"] == "free"]
    circs = [c for c in ["rload", "ota"] if c in set(free["circuit"])]
    fig, axes = plt.subplots(1, len(circs), figsize=(3.6 * len(circs), 2.7), squeeze=False)
    target = {"rload": 20.0, "ota": 40.0}
    for ax, c in zip(axes[0], circs):
        for m in [m for m in ORDER if m in set(free[free["circuit"] == c]["method"])]:
            batches = free[(free["circuit"] == c) & (free["method"] == m)]["batch"].unique()
            it = iters[iters["batch"].isin(batches)].copy()
            it["gain_dB"] = pd.to_numeric(it["gain_dB"], errors="coerce")
            for _, g in it.groupby("attempt"):
                ax.plot(g["iteration"], g["gain_dB"], color=COLOR[m], alpha=0.18, lw=0.8)
            med = it.groupby("iteration")["gain_dB"].median()
            ax.plot(med.index, med.values, color=COLOR[m], lw=2.2, label=m)
        ax.axhspan(target[c] * (1 - 0.05), target[c] * 1.6, color="#DCE1F0", zorder=0, label="target range")
        ax.set_xlabel("Iteration"); ax.set_ylabel("Low-frequency gain (dB)"); ax.set_title(CIRCUIT[c])
        ax.set_xlim(0, MAX_ITER); ax.set_xticks(range(0, MAX_ITER + 1, 2)); ax.legend(fontsize=5.5, loc="lower right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig3_gain_trajectories.{ext}"), dpi=200)


def fig4(runs, out):
    """LLM calls and estimated cost per successful design (total over all runs / number of successes)."""
    free = runs[runs["source"] == "free"]
    rows = []
    for (c, m), g in free.groupby(["circuit", "method"]):
        k = int(g["converged"].sum())
        rows.append((CIRCUIT[c], m, g["llm_calls"].sum() / k if k else np.nan,
                     g["cost_if_paid_usd"].sum() / k if k else np.nan, k, len(g)))
    d = pd.DataFrame(rows, columns=["circuit", "method", "calls", "cost", "k", "n"])
    d["order"] = d["method"].map({m: i for i, m in enumerate(ORDER)})
    d = d.sort_values(["circuit", "order"], ascending=[False, True])
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1, 0.75]})
    for ax, col, lab in [(axes[0], "calls", "LLM calls per successful design\n(lower is better)"),
                         (axes[1], "cost", "Estimated cost per successful design,\nUSD (lower is better)")]:
        y = np.arange(len(d))[::-1]
        ax.barh(y, d[col], color=[COLOR[m] for m in d["method"]])
        for yi, v, k, n in zip(y, d[col], d["k"], d["n"]):
            ax.text(v * 1.01, yi, f"{v:.0f}" if col == "calls" else f"${v:.2f}", va="center", fontsize=6)
        ax.set_yticks(y)
        ax.set_yticklabels([f"{m} [{c}, {k}/{n}]" for m, c, k, n in zip(d["method"], d["circuit"], d["k"], d["n"])],
                           fontsize=6)
        ax.set_xlabel(lab, fontsize=7)
        ax.set_xlim(0, d[col].max() * 1.18)
    axes[1].set_yticklabels([])
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig4_cost.{ext}"), dpi=200)


def fig5(runs, out):
    """Same circuit (R-load), same two feedback modes, two model sizes."""
    r = runs[(runs["circuit"] == "rload") & runs["method"].isin(["EEsizer (authors' feedback)", "OP feedback v1 (direction)"])]
    models = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
    methods = ["EEsizer (authors' feedback)", "OP feedback v1 (direction)"]
    fig, ax = plt.subplots(figsize=(3.5, 2.5))
    w = 0.36
    for j, m in enumerate(methods):
        for i, mod in enumerate(models):
            g = r[(r["model"] == mod) & (r["method"] == m)]
            if g.empty:
                continue
            k, n = int(g["converged"].sum()), len(g)
            lo, hi = wilson(k, n)
            x = i + (j - 0.5) * w
            ax.bar(x, k / n, w, color=COLOR[m], label=m if i == 0 else None)
            ax.errorbar(x, k / n, yerr=[[k / n - lo], [hi - k / n]], fmt="none", ecolor="black", capsize=3)
            ax.text(x, hi + 0.03, f"{k}/{n}", ha="center", fontsize=6.5)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels(["Gemini 3.6 Flash (larger)", "Gemini 3.5 Flash-Lite (smaller)"], fontsize=7)
    ax.set_ylabel("Success rate (higher is better)", fontsize=7); ax.set_ylim(0, 1.25)
    ax.legend(fontsize=6, loc="upper right")
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(out, f"fig5_model_size.{ext}"), dpi=200)


def _num(net, pat):
    m = re.search(pat, str(net), re.I)
    return float(m.group(1)) if m else np.nan


def diagnostics(runs, iters):
    """Per-run search-stability measures and a failure category for every free-model run."""
    free = runs[runs["source"] == "free"].set_index(["batch", "attempt"])
    rows = []
    for (b, at), g in iters.groupby(["batch", "attempt"]):
        if (b, at) not in free.index:
            continue
        r = free.loc[(b, at)]
        g = g.sort_values("iteration")
        g1 = g[g["iteration"] > 0]
        tf = lambda col: g1[col].astype(str).str.lower().eq("true")
        gain = pd.to_numeric(g1["gain_dB"], errors="coerce")
        vin = g["netlist"].apply(lambda s: _num(s, r"Vin in 0 DC\s*([\d.]+)")).dropna().values
        d = np.sign(np.diff(vin)); d = d[d != 0]
        gain_ok_op_fail = int((tf("gain_pass") & ~tf("operating_point_pass")).sum())
        if r["converged"]:
            cat = "success"
        elif gain_ok_op_fail > 0:
            cat = "gain met, OP check failed"
        elif gain.max() >= 15:
            cat = "near miss (gain plateau)"
        else:
            cat = "far from target"
        rows.append({"circuit": CIRCUIT[r["circuit"]], "method": r["method"], "attempt": at,
                     "converged": bool(r["converged"]), "category": cat,
                     "op_fail_fraction": float((~tf("operating_point_pass")).mean()),
                     "gain_met_op_failed_iters": gain_ok_op_fail,
                     "best_gain_dB": gain.max(), "final_gain_dB": gain.iloc[-1],
                     "drop_best_to_final_dB": gain.max() - gain.iloc[-1],
                     "gain_std_dB": gain.std(ddof=1),
                     "vin_direction_reversals": int((np.diff(d) != 0).sum()) if len(d) > 1 else 0})
    return pd.DataFrame(rows)


def table4(diag):
    rows = []
    for (c, m), g in diag.groupby(["circuit", "method"]):
        cnt = g["category"].value_counts()
        rows.append({"circuit": c, "method": m, "runs": len(g),
                     "success": int(cnt.get("success", 0)),
                     "near_miss": int(cnt.get("near miss (gain plateau)", 0)),
                     "gain_met_op_failed": int(cnt.get("gain met, OP check failed", 0)),
                     "far_from_target": int(cnt.get("far from target", 0)),
                     "op_fail_iter_pct": 100 * g["op_fail_fraction"].mean(),
                     "gain_std_dB": g["gain_std_dB"].mean(),
                     "median_drop_failed_runs_dB": g.loc[~g["converged"], "drop_best_to_final_dB"].median(),
                     "vin_reversals": g["vin_direction_reversals"].mean()})
    t = pd.DataFrame(rows)
    t["order"] = t["method"].map({m: i for i, m in enumerate(ORDER)})
    return t.sort_values(["circuit", "order"], ascending=[False, True]).drop(columns="order")


def table5(runs):
    free = runs[runs["source"] == "free"]
    rows = []
    for (c, m), g in free.groupby(["circuit", "method"]):
        k = int(g["converged"].sum())
        rows.append({"circuit": CIRCUIT[c], "method": m, "success": f"{k}/{len(g)}",
                     "llm_calls_per_success": g["llm_calls"].sum() / k if k else np.nan,
                     "tokens_per_success_k": (g["tokens_in"] + g["tokens_out"]).sum() / k / 1e3 if k else np.nan,
                     "cost_per_success_usd": g["cost_if_paid_usd"].sum() / k if k else np.nan,
                     "minutes_per_success": g["wall_time_s"].sum() / 60 / k if k else np.nan})
    t = pd.DataFrame(rows)
    t["order"] = t["method"].map({m: i for i, m in enumerate(ORDER)})
    return t.sort_values(["circuit", "order"], ascending=[False, True]).drop(columns="order")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--logs", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--only", default="all", help="table1|table2|table3|table4|table5|fig1|fig2|fig3|fig4|fig5|all")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    runs, iters, bl = load(a.logs)
    t1 = table1(runs, bl)
    if a.only in ("all", "table1"): save_table(t1, a.out, "table1_main_results")
    if a.only in ("all", "table2"): save_table(table2(runs), a.out, "table2_significance")
    if a.only in ("all", "table3"): save_table(table3(runs, iters), a.out, "table3_failures")
    if a.only in ("all", "fig1"): fig1(t1, a.out)
    if a.only in ("all", "fig2"): fig2(runs, bl, a.out)
    if a.only in ("all", "fig3"): fig3(runs, iters, a.out)
    if a.only in ("all", "fig4"): fig4(runs, a.out)
    if a.only in ("all", "fig5"): fig5(runs, a.out)
    if a.only in ("all", "table4"):
        diag = diagnostics(runs, iters)
        diag.to_csv(os.path.join(a.out, "run_diagnostics.csv"), index=False)
        save_table(table4(diag), a.out, "table4_diagnostics")
    if a.only in ("all", "table5"): save_table(table5(runs), a.out, "table5_cost_per_success")
    pd.set_option("display.width", 220)
    print(t1.round(2).to_string(index=False))
    print(); print(table2(runs).round(3).to_string(index=False))
    print(f"\nAll outputs written to {a.out}/")
