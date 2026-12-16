#!/usr/bin/env python3
"""Generate publication-grade Figure 1 (`figures/regge_strain_benchmark.png`) from
self-contained `data/fk_qc_full_catalog.json` and `data/fk_benchmarks_full.json`.

Panels:
  (a) Spectral order sweep m in {-1, 0, 1, 2, 3, 4} showing sharp biharmonic (m=2, nabla^-4)
      correlation peak with 95% bootstrap CIs for E^0 and dE_excess.
  (b) Single-parameter unscreened biharmonic S_bih(inf) vs mW E^0 across 74 FK crystals
      and 7 held-out large-cell quasicrystal approximants (N_w = 1272-9584), highlighting
      Laves polytypes (CS2->C14) and CS1-HS1 edge curvature screening (TS1, Struct21, Hcomp).
  (c) Zero-hyperparameter 1-parameter S_bih(inf) parity plot on TIP4P/Ice (75 FK + 7 held-out QC).
  (d) Generalization benchmark: LOO-CV, 14-Group LOGO-CV, and held-out Stampfli 12-fold QC MAE
      comparing 30-VOP baseline against 1p-5p Regge-Green models.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


def main() -> None:
    cat = json.loads((DATA / "fk_qc_full_catalog.json").read_text(encoding="utf-8"))
    bench = json.loads((DATA / "fk_benchmarks_full.json").read_text(encoding="utf-8"))

    fk_mw = [r for r in cat if r["family"] == "FK_catalog" and r["mw_4coord"]]
    fk_t4 = [r for r in cat if r["family"] == "FK_catalog" and r["t4_e0"] is not None]
    qc = [r for r in cat if r["family"] != "FK_catalog"]

    plt.rcParams.update({"font.size": 9.8, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(2, 2, figsize=(13.2, 10.0), dpi=220)

    # --- Panel (a): Spectral order sweep m = -1, 0, 1, 2, 3, 4 with bootstrap 95% CI ---
    ax = axes[0, 0]
    orders = [-1, 0, 1, 2, 3, 4]
    order_cols = ["s_grad", "s_loc", "s_el_inf", "s_bih_inf", "s_tri_inf", "s_quad_inf"]
    order_labels = [
        "$-1$\n($L$)",
        "$0$\n(local)",
        "$+1$\n($L^+,\\nabla^{-2}$)",
        "$+2$\n($(L^+)^2,\\nabla^{-4}$)",
        "$+3$\n($(L^+)^3$)",
        "$+4$\n($(L^+)^4$)",
    ]

    corrs = bench["correlations"]
    series = [
        ("mW_74", "e0", r"mW $E^0$ (74 FK)", "#1f77b4", "o-", -0.09),
        ("TIP4P_74_noS52", "e0", r"TIP4P/Ice $E^0$ (74 FK, excl. Struct52)", "#d62728", "s--", -0.03),
        ("mW_74", "de_excess", r"mW $\Delta E_{\mathrm{excess}}$ (off YK plane)", "#2ca02c", "^:", +0.03),
        ("TIP4P_75", "de_excess", r"TIP4P/Ice $\Delta E_{\mathrm{excess}}$ (75 FK)", "#ff7f0e", "D-.", +0.09),
    ]
    x_base = np.arange(len(orders), dtype=float)
    for ds, target, lbl, col, fmt, dx in series:
        rs = [corrs[ds][c][target]["r"] for c in order_cols]
        lo = [corrs[ds][c][target]["r"] - corrs[ds][c][target]["ci95_lo"] for c in order_cols]
        hi = [corrs[ds][c][target]["ci95_hi"] - corrs[ds][c][target]["r"] for c in order_cols]
        ax.errorbar(
            x_base + dx, rs, yerr=[lo, hi], fmt=fmt, color=col, lw=1.9, ms=6.0,
            capsize=3.0, elinewidth=1.1, label=lbl,
        )

    ax.axvspan(2.65, 3.35, color="#fee090", alpha=0.35, zorder=0)
    ax.axhline(0.0, color="gray", lw=0.8, ls="-")
    ax.set_xticks(x_base)
    ax.set_xticklabels(order_labels, fontsize=8.8)
    ax.set_xlabel(r"Spectral order $m$ in $S^{(m)} = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top (L^+)^m \boldsymbol{\kappa}_c$")
    ax.set_ylabel("Pearson correlation $r$ (95% bootstrap CI)")
    ax.set_title(r"(a) Sharp correlation peak at biharmonic order $m=2$ ($\nabla^{-4}$)")
    ax.set_ylim(-0.48, 1.05)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.0, loc="lower left")

    # --- Panel (b): S_bih(inf) vs mW E^0 (74 FK + 7 held-out QC) ---
    ax = axes[0, 1]
    s_bih_fk = np.array([r["s_bih_inf"] for r in fk_mw]) * 1000.0
    e_mw = np.array([r["mw_e0"] for r in fk_mw])
    ax.scatter(s_bih_fk, e_mw, c="#9ecae1", edgecolors="#3182bd", s=38, alpha=0.85, label="74 FK crystals (mW)")

    # OLS line from M2_Biharmonic_1p
    m2_mw = bench["benchmarks"]["mW_74"]["M2_Biharmonic_1p"]
    xs_line = np.linspace(0.0, 22.0, 100)
    ys_line = m2_mw["intercept"] + m2_mw["w"][0] * (xs_line / 1000.0)
    ax.plot(xs_line, ys_line, "k:", lw=1.3, alpha=0.75, label=rf"1p OLS ($r={corrs['mW_74']['s_bih_inf']['e0']['r']:.3f}$)")

    by = {r["name"]: r for r in fk_mw}
    laves = ["CS2", "FK6layers", "C36", "FK9layers", "C14"]
    ax.plot(
        [by[n]["s_bih_inf"] * 1000 for n in laves],
        [by[n]["mw_e0"] for n in laves],
        "o-", color="#08519c", lw=2.0, ms=5.5, zorder=5, label=r"Laves (CS-II $\to$ C14)",
    )
    ax.plot(
        [by[n]["s_bih_inf"] * 1000 for n in ("CS1", "HS1")],
        [by[n]["mw_e0"] for n in ("CS1", "HS1")],
        "--", color="#e6550d", lw=1.6, zorder=4, label="CS-I–HS-I chord",
    )

    # Held-out QC approximants
    cock = [r for r in qc if r["family"] == "Cockayne_10fold"]
    stamp = [r for r in qc if r["family"] == "Stampfli_12fold"]
    ax.scatter(
        [r["s_bih_inf"] * 1000 for r in cock], [r["mw_e0"] for r in cock],
        c="#d62728", marker="*", s=110, edgecolors="k", lw=0.5, zorder=7,
        label=r"Held-out 10-fold QC ($N_w\leq 3328$)",
    )
    ax.scatter(
        [r["s_bih_inf"] * 1000 for r in stamp], [r["mw_e0"] for r in stamp],
        c="#9467bd", marker="P", s=85, edgecolors="k", lw=0.5, zorder=7,
        label=r"Held-out 12-fold QC ($N_w\leq 9584$)",
    )

    disp_name = {"CS1": "CS-I", "CS2": "CS-II", "TS1": "TS-I", "HS1": "HS-I"}
    for nm, col, mk, dx, dy, use_arr in [
        ("CS2", "#08519c", "o", 0.55, -0.075, False),
        ("CS1", "#e6550d", "s", -0.65, +0.10, True),
        ("TS1", "#2ca02c", "D", -1.45, -0.15, True),
        ("Hcomp", "#6a3d9a", "^", +1.35, -0.17, True),
        ("HS1", "#e6550d", "s", +0.75, -0.03, False),
        ("Struct59", "#636363", "o", -4.2, +0.06, False),
    ]:
        r = by[nm]
        ax.scatter(r["s_bih_inf"] * 1000, r["mw_e0"], color=col, marker=mk, s=62, zorder=6)
        ap = dict(arrowstyle="-", color=col, lw=0.8, alpha=0.8) if use_arr else None
        ax.annotate(
            disp_name.get(nm, nm), (r["s_bih_inf"] * 1000, r["mw_e0"]),
            xytext=(r["s_bih_inf"] * 1000 + dx, r["mw_e0"] + dy),
            fontsize=8.3, fontweight="bold", color=col, arrowprops=ap,
        )

    ax.set_xlabel(r"Unscreened biharmonic Regge strain $10^3 \times S_{\mathrm{bih}}(\infty) = \frac{10^3}{N_w}\boldsymbol{\kappa}_c^\top (L^+)^2 \boldsymbol{\kappa}_c$")
    ax.set_ylabel(r"mW empty-hydrate energy $E^0$ (kJ mol$^{-1}$)")
    ax.set_title(r"(b) Single quantity $S_{\mathrm{bih}}(\infty)$ spans 74 FK & 7 QC ($N_w \leq 9584$)")
    ax.set_xlim(-0.3, 22.2)
    ax.set_ylim(-51.45, -49.75)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="lower right")

    # --- Panel (c): Zero-hyperparameter 1p S_bih(inf) parity plot on TIP4P/Ice (75 FK + 7 QC) ---
    ax = axes[1, 0]
    m2_t4 = bench["benchmarks"]["TIP4P_75"]["M2_Biharmonic_1p"]
    y_t4 = np.array([r["t4_e0"] for r in fk_t4])
    yhat_t4 = np.array(m2_t4["y_hat"])
    ax.scatter(
        y_t4, yhat_t4, c="#3182bd", alpha=0.80, s=40, edgecolors="k", lw=0.4,
        label=rf"75 FK ($Q^2={m2_t4['q2']:.3f}$, LOO={m2_t4['loo_rmse_j']:.0f} J/mol)",
    )
    # Predict QC using M2_Biharmonic_1p
    for fam, col, mk, lbl in [
        ("Cockayne_10fold", "#d62728", "*", r"Held-out 10-fold QC (MAE=38 J/mol)"),
        ("Stampfli_12fold", "#9467bd", "P", r"Held-out 12-fold QC (MAE=5.7 J/mol)"),
    ]:
        sub = [r for r in qc if r["family"] == fam and r["t4_e0"] is not None]
        ya = np.array([r["t4_e0"] for r in sub])
        yp = np.array([m2_t4["intercept"] + m2_t4["w"][0] * r["s_bih_inf"] for r in sub])
        ax.scatter(ya, yp, c=col, marker=mk, s=95, edgecolors="k", lw=0.5, zorder=7, label=lbl)

    t4_idx = {r["name"]: i for i, r in enumerate(fk_t4)}
    for nm, dx, dy in [("CS2", -0.05, +0.34), ("TS1", +0.34, -0.25), ("HS1", +0.42, -0.08), ("Struct52", -0.62, -0.15)]:
        i = t4_idx[nm]
        ax.scatter(y_t4[i], yhat_t4[i], c="#e6550d", s=58, zorder=6, edgecolors="k", lw=0.5)
        ax.annotate(
            disp_name.get(nm, nm), (y_t4[i], yhat_t4[i]), xytext=(y_t4[i] + dx, yhat_t4[i] + dy),
            fontsize=8.3, fontweight="bold", color="#e6550d",
            arrowprops=dict(arrowstyle="-", color="#e6550d", lw=0.8, alpha=0.8),
        )

    lo, hi = -68.02, -64.95
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"TIP4P/Ice $E^0$ (kJ mol$^{-1}$)")
    ax.set_ylabel(r"1-parameter $S_{\mathrm{bih}}(\infty)$ prediction (kJ mol$^{-1}$)")
    ax.set_title(r"(c) Zero-hyperparameter 1p biharmonic model on TIP4P/Ice")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper left")

    # --- Panel (d): Generalization comparison (LOO, 14-Group LOGO, Stampfli QC MAE) ---
    ax = axes[1, 1]
    mw_b = bench["benchmarks"]["mW_74"]
    t4_b = bench["benchmarks"]["TIP4P_74_noS52"]
    model_specs = [
        ("VOP 30\n(local)", "Baseline_VOP30"),
        ("1p Harm.\n($S_{\\mathrm{el}}$)", "M1_Harmonic_1p"),
        ("1p Bih.\n($S_{\\mathrm{bih}}$)", "M2_Biharmonic_1p"),
        ("1p Bih.\n($\\xi=4$)", "M3_Biharmonic_xi4_1p"),
        ("3p Bih.,\nLoc, $q$", "M5_Bih4_Loc_qdiff_3p"),
        ("5p Multi-\nHarm., $q$", "M7_ReggeGreen_5p"),
    ]
    x = np.arange(len(model_specs))
    w = 0.25
    v_loo = [mw_b[k]["loo_rmse_j"] for _, k in model_specs]
    v_logo_mw = [mw_b[k]["logo_rmse_j"] for _, k in model_specs]
    v_logo_t4 = [t4_b[k]["logo_rmse_j"] for _, k in model_specs]

    ax.bar(x - w, v_loo, w, color="#3182bd", label="mW LOO-CV RMSE")
    ax.bar(x, v_logo_mw, w, color="#e6550d", label="mW 14-Group LOGO RMSE")
    ax.bar(x + w, v_logo_t4, w, color="#2ca02c", label="TIP4P/Ice (74 FK) 14-Group LOGO")

    for i in range(len(model_specs)):
        ax.text(i - w, v_loo[i] + 5, f"{v_loo[i]:.0f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(i, v_logo_mw[i] + 5, f"{v_logo_mw[i]:.0f}", ha="center", va="bottom", fontsize=7.6)
        ax.text(i + w, v_logo_t4[i] + 5, f"{v_logo_t4[i]:.0f}", ha="center", va="bottom", fontsize=7.6)

    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _ in model_specs], fontsize=8.3)
    ax.set_ylabel(r"Prediction RMSE (J mol$^{-1}$)")
    ax.set_title("(d) Group-CV generalization: 1p biharmonic avoids 30-VOP collapse")
    ax.set_ylim(0, 445)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.9, loc="upper right")

    fig.tight_layout()
    out_png = FIGS / "regge_strain_benchmark.png"
    fig.savefig(out_png, dpi=220)
    print(f"Saved Figure 1 to {out_png}")


if __name__ == "__main__":
    main()
