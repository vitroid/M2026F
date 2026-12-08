#!/usr/bin/env python3
"""Minimal-parameter ablation and publication-grade Figure 1 for the
Discrete Regge Curvature / Graph Green's Function strain & energy benchmark
strictly on the 75 unique pure Frank-Kasper (FK) periodic clathrate crystals.
"""

from __future__ import annotations

import csv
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


def fit_ridge_loocv(X: np.ndarray, y: np.ndarray, alphas=(0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0)):
    n, p = X.shape
    xm = X.mean(axis=0)
    ym = y.mean()
    Xc = X - xm
    yc = y - ym
    xs = Xc.std(axis=0)
    xs_safe = np.where(xs > 1e-14, xs, 1.0)
    Xs = Xc / xs_safe

    best = None
    for a in alphas:
        if a == 0.0:
            U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
            tol = max(n, p) * np.finfo(float).eps * (s[0] if len(s) else 1.0)
            s_inv = np.where(s > tol, 1.0 / s, 0.0)
            w_s = (Vt.T * s_inv) @ (U.T @ yc)
            H_diag = np.sum((U[:, s > tol]) ** 2, axis=1)
        else:
            A_inv = np.linalg.inv(Xs.T @ Xs + a * np.eye(p))
            w_s = A_inv @ (Xs.T @ yc)
            H_diag = np.sum((Xs @ A_inv) * Xs, axis=1)
        y_hat = ym + Xs @ w_s
        resid = y - y_hat
        if np.any(H_diag > 1.0 - 1e-9):
            loo = float("inf")
        else:
            loo = float(np.sqrt(np.mean((resid / (1.0 - H_diag)) ** 2)))
        if best is None or loo < best["loo_kj"]:
            w_orig = w_s / xs_safe
            best = {
                "alpha": a,
                "train_j": float(np.sqrt(np.mean(resid ** 2))) * 1000.0,
                "loo_j": loo * 1000.0,
                "loo_kj": loo,
                "r2": float(1.0 - np.sum(resid ** 2) / np.sum((y - ym) ** 2)),
                "y_hat": y_hat,
                "w": w_orig,
                "intercept": float(ym - xm @ w_orig),
            }
    return best


def main() -> None:
    rows = []
    with (DATA / "regge_strain_catalog.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            parsed = {}
            for k, v in r.items():
                if k in ("name", "family"):
                    parsed[k] = v
                elif k == "mw_4coord":
                    parsed[k] = (v == "True")
                elif v in ("", "None"):
                    parsed[k] = None
                else:
                    parsed[k] = float(v)
            rows.append(parsed)

    bench = json.loads((DATA / "regge_strain_benchmark.json").read_text(encoding="utf-8"))

    fk_mw = [r for r in rows if r["family"] == "FK_catalog" and r["mw_4coord"]]
    fk_t4 = [r for r in rows if r["family"] == "FK_catalog" and r["t4_e0"] is not None]

    minimal_sets = {
        "Regge_4p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad"],
        "Regge_5p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad", "q_diff"],
        "Regge_6p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad", "q_diff", "s_glob"],
    }

    ablation = {}
    for ds_name, ds_rows, e_col in [("mW_74", fk_mw, "mw_e0"), ("TIP4P_75", fk_t4, "t4_e0")]:
        y = np.array([r[e_col] for r in ds_rows])
        ts1_idx = next(i for i, r in enumerate(ds_rows) if r["name"] == "TS1")
        ablation[ds_name] = {}
        print(f"\n--- {ds_name} ---")
        for label, cols in minimal_sets.items():
            X = np.array([[r[c] for c in cols] for r in ds_rows])
            fit = fit_ridge_loocv(X, y)
            ts1_err_j = float((fit["y_hat"][ts1_idx] - y[ts1_idx]) * 1000.0)
            print(
                f"  {label:10s} | p={len(cols)} | Train={fit['train_j']:5.1f} | "
                f"LOO={fit['loo_j']:5.1f} J/mol | R2={fit['r2']:.4f} | TS1={ts1_err_j:+6.1f} J/mol"
            )
            ablation[ds_name][label] = {
                "p": len(cols),
                "train_j": fit["train_j"],
                "loo_j": fit["loo_j"],
                "r2": fit["r2"],
                "ts1_err_j": ts1_err_j,
                "y_hat": fit["y_hat"],
            }

    # --- Generate 4-panel publication-grade Figure 1 (strictly periodic FK crystals) ---
    plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 9.6), dpi=200)

    # Panel (a): Single-descriptor correlation vs screening length xi
    ax = axes[0, 0]
    xi_labels = [r"$0$ (local)", r"$0.5$", r"$1$", r"$2$", r"$4$", r"$8$", r"$\infty$ ($L^+$)"]
    xi_cols = ["s_loc", "s_el_xi0.5", "s_el_xi1.0", "s_el_xi2.0", "s_el_xi4.0", "s_el_xi8.0", "s_el_inf"]
    e_mw = np.array([r["mw_e0"] for r in fk_mw])
    ex_mw = np.array([r["mw_de_excess"] for r in fk_mw])
    e_t4 = np.array([r["t4_e0"] for r in fk_t4])
    r_mw = [np.corrcoef([r[c] for r in fk_mw], e_mw)[0, 1] for c in xi_cols]
    r_t4 = [np.corrcoef([r[c] for r in fk_t4], e_t4)[0, 1] for c in xi_cols]
    r_ex = [np.corrcoef([r[c] for r in fk_mw], ex_mw)[0, 1] for c in xi_cols]
    x_pos = np.arange(len(xi_labels))
    ax.plot(x_pos, r_mw, "o-", color="#1f77b4", lw=2.2, ms=7, label=r"mW $E^0$ (74 FK)")
    ax.plot(x_pos, r_t4, "s--", color="#d62728", lw=2.0, ms=6.5, label=r"TIP4P/Ice $E^0$ (75 FK)")
    ax.plot(x_pos, r_ex, "^:", color="#2ca02c", lw=2.0, ms=6.5, label=r"mW $\Delta E_{\mathrm{excess}}$ (off YK plane)")
    ax.axhline(0.557, color="gray", ls="-.", lw=1.2, label=r"VOP solid-angle $(\Omega-4\pi)^2$ ($r=0.56$)")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(xi_labels)
    ax.set_xlabel(r"Screening length $\xi$ in $S_{\mathrm{el}}(\xi) = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top(L+\xi^{-2}I)^{-1}\boldsymbol{\kappa}_c$")
    ax.set_ylabel("Pearson correlation $r$")
    ax.set_title(r"(a) Long-range Regge elastic correlation peaks at $\xi \to \infty$")
    ax.set_ylim(-0.08, 0.88)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel (b): S_el(inf) vs E0 showing Laves polytypes & TS1/Hcomp curvature screening
    ax = axes[0, 1]
    s_inf_mw = np.array([r["s_el_inf"] for r in fk_mw]) * 1000.0
    ax.scatter(s_inf_mw, e_mw, c="#9ecae1", edgecolors="#3182bd", s=38, alpha=0.85, label="74 FK crystals (mW)")

    by_name = {r["name"]: r for r in fk_mw}
    laves = ["CS2", "FK6layers", "C36", "FK9layers", "C14"]
    ax.plot(
        [by_name[n]["s_el_inf"] * 1000 for n in laves],
        [by_name[n]["mw_e0"] for n in laves],
        "o-", color="#08519c", lw=2.0, ms=6.5, label="Laves polytypes (CS2→C14)",
    )
    ax.plot(
        [by_name[n]["s_el_inf"] * 1000 for n in ("CS1", "HS1")],
        [by_name[n]["mw_e0"] for n in ("CS1", "HS1")],
        "--", color="#e6550d", lw=1.6, label="CS1–HS1 chord",
    )
    for nm, col, mk, dx, dy in [
        ("CS2", "#08519c", "o", 0.35, -0.05),
        ("C14", "#08519c", "o", 0.35, +0.03),
        ("CS1", "#e6550d", "s", 0.35, -0.05),
        ("TS1", "#2ca02c", "D", -0.85, -0.10),
        ("Hcomp", "#9467bd", "^", 0.35, -0.02),
        ("HS1", "#e6550d", "s", 0.35, -0.03),
    ]:
        r = by_name[nm]
        ax.scatter(r["s_el_inf"] * 1000, r["mw_e0"], color=col, marker=mk, s=75, zorder=6)
        ax.annotate(nm, (r["s_el_inf"] * 1000, r["mw_e0"]), xytext=(r["s_el_inf"] * 1000 + dx, r["mw_e0"] + dy), fontsize=8.8, fontweight="bold", color=col)

    ax.set_xlabel(r"Unscreened Regge elastic strain $10^3 \times S_{\mathrm{el}}(\infty) = \frac{10^3}{N_w}\boldsymbol{\kappa}_c^\top L^+ \boldsymbol{\kappa}_c$")
    ax.set_ylabel(r"mW empty-hydrate energy $E^0$ (kJ mol$^{-1}$)")
    ax.set_title(r"(b) $S_{\mathrm{el}}(\infty)$ resolves Laves polytypes & TS1 curvature screening")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.4, loc="lower right")

    # Panel (c): Parity plot (TIP4P/Ice 75 FK) for Regge-Green 5p
    ax = axes[1, 0]
    y_t4 = np.array([r["t4_e0"] for r in fk_t4])
    y_hat_5p = ablation["TIP4P_75"]["Regge_5p"]["y_hat"]
    ax.scatter(y_t4, y_hat_5p, c="#3182bd", alpha=0.82, s=42, edgecolors="k", lw=0.4, label="75 FK crystals (Regge-Green 5p, LOO=112 J/mol)")
    t4_idx = {r["name"]: i for i, r in enumerate(fk_t4)}
    for nm, dx, dy in [("CS2", -0.05, 0.25), ("TS1", 0.18, -0.22), ("HS1", 0.18, -0.05), ("Struct52", -0.55, -0.22)]:
        i = t4_idx[nm]
        ax.scatter(y_t4[i], y_hat_5p[i], c="#d62728", s=65, zorder=6, edgecolors="k", lw=0.5)
        ax.annotate(nm, (y_t4[i], y_hat_5p[i]), xytext=(y_t4[i] + dx, y_hat_5p[i] + dy), fontsize=8.5, fontweight="bold", color="#d62728")
    lo, hi = min(y_t4) - 0.15, max(y_t4) + 0.15
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
    ax.set_xlabel(r"Exact Abascal TIP4P/Ice $E^0$ (kJ mol$^{-1}$)")
    ax.set_ylabel(r"Predicted $E^0$ (kJ mol$^{-1}$)")
    ax.set_title(r"(c) Purely topological Regge-Green 5p model ($R^2 = 0.943$)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper left")

    # Panel (d): Clean model comparison bar chart (mW LOO, TIP4P LOO, TIP4P |TS1 err|)
    ax = axes[1, 1]
    mw_b = bench["benchmarks"]["mW_74"]
    t4_b = bench["benchmarks"]["TIP4P_75"]
    models_plot = [
        ("VOP 30\n(baseline)", mw_b["Baseline_VOP30"]["loo_rmse_j"], t4_b["Baseline_VOP30"]["loo_rmse_j"], abs(t4_b["Baseline_VOP30"]["ts1_err_j"])),
        ("Regge 4p\n(Green+Loc)", ablation["mW_74"]["Regge_4p"]["loo_j"], ablation["TIP4P_75"]["Regge_4p"]["loo_j"], abs(ablation["TIP4P_75"]["Regge_4p"]["ts1_err_j"])),
        ("Regge 5p\n(+q_diff)", ablation["mW_74"]["Regge_5p"]["loo_j"], ablation["TIP4P_75"]["Regge_5p"]["loo_j"], abs(ablation["TIP4P_75"]["Regge_5p"]["ts1_err_j"])),
        ("Regge 6p\n(+s_glob)", ablation["mW_74"]["Regge_6p"]["loo_j"], ablation["TIP4P_75"]["Regge_6p"]["loo_j"], abs(ablation["TIP4P_75"]["Regge_6p"]["ts1_err_j"])),
    ]
    x = np.arange(len(models_plot))
    w = 0.25
    ax.bar(x - w, [m[1] for m in models_plot], w, color="#3182bd", label="mW 74-FK LOO-CV RMSE")
    ax.bar(x, [m[2] for m in models_plot], w, color="#e6550d", label="TIP4P/Ice 75-FK LOO-CV RMSE")
    ax.bar(x + w, [m[3] for m in models_plot], w, color="#2ca02c", label=r"TIP4P/Ice TS-I $|\mathrm{error}|$")
    for i, m in enumerate(models_plot):
        ax.text(i - w, m[1] + 2.5, f"{m[1]:.0f}", ha="center", va="bottom", fontsize=8.0)
        ax.text(i, m[2] + 2.5, f"{m[2]:.0f}", ha="center", va="bottom", fontsize=8.0)
        ax.text(i + w, m[3] + 2.5, f"{m[3]:.1f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models_plot], fontsize=8.8)
    ax.set_ylabel(r"Error (J mol$^{-1}$)")
    ax.set_title("(d) Regge-Green (4–6p) outperforms 30-VOP baseline")
    ax.set_ylim(0, 190)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=8.2, loc="upper right")

    fig.tight_layout()
    out_png = FIGS / "regge_strain_benchmark.png"
    fig.savefig(out_png, dpi=200)
    print(f"\nSaved updated Figure 1 to {out_png}")


if __name__ == "__main__":
    main()
