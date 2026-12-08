#!/usr/bin/env python3
"""Generate 3-panel physical diagnostic figure for Part 2:
  (a) 2-mechanism Regge strain map: Intra-vertex ring strain <delta_q^2> vs Long-range S_el(inf)
  (b) Zero-refit extrapolation of FK-trained Regge_4p to non-FK clathrates, clathrasils, ices & CRNs
  (c) 4-ring/7-ring topological defect formation energy E_def (~56 kJ/mol) vs Regge-Green upper bound
      across CS2, TS1, HS1 hosts.

All outputs stay strictly inside M2026F-vop/figures/.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)

THETA_T = math.acos(1.0 / 3.0)
Q0 = 2.0 * math.pi / THETA_T


def dq2(q: int) -> float:
    return ((Q0 - q) * THETA_T) ** 2


def ring_mean_dq2(r: dict) -> float:
    """Angle/ring-averaged squared Regge deficit angle <delta_q^2> (no sign cancellation!)."""
    f4 = r.get("f_q4", 0.0)
    f5 = r.get("f_q5", 0.0)
    f6 = r.get("f_q6", 0.0)
    f7 = r.get("f_q7", 0.0)
    f8 = r.get("f_qge8", 0.0)
    return f4 * dq2(4) + f5 * dq2(5) + f6 * dq2(6) + f7 * dq2(7) + f8 * dq2(8)


def main() -> None:
    res = json.loads((DATA / "nonyk_kink_results.json").read_text(encoding="utf-8"))
    nonyk = res["nonyk_results"]
    kinks = res["kink_results"]

    # Load 74 FK catalog for background
    fk_rows = []
    with (DATA / "regge_strain_catalog.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["family"] == "FK_catalog" and r["mw_4coord"] == "True":
                f6 = float(r["q_bar"]) - 5.0
                f5 = 1.0 - f6
                fk_rows.append({
                    "name": r["name"],
                    "mw_e0": float(r["mw_e0"]),
                    "s_el_inf": float(r["s_el_inf"]),
                    "dq2_mean": f5 * dq2(5) + f6 * dq2(6),
                })

    plt.rcParams.update({"font.size": 9.8, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(1, 3, figsize=(16.0, 5.0), dpi=200)

    # --- Panel (a): Two-mechanism Regge strain map: <delta_q^2> vs S_el(inf) ---
    ax = axes[0]
    ax.scatter(
        [r["s_el_inf"] * 1000 for r in fk_rows],
        [r["dq2_mean"] for r in fk_rows],
        c=[r["mw_e0"] for r in fk_rows],
        cmap="viridis_r",
        s=36,
        alpha=0.8,
        edgecolors="k",
        lw=0.3,
        label="74 Pure FK (mW)",
    )
    cat_style = {
        "Clathrate_nonFK": ("#d62728", "D", 80, "Non-FK clathrate (HS3/sH)"),
        "Clathrasil_nonFK": ("#ff7f0e", "s", 75, "Clathrasils (NON, DDR, SGT)"),
        "Zeolite_4_6": ("#9467bd", "^", 85, "Zeolite 4/6-ring (SOD)"),
        "Ice_5_6_7": ("#17becf", "P", 80, "Puckered ices (ice0, ice17, Ih/Ic)"),
        "Ice_porous": ("#17becf", "P", 80, None),
        "Ice_pure6": ("#17becf", "P", 80, None),
        "Amorphous_CRN": ("#8c564b", "X", 80, "Amorphous CRN (1000w)"),
    }
    seen_lbl = set()
    for r in nonyk:
        cat = r["category"]
        if cat not in cat_style:
            continue
        col, mk, sz, lbl = cat_style[cat]
        use_lbl = lbl if (lbl and lbl not in seen_lbl) else None
        if use_lbl:
            seen_lbl.add(use_lbl)
        x_val = r["s_el_inf"] * 1000
        y_val = ring_mean_dq2(r)
        ax.scatter(x_val, y_val, color=col, marker=mk, s=sz, edgecolors="k", lw=0.6, zorder=6, label=use_lbl)
        if r["name"] in ("HS3", "NON", "DDR", "SGT", "SOD", "ice0", "Ih", "CRN1"):
            dx, dy = 0.8, 0.02
            if r["name"] == "HS3":
                dx, dy = 1.0, 0.03
            elif r["name"] == "SOD":
                dx, dy = 1.2, -0.04
            elif r["name"] == "Ih":
                dx, dy = 1.2, -0.05
            elif r["name"] == "CRN1":
                dx, dy = -7.5, -0.08
            ax.annotate(r["name"], (x_val, y_val), xytext=(x_val + dx, y_val + dy), fontsize=8.5, fontweight="bold", color=col)

    ax.set_xlabel(r"Long-range Regge elastic $10^3 \times S_{\mathrm{el}}(\infty)$")
    ax.set_ylabel(r"Intra-vertex ring strain $\langle \delta_q^2 \rangle$ (rad$^2$)")
    ax.set_title("(a) 2-Mechanism Regge Strain Map (No Sign Cancellation)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.6, loc="center right")

    # --- Panel (b): Zero-refit extrapolation of FK-trained Regge_4p ---
    ax = axes[1]
    # Plot FK baseline (predicted vs actual using Regge_4p)
    m4 = res["fk_models"]["Regge_4p"]
    # Plot non-FK clathrates, clathrasils, space fullerenes, ices, CRN
    for r in nonyk:
        cat = r["category"]
        if cat == "FK_ref":
            col, mk, sz = "#1f77b4", "o", 60
        elif cat == "SpaceFullerene":
            col, mk, sz = "#2ca02c", "o", 65
        elif cat in cat_style:
            col, mk, sz, _ = cat_style[cat]
        else:
            continue
        ax.scatter(r["mw_e0"], r["pred_4p"], color=col, marker=mk, s=sz, edgecolors="k", lw=0.6, zorder=5)
        if r["name"] in ("CS2", "HS1", "HS3", "NON", "DDR", "SGT", "SOD", "Ih", "ice0", "CRN1"):
            dx, dy = 0.08, 0.12
            if r["name"] == "SOD":
                dx, dy = -0.35, -0.35
            elif r["name"] == "HS3":
                dx, dy = -0.15, -0.38
            elif r["name"] == "Ih":
                dx, dy = 0.08, -0.30
            elif r["name"] == "NON":
                dx, dy = -0.45, 0.18
            elif r["name"] == "SGT":
                dx, dy = -0.35, -0.35
            elif r["name"] == "CRN1":
                dx, dy = -0.55, 0.12
            ax.annotate(r["name"], (r["mw_e0"], r["pred_4p"]), xytext=(r["mw_e0"] + dx, r["pred_4p"] + dy), fontsize=8.2, fontweight="bold", color=col)

    lo, hi = -52.2, -45.8
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, label="Exact parity")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel(r"Actual mW $E^0$ (kJ mol$^{-1}$)")
    ax.set_ylabel(r"FK-trained Regge_4p Prediction (kJ mol$^{-1}$)")
    ax.set_title("(b) Zero-Refit Extrapolation: Clathrasils vs 4/6-Cancellation")
    ax.annotate(
        "4/6-ring cancellation\n(needs <delta_q^2>)",
        xy=(-46.49, -51.53),
        xytext=(-49.5, -51.7),
        arrowprops=dict(arrowstyle="->", color="#9467bd", lw=1.2),
        fontsize=8.0,
        color="#9467bd",
    )
    ax.grid(alpha=0.3)

    # --- Panel (c): 4-ring / 7-ring Topological Defect Formation Energy E_def ---
    ax = axes[2]
    # Deduplicate to 1 representative defect per host
    uniq_kinks = []
    seen_h = set()
    for k in kinks:
        if k["host"] not in seen_h:
            seen_h.add(k["host"])
            uniq_kinks.append(k)

    hosts = [k["host"] for k in uniq_kinks]
    e_act = [k["e_def_total_kj"] for k in uniq_kinks]
    e_p4 = [k["pred_e_def_4p_kj"] for k in uniq_kinks]
    e_p5 = [k["pred_e_def_5p_kj"] for k in uniq_kinks]
    x = np.arange(len(hosts))
    w = 0.26
    ax.bar(x - w, e_act, w, color="#1f77b4", label="Actual mW $E_{\\mathrm{def}}$ (~56 kJ/def)")
    ax.bar(x, e_p4, w, color="#ff7f0e", label="FK Regge_4p (planar upper bound)")
    ax.bar(x + w, e_p5, w, color="#2ca02c", label="FK Regge_5p (planar upper bound)")
    for i in range(len(hosts)):
        ax.text(i - w, e_act[i] + 4, f"{e_act[i]:.1f}", ha="center", va="bottom", fontsize=8.2, fontweight="bold")
        ax.text(i, e_p4[i] + 4, f"{e_p4[i]:.0f}", ha="center", va="bottom", fontsize=8.0)
        ax.text(i + w, e_p5[i] + 4, f"{e_p5[i]:.0f}", ha="center", va="bottom", fontsize=8.0)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{h}\n(4/7-ring WWW)" for h in hosts])
    ax.set_ylabel(r"Defect formation energy $E_{\mathrm{def}}$ (kJ mol$^{-1}$ / defect)")
    ax.set_title("(c) 4/7-Ring Topological Defect: mW vs Planar Regge Bound")
    ax.set_ylim(0, 285)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.8, loc="upper right")

    fig.tight_layout()
    out_png = FIGS / "nonyk_kink_extrapolation.png"
    fig.savefig(out_png, dpi=200)
    print(f"Saved figure to {out_png}")


if __name__ == "__main__":
    main()
