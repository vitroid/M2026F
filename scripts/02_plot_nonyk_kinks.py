#!/usr/bin/env python3
"""Generate publication-grade Figure 2 (`figures/nonyk_kink_extrapolation.png`) from
`data/fk_qc_full_catalog.json` and `data/nonyk_puckering_defects_full.json`.

Panels:
  (a) Direct geometric regime map: angle-averaged ring puckering <z_rms> (A) vs
      angle-averaged intra-vertex ring strain <delta_q^2>_ang (rad^2), separating
      planar FK crystals, planar 4/6-ring cancellation, and out-of-plane puckering relief.
  (b) Zero-refit extrapolation of FK-trained 1p Biharmonic S_bih(inf) across ALL intact
      non-FK structures (including ice0, ice17, CRN1, CRN2; excluding duplicate HS2).
  (c) Multi-site symmetry-inequivalent WWW 4/7-ring defect formation energies across
      4 FK hosts (CS1 n=3, CS2 n=2, TS1 n=8, HS1 n=3; 16 distinct sites total) vs
      screened planar biharmonic S_bih(xi=4) prediction, annotating 7-ring puckering.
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
    res = json.loads((DATA / "nonyk_puckering_defects_full.json").read_text(encoding="utf-8"))

    fk_mw = [r for r in cat if r["family"] == "FK_catalog" and r["mw_4coord"]]
    nonyk = res["nonyk_rows"]
    multi = res["multisite_www"]

    plt.rcParams.update({"font.size": 9.6, "axes.linewidth": 1.0})
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.2), dpi=220)

    cat_style = {
        "FK_ref": ("#1f77b4", "o", 55, None),
        "SpaceFullerene": ("#2ca02c", "o", 60, "Space fullerene (zra-d)"),
        "Clathrate_nonFK": ("#d62728", "D", 75, "Non-FK clathrate (HS3/sH)"),
        "Clathrasil_nonFK": ("#ff7f0e", "s", 70, "Clathrasils (NON, SGT, DDR)"),
        "Zeolite_4_6": ("#9467bd", "^", 85, "Zeolite 4/6-ring (SOD)"),
        "Ice_5_6_7": ("#17becf", "P", 80, "Puckered ices (ice0, ice17, Ih/Ic)"),
        "Ice_porous": ("#17becf", "P", 80, None),
        "Ice_pure6": ("#17becf", "P", 80, None),
        "Amorphous_CRN": ("#8c564b", "X", 80, "Amorphous CRN (CRN1, CRN2)"),
    }

    # --- Panel (a): Geometric Regime Map: <delta_q^2>_ang vs ring puckering <z_rms> ---
    ax = axes[0]
    ax.scatter(
        [r["dq2_ang"] for r in fk_mw],
        [r["puck_all_mean"] for r in fk_mw],
        c="#9ecae1", edgecolors="#1f77b4", s=34, alpha=0.85, label="74 Pure FK crystals",
    )

    seen_lbl = set()
    for r in nonyk:
        cat_k = r["category"]
        if cat_k == "FK_ref":
            continue
        col, mk, sz, lbl = cat_style[cat_k]
        use_lbl = lbl if (lbl and lbl not in seen_lbl) else None
        if use_lbl:
            seen_lbl.add(use_lbl)
        xv = r["dq2_ang"]
        yv = r["puck_mean_A"]
        ax.scatter(xv, yv, color=col, marker=mk, s=sz, edgecolors="k", lw=0.6, zorder=6, label=use_lbl)

    # Carefully placed non-overlapping annotations
    disp_a = {"CRN1": "CRN1/2"}
    ann_a = {
        "HS3": (+0.04, +0.028),
        "SGT": (+0.04, +0.028),
        "DDR": (+0.04, +0.025),
        "NON": (+0.04, -0.042),
        "SOD": (+0.05, +0.015),
        "ice0": (-0.22, +0.028),
        "ice17": (-0.26, +0.032),
        "Ih": (-0.17, +0.012),
        "Ic": (+0.05, -0.042),
        "CRN1": (-0.36, +0.005),
    }
    for r in nonyk:
        nm = r["name"]
        if nm in ann_a:
            col = cat_style[r["category"]][0]
            dx, dy = ann_a[nm]
            ax.annotate(
                disp_a.get(nm, nm), (r["dq2_ang"], r["puck_mean_A"]),
                xytext=(r["dq2_ang"] + dx, r["puck_mean_A"] + dy),
                fontsize=8.3, fontweight="bold", color=col,
            )

    # Shade regimes gently (consistent with Section 5 threshold z_rms < 0.08 A)
    ax.axhspan(-0.02, 0.08, color="#e5f5e0", alpha=0.40, zorder=0)
    ax.text(1.88, 0.042, "Planar ring regime\n($z_{\\mathrm{rms}} < 0.08$ Å)", fontsize=7.8, color="#238b45", ha="center")
    ax.text(0.55, 0.56, "Puckered 3D ring\nregime ($z_{\\mathrm{rms}} \\approx 0.3$–$0.6$ Å)", fontsize=7.8, color="#08519c", ha="center")

    ax.set_xlabel(r"Angle-averaged intra-vertex ring strain $\langle \delta_q^2 \rangle_{\mathrm{ang}}$ (rad$^2$)")
    ax.set_ylabel(r"Mean out-of-plane ring puckering $\langle z_{\mathrm{rms}} \rangle$ (Å)")
    ax.set_title("(a) Direct Geometric Regime Map (All Non-FK)")
    ax.set_xlim(0.05, 2.30)
    ax.set_ylim(-0.03, 0.65)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7.1, loc="upper right", framealpha=0.94)

    # --- Panel (b): Zero-refit extrapolation of FK-trained 1p Biharmonic S_bih(inf) ---
    ax = axes[1]
    for r in nonyk:
        col, mk, sz, _ = cat_style[r["category"]]
        ax.scatter(
            r["mw_e0"], r["preds"]["M2_Biharmonic_1p"],
            color=col, marker=mk, s=sz, edgecolors="k", lw=0.6, zorder=5,
        )

    disp_b = {"CS2": "CS-II", "HS1": "HS-I", "Ih": "Ih/Ic"}
    ann_b = {
        "CS2": (-0.42, -0.45, True),
        "HS1": (+0.05, +0.42, True),
        "HS3": (+0.32, +0.02, True),
        "NON": (-0.68, +0.18, False),
        "SGT": (+0.15, -0.05, False),
        "DDR": (-0.52, -0.45, False),
        "SOD": (-0.52, +0.28, False),
        "ice0": (-0.52, +0.62, True),
        "ice17": (+0.15, -0.45, True),
        "Ih": (-0.28, +0.48, True),
        "CRN1": (-0.62, -0.32, False),
        "CRN2": (-0.75, +0.25, False),
    }
    for r in nonyk:
        nm = r["name"]
        if nm in ann_b:
            col = cat_style[r["category"]][0]
            dx, dy, use_arr = ann_b[nm]
            ap = dict(arrowstyle="-", color=col, lw=0.75, alpha=0.8) if use_arr else None
            ax.annotate(
                disp_b.get(nm, nm), (r["mw_e0"], r["preds"]["M2_Biharmonic_1p"]),
                xytext=(r["mw_e0"] + dx, r["preds"]["M2_Biharmonic_1p"] + dy),
                fontsize=8.0, fontweight="bold", color=col, arrowprops=ap,
            )

    lo, hi = -52.2, -45.9
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.text(-50.7, -46.8, "Overestimation:\npuckering relief\n(CRN, Ih/Ic)", fontsize=7.9, color="#8c564b", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#fff7ec", ec="#8c564b", alpha=0.85))
    ax.text(-47.6, -50.1, "Underestimation:\nplanar 4/6 cancellation\n(SOD, SGT, DDR, HS3)", fontsize=7.9, color="#6a3d9a", ha="center",
            bbox=dict(boxstyle="round,pad=0.25", fc="#f2f0f7", ec="#6a3d9a", alpha=0.85))

    ax.set_xlabel(r"Actual mW $E^0$ (kJ mol$^{-1}$)")
    ax.set_ylabel(r"FK-trained 1p $S_{\mathrm{bih}}(\infty)$ Prediction (kJ mol$^{-1}$)")
    ax.set_title("(b) Zero-Refit Diagnostic Across All Non-FK Phases")
    ax.grid(alpha=0.3)

    # --- Panel (c): Multi-site WWW 4/7-ring defects across 4 FK hosts (16 distinct sites, matched supercells) ---
    ax = axes[2]
    hosts = ["CS1", "CS2", "TS1", "HS1"]
    host_disp = {"CS1": "CS-I", "CS2": "CS-II", "TS1": "TS-I", "HS1": "HS-I"}
    x = np.arange(len(hosts))
    w = 0.34

    act_means = [multi[h]["e_def_mean_kj"] for h in hosts]
    act_sds = [multi[h]["e_def_sd_kj"] for h in hosts]
    b4_means = [float(np.mean([d["pred_e_def_kj"]["M3_Biharmonic_xi4_1p"] for d in multi[h]["defects"]])) for h in hosts]
    b4_sds = [float(np.std([d["pred_e_def_kj"]["M3_Biharmonic_xi4_1p"] for d in multi[h]["defects"]], ddof=1)) if len(multi[h]["defects"]) > 1 else 0.0 for h in hosts]

    ax.bar(x - w / 2, act_means, w, yerr=act_sds, capsize=4, color="#3182bd", alpha=0.85, label="Actual mW $E_{\\mathrm{def}}$ (mean $\\pm$ SD)")
    ax.bar(x + w / 2, b4_means, w, yerr=b4_sds, capsize=4, color="#ff7f0e", alpha=0.85, label=r"Planar 1p $S_{\mathrm{bih}}(\xi=4)$ pred.")

    # Overlay individual distinct sites as jittered dots
    rng = np.random.default_rng(7)
    for i, h in enumerate(hosts):
        vals = [d["e_def_kj"] for d in multi[h]["defects"]]
        jit = rng.uniform(-0.07, 0.07, size=len(vals))
        ax.scatter(np.full(len(vals), i - w / 2) + jit, vals, color="k", s=18, zorder=7, alpha=0.75)
        ax.text(i - w / 2, max(vals) + 7, f"{act_means[i]:.1f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold", color="#08519c")
        ax.text(i + w / 2, b4_means[i] + b4_sds[i] + 6, f"{b4_means[i]:.0f}", ha="center", va="bottom", fontsize=8.0, color="#a63603")

    ax.axhline(57.8, color="#08519c", ls=":", lw=1.2)
    ax.text(
        3.52, 344,
        "16 sites ($N_w=2560$–$3672$): $57.8 \\pm 4.3$ kJ/def\n"
        "7-ring puckering: $z_{\\mathrm{rms}} = 0.38$–$0.66$ Å\n"
        "(FK host 5/6-rings: $0.04$ Å; cell $\\Delta \\leq 1.0\\%$)",
        ha="right", va="top", fontsize=7.4,
        bbox=dict(boxstyle="round,pad=0.28", fc="#f7fbff", ec="#3182bd", alpha=0.94),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([f"{host_disp[h]}\n($n={multi[h]['n_distinct']}$)" for h in hosts], fontsize=8.8)
    ax.set_ylabel(r"Defect formation energy $E_{\mathrm{def}}$ (kJ mol$^{-1}$ / defect)")
    ax.set_title("(c) Multi-Site WWW Defects (Matched Supercells)")
    ax.set_ylim(0, 358)
    ax.grid(axis="y", alpha=0.3)
    ax.legend(fontsize=7.3, loc="upper left", framealpha=0.94)

    fig.tight_layout()
    out_png = FIGS / "nonyk_kink_extrapolation.png"
    fig.savefig(out_png, dpi=220)
    print(f"Saved Figure 2 to {out_png}")


if __name__ == "__main__":
    main()
