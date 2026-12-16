#!/usr/bin/env python3
"""Self-contained Phase 1 benchmark suite reading strictly from `data/fk_qc_full_catalog.json`.

Evaluates:
  - Spectral order sweep m in {-1, 0, 1, 2, 3, 4} and screening length xi sweep
    with 5,000-sample bootstrap 95% confidence intervals for E^0 and dE_excess.
  - Full disclosure of ALL candidate models:
      * 30-VOP baseline (local)
      * Minimal biharmonic/harmonic hierarchy (1p to 6p, including nested-CV xi selection)
      * Complete exploratory suite A1-A4, B1-B4, C1-C2 (no cherry-picking)
  - Metrics for each model on mW_74, TIP4P_75, and TIP4P_74_noS52:
      * Train RMSE, R^2
      * Analytic LOO-CV RMSE, LOO-R^2 (Q^2), and true LOO error on TS-I
      * Nested LOO-CV RMSE (alpha re-selected inside each fold)
      * 14-Group Leave-One-Group-Out (LOGO) CV RMSE (VOP-clustered families)
      * Held-out large-cell quasicrystal approximants:
          Cockayne 10-fold (L3, L3b, L5; N_w = 1272-3328)
          Stampfli 12-fold (sq1, tr1_0def, S1_0def, S1_alt; N_w = 1284-9584)

Outputs `data/fk_benchmarks_full.json`.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

ALPHAS = (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0)


def fit_ridge_single_alpha(X: np.ndarray, y: np.ndarray, alpha: float) -> tuple[np.ndarray, float, np.ndarray, np.ndarray]:
    """Fit centered standardized Ridge regression for one alpha; return (w_orig, intercept, y_hat, H_diag)."""
    n, p = X.shape
    xm = X.mean(axis=0)
    ym = float(y.mean())
    Xc = X - xm
    yc = y - ym
    xs = Xc.std(axis=0)
    xs_safe = np.where(xs > 1e-14, xs, 1.0)
    Xs = Xc / xs_safe

    if alpha == 0.0:
        U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
        tol = max(n, p) * np.finfo(float).eps * (s[0] if len(s) else 1.0)
        keep = s > tol
        s_inv = np.where(keep, 1.0 / np.where(keep, s, 1.0), 0.0)
        w_s = (Vt.T * s_inv) @ (U.T @ yc)
        H_diag = np.sum(U[:, keep] ** 2, axis=1)
    else:
        A_inv = np.linalg.inv(Xs.T @ Xs + alpha * np.eye(p))
        w_s = A_inv @ (Xs.T @ yc)
        H_diag = np.sum((Xs @ A_inv) * Xs, axis=1)

    y_hat = ym + Xs @ w_s
    w_orig = w_s / xs_safe
    intercept = float(ym - xm @ w_orig)
    return w_orig, intercept, y_hat, H_diag


def fit_ridge_loocv(X: np.ndarray, y: np.ndarray, alphas: tuple[float, ...] = ALPHAS) -> dict:
    ym = float(y.mean())
    ss_tot = float(np.sum((y - ym) ** 2))
    best = None
    for a in alphas:
        w, b, y_hat, H_diag = fit_ridge_single_alpha(X, y, a)
        resid = y - y_hat
        if np.any(H_diag > 1.0 - 1e-9):
            loo_rmse = float("inf")
            loo_resid = np.full_like(resid, np.inf)
        else:
            loo_resid = resid / (1.0 - H_diag)
            loo_rmse = float(np.sqrt(np.mean(loo_resid ** 2)))
        if best is None or loo_rmse < best["loo_rmse_kj"]:
            train_rmse = float(np.sqrt(np.mean(resid ** 2)))
            r2 = float(1.0 - np.sum(resid ** 2) / ss_tot)
            q2 = float(1.0 - np.sum(loo_resid ** 2) / ss_tot) if np.isfinite(loo_rmse) else float("-inf")
            best = {
                "alpha": a,
                "train_rmse_j": train_rmse * 1000.0,
                "loo_rmse_kj": loo_rmse,
                "loo_rmse_j": loo_rmse * 1000.0,
                "r2": r2,
                "q2": q2,
                "w": w,
                "intercept": b,
                "y_hat": y_hat,
                "loo_resid": loo_resid,
            }
    return best


def nested_loocv_rmse(X: np.ndarray, y: np.ndarray, alphas: tuple[float, ...] = ALPHAS) -> float:
    n = len(y)
    errs = np.zeros(n, dtype=float)
    for i in range(n):
        mask = np.ones(n, dtype=bool)
        mask[i] = False
        sub = fit_ridge_loocv(X[mask], y[mask], alphas)
        pred = sub["intercept"] + float(X[i] @ sub["w"])
        errs[i] = pred - y[i]
    return float(np.sqrt(np.mean(errs ** 2))) * 1000.0


def group_logo_cv_rmse(X: np.ndarray, y: np.ndarray, groups: np.ndarray, alphas: tuple[float, ...] = ALPHAS) -> tuple[float, float]:
    """Leave-One-Group-Out CV (selecting alpha strictly inside each training fold)."""
    n = len(y)
    errs = np.zeros(n, dtype=float)
    for g in np.unique(groups):
        test_mask = groups == g
        tr_mask = ~test_mask
        sub = fit_ridge_loocv(X[tr_mask], y[tr_mask], alphas)
        preds = sub["intercept"] + X[test_mask] @ sub["w"]
        errs[test_mask] = preds - y[test_mask]
    rmse_j = float(np.sqrt(np.mean(errs ** 2))) * 1000.0
    ym = float(y.mean())
    q2_group = float(1.0 - np.sum(errs ** 2) / np.sum((y - ym) ** 2))
    return rmse_j, q2_group


def nested_xi_biharmonic_cv(rows: list[dict], y: np.ndarray, groups: np.ndarray) -> dict:
    """Strictly nested CV where screening length xi in {1, 2, 4, 8, inf} for 1-parameter S_bih(xi)
    is selected inside each LOO and LOGO fold (zero selection bias)."""
    xi_cols = ["s_bih_xi1.0", "s_bih_xi2.0", "s_bih_xi4.0", "s_bih_xi8.0", "s_bih_inf"]
    X_all = np.array([[r[c] for c in xi_cols] for r in rows], dtype=float)
    n = len(y)

    # Nested LOO
    loo_errs = np.zeros(n, dtype=float)
    chosen_loo = []
    for i in range(n):
        m = np.ones(n, dtype=bool)
        m[i] = False
        best_c = min(range(len(xi_cols)), key=lambda j: fit_ridge_loocv(X_all[m, j:j+1], y[m], (0.0,))["loo_rmse_kj"])
        chosen_loo.append(xi_cols[best_c])
        fit = fit_ridge_loocv(X_all[m, best_c:best_c+1], y[m], (0.0,))
        loo_errs[i] = (fit["intercept"] + float(X_all[i, best_c] * fit["w"][0])) - y[i]

    # Nested LOGO
    logo_errs = np.zeros(n, dtype=float)
    for g in np.unique(groups):
        tm = groups == g
        trm = ~tm
        best_c = min(range(len(xi_cols)), key=lambda j: fit_ridge_loocv(X_all[trm, j:j+1], y[trm], (0.0,))["loo_rmse_kj"])
        fit = fit_ridge_loocv(X_all[trm, best_c:best_c+1], y[trm], (0.0,))
        logo_errs[tm] = (fit["intercept"] + X_all[tm, best_c] * fit["w"][0]) - y[tm]

    ym = float(y.mean())
    ss = float(np.sum((y - ym) ** 2))
    return {
        "nested_loo_rmse_j": float(np.sqrt(np.mean(loo_errs ** 2))) * 1000.0,
        "nested_loo_q2": float(1.0 - np.sum(loo_errs ** 2) / ss),
        "nested_logo_rmse_j": float(np.sqrt(np.mean(logo_errs ** 2))) * 1000.0,
        "nested_logo_q2": float(1.0 - np.sum(logo_errs ** 2) / ss),
    }


def bootstrap_corr_ci(x: np.ndarray, y: np.ndarray, n_boot: int = 5000, seed: int = 42) -> dict:
    r0 = float(np.corrcoef(x, y)[0, 1])
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n_boot, len(x)))
    xb = x[idx]
    yb = y[idx]
    xm = xb.mean(axis=1, keepdims=True)
    ym = yb.mean(axis=1, keepdims=True)
    num = np.sum((xb - xm) * (yb - ym), axis=1)
    den = np.sqrt(np.sum((xb - xm) ** 2, axis=1) * np.sum((yb - ym) ** 2, axis=1))
    rb = num / np.where(den > 1e-15, den, 1.0)
    lo, hi = np.percentile(rb, [2.5, 97.5])
    return {"r": r0, "ci95_lo": float(lo), "ci95_hi": float(hi)}


def make_vop_groups(rows: list[dict], all_vops: list[str], threshold: float = 0.25) -> np.ndarray:
    V = np.array([[r["vop_fracs"].get(v, 0.0) for v in all_vops] for r in rows], dtype=float)
    Z = linkage(pdist(V, metric="euclidean"), method="average")
    return fcluster(Z, t=threshold, criterion="distance")


def main() -> None:
    rows = json.loads((DATA / "fk_qc_full_catalog.json").read_text(encoding="utf-8"))
    fk_all = [r for r in rows if r["family"] == "FK_catalog"]
    qc_rows = [r for r in rows if r["family"] != "FK_catalog"]

    all_vops = sorted(fk_all[0]["vop_fracs"].keys())
    active_vops = [v for v in all_vops if any(r["vop_fracs"].get(v, 0.0) > 0 for r in fk_all)]
    assert len(active_vops) == 30, f"Expected 30 active VOPs, got {len(active_vops)}"

    datasets = [
        ("mW_74", [r for r in fk_all if r["mw_4coord"]], "mw_e0", "mw_e_yk", "mw_de_excess"),
        ("TIP4P_75", [r for r in fk_all if r["t4_e0"] is not None], "t4_e0", "t4_e_yk", "t4_de_excess"),
        ("TIP4P_74_noS52", [r for r in fk_all if r["t4_e0"] is not None and r["name"] != "Struct52"], "t4_e0", "t4_e_yk", "t4_de_excess"),
    ]

    # 1. Spectral order & screening-length correlations with bootstrap 95% CIs
    corr_cols = [
        "s_grad", "s_loc",
        "s_el_xi0.5", "s_el_xi1.0", "s_el_xi2.0", "s_el_xi4.0", "s_el_xi8.0", "s_el_inf",
        "s_bih_xi1.0", "s_bih_xi2.0", "s_bih_xi4.0", "s_bih_xi8.0", "s_bih_inf",
        "s_tri_inf", "s_quad_inf",
        "c_kappa_d1", "c_kappa_d2", "c_kappa_d3", "c_kappa_d4", "c_kappa_d5", "c_kappa_d6",
        "q_diff", "s_glob",
    ]
    correlations = {}
    for dsn, tr, e_col, _, ex_col in datasets:
        ev = np.array([r[e_col] for r in tr], dtype=float)
        exv = np.array([r[ex_col] for r in tr], dtype=float)
        correlations[dsn] = {}
        for c in corr_cols:
            xv = np.array([r[c] for r in tr], dtype=float)
            correlations[dsn][c] = {
                "e0": bootstrap_corr_ci(xv, ev),
                "de_excess": bootstrap_corr_ci(xv, exv),
            }

    # 2. Full candidate model suite (primary spectral hierarchy + complete exploratory models)
    feature_sets = {
        # Baseline
        "Baseline_VOP30": ("raw", "baseline", lambda r: [r["vop_fracs"].get(v, 0.0) for v in active_vops]),
        # Clean Biharmonic / Harmonic Spectral Hierarchy
        "M1_Harmonic_1p": ("raw", "primary", lambda r: [r["s_el_inf"]]),
        "M2_Biharmonic_1p": ("raw", "primary", lambda r: [r["s_bih_inf"]]),
        "M3_Biharmonic_xi4_1p": ("raw", "primary", lambda r: [r["s_bih_xi4.0"]]),
        "M4_Bih_Harm_2p": ("raw", "primary", lambda r: [r["s_bih_inf"], r["s_el_inf"]]),
        "M5_Bih4_Loc_qdiff_3p": ("raw", "primary", lambda r: [r["s_bih_xi4.0"], r["s_loc"], r["q_diff"]]),
        "M6_ReggeGreen_4p": ("raw", "primary", lambda r: [r["s_el_inf"], r["s_el_xi2.0"], r["s_loc"], r["s_grad"]]),
        "M7_ReggeGreen_5p": ("raw", "primary", lambda r: [r["s_el_inf"], r["s_el_xi2.0"], r["s_loc"], r["s_grad"], r["q_diff"]]),
        "M8_ReggeGreen_6p": ("raw", "primary", lambda r: [r["s_el_inf"], r["s_el_xi2.0"], r["s_loc"], r["s_grad"], r["q_diff"], r["s_glob"]]),
        # Complete exploratory variants (full disclosure per M2)
        "A1_Regge_4param": ("raw", "exploratory", lambda r: [r["s_glob"], r["s_loc"], r["s_el_xi2.0"], r["mean_adj6"]]),
        "A2_Regge_6param": ("raw", "exploratory", lambda r: [r["q_diff"], r["s_glob"], r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["s_el_xi2.0"]]),
        "A3_Regge_GreenMulti_10p": ("raw", "exploratory", lambda r: [
            r["q_diff"], r["s_glob"], r["s_loc"], r["s_loc_skew"],
            r["f_m6_2"], r["f_m6_3"], r["mean_opp6"],
            r["s_grad"], r["s_el_xi2.0"], r["s_el_inf"],
        ]),
        "A4_Regge_ShellCorr_10p": ("raw", "exploratory", lambda r: [
            r["q_diff"], r["s_glob"], r["s_loc"], r["f_m6_2"], r["f_m6_3"],
            r["mean_opp6"], r["c_kappa_d1"], r["c_kappa_d2"], r["c_kappa_d3"], r["c_kappa_d4"],
        ]),
        "B1_YK_plus_Regge_4p": ("yk_resid", "exploratory", lambda r: [r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["s_el_xi2.0"]]),
        "B2_YK_plus_Regge_8p": ("yk_resid", "exploratory", lambda r: [
            r["s_loc"], r["s_loc_skew"], r["f_m6_2"], r["f_m6_3"],
            r["mean_opp6"], r["s_grad"], r["s_el_xi2.0"], r["s_el_inf"],
        ]),
        "B3_YK_plus_ShellCorr_8p": ("yk_resid", "exploratory", lambda r: [
            r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["mean_opp6"],
            r["c_kappa_d1"], r["c_kappa_d2"], r["c_kappa_d3"], r["c_kappa_d4"],
        ]),
        "B4_YK_plus_ReggeAdj_9p": ("yk_resid", "exploratory", lambda r: [
            r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["mean_opp6"],
            r["s_el_xi1.0"], r["s_el_xi4.0"], r["s_el_inf"],
            r["s_el_adj_xi1.0"], r["s_el_adj_xi4.0"],
        ]),
        "C1_VOP30_plus_Regge4": ("raw", "exploratory", lambda r: [r["vop_fracs"].get(v, 0.0) for v in active_vops]
            + [r["f_m6_2"], r["f_m6_3"], r["s_el_xi2.0"], r["s_el_inf"]]),
        "C2_VOP30_plus_ShellCorr": ("raw", "exploratory", lambda r: [r["vop_fracs"].get(v, 0.0) for v in active_vops]
            + [r["f_m6_2"], r["f_m6_3"], r["mean_opp6"], r["c_kappa_d1"], r["c_kappa_d2"], r["c_kappa_d3"], r["c_kappa_d4"]]),
    }

    benchmarks = {}
    nested_xi_summary = {}
    group_info = {}

    for dsn, tr, e_col, yk_col, _ in datasets:
        y_raw = np.array([r[e_col] for r in tr], dtype=float)
        y_yk = np.array([r[yk_col] for r in tr], dtype=float)
        groups = make_vop_groups(tr, all_vops, threshold=0.25)
        n_groups = int(len(np.unique(groups)))
        group_info[dsn] = {"n_groups": n_groups, "threshold": 0.25}
        nested_xi_summary[dsn] = nested_xi_biharmonic_cv(tr, y_raw, groups)

        ts1_idx = next(i for i, r in enumerate(tr) if r["name"] == "TS1")
        print(f"\n================ {dsn} (N={len(tr)}, LOGO groups={n_groups}) ================")
        print(
            f"  Nested-xi 1p S_bih: LOO={nested_xi_summary[dsn]['nested_loo_rmse_j']:.1f} "
            f"(Q2={nested_xi_summary[dsn]['nested_loo_q2']:.3f}), "
            f"LOGO={nested_xi_summary[dsn]['nested_logo_rmse_j']:.1f} "
            f"(Q2={nested_xi_summary[dsn]['nested_logo_q2']:.3f})"
        )

        ds_out = {}
        for mname, (mode, tier, feat_fn) in feature_sets.items():
            X = np.array([feat_fn(r) for r in tr], dtype=float)
            y_target = y_raw if mode == "raw" else (y_raw - y_yk)
            # For 1-parameter models, allow pure OLS (alpha=0) and full grid; report exact OLS too
            alphas_use = (0.0,) if X.shape[1] == 1 else ALPHAS
            fit = fit_ridge_loocv(X, y_target, alphas_use)
            n_loo = nested_loocv_rmse(X, y_target, alphas_use)
            logo_rmse, logo_q2 = group_logo_cv_rmse(X, y_target, groups, alphas_use)

            # True LOO error on TS-I (pred - actual)
            ts1_loo_err_j = float(-fit["loo_resid"][ts1_idx] * 1000.0)
            ts1_tr_err_j = float((fit["y_hat"][ts1_idx] - y_target[ts1_idx]) * 1000.0)

            # Evaluate held-out QC approximants (pred - actual in J/mol)
            qc_errs = {}
            for qr in qc_rows:
                if qr[e_col] is None:
                    continue
                xq = np.array(feat_fn(qr), dtype=float)
                pred_t = fit["intercept"] + float(xq @ fit["w"])
                pred_e = pred_t if mode == "raw" else (qr[yk_col] + pred_t)
                qc_errs[qr["name"]] = float((pred_e - qr[e_col]) * 1000.0)

            cock_mae = float(np.mean([abs(qc_errs[k]) for k in ("L3", "L3b", "L5") if k in qc_errs]))
            stamp_mae = float(np.mean([abs(qc_errs[k]) for k in ("sq1", "tr1_0def", "S1_0def", "S1_alt") if k in qc_errs]))

            print(
                f"  {mname:24s} | p={X.shape[1]:2d} | LOO={fit['loo_rmse_j']:5.1f} (nLOO={n_loo:5.1f}) "
                f"| Q2={fit['q2']:.3f} R2={fit['r2']:.3f} | LOGO={logo_rmse:5.1f} | "
                f"TS1(LOO)={ts1_loo_err_j:+6.1f} | Cock={cock_mae:5.1f} | Stamp={stamp_mae:5.1f}"
            )
            ds_out[mname] = {
                "tier": tier,
                "mode": mode,
                "n_features": int(X.shape[1]),
                "alpha": fit["alpha"],
                "train_rmse_j": fit["train_rmse_j"],
                "loo_rmse_j": fit["loo_rmse_j"],
                "nested_loo_rmse_j": n_loo,
                "logo_rmse_j": logo_rmse,
                "logo_q2": logo_q2,
                "r2": fit["r2"],
                "q2": fit["q2"],
                "ts1_train_err_j": ts1_tr_err_j,
                "ts1_loo_err_j": ts1_loo_err_j,
                "cockayne_mae_j": cock_mae,
                "stampfli_mae_j": stamp_mae,
                "qc_errs_j": qc_errs,
                "w": fit["w"].tolist(),
                "intercept": fit["intercept"],
                "y_hat": fit["y_hat"].tolist(),
            }
        benchmarks[dsn] = ds_out

    out = {
        "group_cv_info": group_info,
        "nested_xi_biharmonic": nested_xi_summary,
        "correlations": correlations,
        "benchmarks": benchmarks,
    }
    (DATA / "fk_benchmarks_full.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved complete benchmark results to {DATA / 'fk_benchmarks_full.json'}.")


if __name__ == "__main__":
    main()
