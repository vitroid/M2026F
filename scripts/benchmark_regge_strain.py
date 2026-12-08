#!/usr/bin/env python3
"""Benchmark discrete Regge curvature & disclination-line elastic strain descriptors
against the 30-parameter VOP baseline across all 75 unique Frank-Kasper (FK) clathrate
hydrates and held-out 10-fold (Cockayne) / 12-fold (Stampfli) quasicrystal approximants.

Reads relaxed structure coordinates and energies from `../vdwp+vop`.
Outputs descriptor tables, LOO-CV / held-out QC benchmarks, and diagnostic metrics to
`data/regge_strain_benchmark.json` and `data/regge_strain_catalog.csv`.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter, deque
from pathlib import Path

import networkx as nx
import numpy as np
import pairlist as pl
from cycless.cycles import cycles_iter
from scipy import sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent.parent
VOP_ROOT = ROOT.parent / "vdwp+vop"
DATA_OUT = ROOT / "data"
DATA_OUT.mkdir(parents=True, exist_ok=True)

THETA_T = math.acos(1.0 / 3.0)  # Regular tetrahedron dihedral angle (rad) ~ 70.5288 deg
Q0 = 2.0 * math.pi / THETA_T    # Ideal Coxeter average ring size ~ 5.10430


def delta_q(q: int) -> float:
    """Regge deficit angle (rad) around a q-membered water ring."""
    return (Q0 - q) * THETA_T


def read_lmp_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Read triclinic box matrix H3 (columns = a, b, c) and Cartesian coords X (N, 3) from LAMMPS data."""
    lines = path.read_text(encoding="utf-8").splitlines()
    xlo = xhi = ylo = yhi = zlo = zhi = xy = xz = yz = 0.0
    nat = 0
    ast = -1
    for i, line in enumerate(lines):
        s = line.strip()
        if s.endswith("atoms"):
            nat = int(s.split()[0])
        elif "xlo xhi" in s:
            xlo, xhi = map(float, s.split()[:2])
        elif "ylo yhi" in s:
            ylo, yhi = map(float, s.split()[:2])
        elif "zlo zhi" in s:
            zlo, zhi = map(float, s.split()[:2])
        elif "xy xz yz" in s:
            xy, xz, yz = map(float, s.split()[:3])
        elif s.startswith("Atoms"):
            ast = i + 2
            break
    H3 = np.array(
        [[xhi - xlo, xy, xz], [0.0, yhi - ylo, yz], [0.0, 0.0, zhi - zlo]],
        dtype=float,
    )
    X = np.zeros((nat, 3), dtype=float)
    for line in lines[ast:]:
        tok = line.split()
        if not tok:
            continue
        if tok[0][0].isalpha():
            break
        idx = int(tok[0]) - 1
        X[idx] = [float(tok[2]) - xlo, float(tok[3]) - ylo, float(tok[4]) - zlo]
    return H3, X


def build_periodic_hbond_graph(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> tuple[nx.Graph, np.ndarray, np.ndarray]:
    """Build 4-coordinated periodic H-bond graph, replicating small boxes so min height >= 13.5 A."""
    H3_inv = np.linalg.inv(H3)
    heights = 1.0 / np.linalg.norm(H3_inv, axis=1)
    reps = [max(1, int(math.ceil(13.5 / h))) for h in heights]
    if reps != [1, 1, 1]:
        rx, ry, rz = reps
        X_list = []
        for ix in range(rx):
            for iy in range(ry):
                for iz in range(rz):
                    shift = H3 @ np.array([ix, iy, iz], dtype=float)
                    X_list.append(X + shift[None, :])
        X = np.vstack(X_list)
        H3 = H3.copy()
        H3[:, 0] *= rx
        H3[:, 1] *= ry
        H3[:, 2] *= rz
        H3_inv = np.linalg.inv(H3)

    S = (H3_inv @ X.T).T % 1.0
    N = len(X)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i, j, _ in pl.pairs_iter(S, rcut, H3.T):
        G.add_edge(int(i), int(j))
    return G, H3, X


def extract_regge_descriptors(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> dict:
    """Compute exact topological Regge curvature, 6-ring incidence, and graph Green's function descriptors."""
    G, H3_rep, X_rep = build_periodic_hbond_graph(H3, X, rcut=rcut)
    N = G.number_of_nodes()
    degs = [G.degree(i) for i in range(N)]
    if min(degs) != 4 or max(degs) != 4:
        # Try slightly tighter/looser cutoff if needed
        for rc in (3.15, 3.25, 3.45, 3.55):
            G, H3_rep, X_rep = build_periodic_hbond_graph(H3, X, rcut=rc)
            N = G.number_of_nodes()
            degs = [G.degree(i) for i in range(N)]
            if min(degs) == 4 and max(degs) == 4:
                break
        else:
            return {"ok": False, "reason": f"not_4coord(min={min(degs)},max={max(degs)})"}

    # Extract all minimal 5- and 6-membered rings
    cycles = [tuple(c) for c in cycles_iter(G, maxsize=6)]
    q_counts = Counter(len(c) for c in cycles)
    n_rings = len(cycles)
    q_bar = sum(len(c) for c in cycles) / n_rings
    f_6ring = q_counts[6] / n_rings
    s_glob = (q_bar - Q0) ** 2

    # Per-vertex ring counts (each water has 6 angles -> 6 rings in pure FK)
    n_rings_v = np.zeros(N, dtype=int)
    n6_v = np.zeros(N, dtype=int)
    kappa_v = np.zeros(N, dtype=float)

    # Per-edge (H-bond) 6-ring multiplicity m6(e) in {0, 1, 2, 3}
    edge_m6: dict[tuple[int, int], int] = {
        (min(u, v), max(u, v)): 0 for u, v in G.edges()
    }
    edge_m_tot: dict[tuple[int, int], int] = {
        (min(u, v), max(u, v)): 0 for u, v in G.edges()
    }

    for cyc in cycles:
        q = len(cyc)
        dq = delta_q(q)
        for idx, u in enumerate(cyc):
            n_rings_v[u] += 1
            kappa_v[u] += dq
            if q == 6:
                n6_v[u] += 1
            v = cyc[(idx + 1) % q]
            e = (u, v) if u < v else (v, u)
            edge_m_tot[e] += 1
            if q == 6:
                edge_m6[e] += 1

    # Average deficit angle per angle at vertex i
    kappa_v /= np.maximum(n_rings_v, 1)
    kappa_bar = float(np.mean(kappa_v))
    kappa_c = kappa_v - kappa_bar

    # Local curvature moments
    s_loc = float(np.mean(kappa_c ** 2))
    s_loc_skew = float(np.mean(kappa_c ** 3))
    s_loc_kurt = float(np.mean(kappa_c ** 4))

    # Vertex n6 distribution (fractions for n6 = 0, 1, 2, 3, >=4)
    n6_hist = Counter(int(x) for x in n6_v)
    f_n6 = {k: n6_hist.get(k, 0) / N for k in range(5)}
    f_n6_ge4 = sum(v for k, v in n6_hist.items() if k >= 4) / N

    # Bond-level 6-ring multiplicity m6(e) in {0, 1, 2, 3}
    n_edges = len(edge_m6)
    m6_vals = np.fromiter(edge_m6.values(), dtype=float, count=n_edges)
    m6_hist = Counter(int(x) for x in m6_vals)
    f_m6 = {k: m6_hist.get(k, 0) / n_edges for k in range(4)}
    var_m6 = float(np.var(m6_vals))

    # Vertex-level adjacent vs opposite 6-ring pair indicator:
    # At each vertex i, how many incident edges have m6(e) >= 2 (adjacent 6-rings sharing an H-bond)?
    v_adj6 = np.zeros(N, dtype=int)
    for (u, v), m6 in edge_m6.items():
        if m6 >= 2:
            # Number of pairs of 6-rings sharing edge (u,v) is m6*(m6-1)//2
            pairs = m6 * (m6 - 1) // 2
            v_adj6[u] += pairs
            v_adj6[v] += pairs
    # Total 6-ring pairs at vertex i is n6*(n6-1)//2; opposite pairs = total - adjacent
    v_tot6_pairs = n6_v * (n6_v - 1) // 2
    v_opp6 = v_tot6_pairs - v_adj6
    mean_adj6 = float(np.mean(v_adj6))
    mean_opp6 = float(np.mean(v_opp6))

    # Sparse Graph Laplacian L = 4*I - A
    rows, cols = [], []
    for u, v in G.edges():
        rows.extend([u, v])
        cols.extend([v, u])
    A = sparse.csr_matrix((np.ones(len(rows), dtype=float), (rows, cols)), shape=(N, N))
    L = sparse.diags(np.full(N, 4.0), format="csr") - A

    # Dirichlet (gradient) energy: (1/N) * kappa_c^T L kappa_c
    s_grad = float(kappa_c @ (L @ kappa_c)) / N

    # Screened Graph Green's function elastic energy: (1/N) * kappa_c^T (L + xi^-2 I)^-1 kappa_c
    # Note: for zero-mean kappa_c, L is SPD on the orthogonal complement of 1.
    # For small xi^-2 = 1e-6 we also approximate the unscreened pseudoinverse L^+.
    s_el = {}
    for label, inv_xi2 in [
        ("xi0.5", 4.0),
        ("xi1.0", 1.0),
        ("xi2.0", 0.25),
        ("xi4.0", 0.0625),
        ("xi8.0", 0.015625),
        ("inf", 1e-6),
    ]:
        M = L + sparse.diags(np.full(N, inv_xi2), format="csr")
        sol = spsolve(M, kappa_c)
        # Project out any tiny constant drift
        sol -= np.mean(sol)
        s_el[label] = float(kappa_c @ sol) / N

    # Also compute screened Green's function for the bond-crowding field v_adj6_c
    adj_c = v_adj6.astype(float) - float(np.mean(v_adj6))
    s_el_adj = {}
    for label, inv_xi2 in [("xi1.0", 1.0), ("xi2.0", 0.25), ("xi4.0", 0.0625)]:
        M = L + sparse.diags(np.full(N, inv_xi2), format="csr")
        sol = spsolve(M, adj_c)
        sol -= np.mean(sol)
        s_el_adj[label] = float(adj_c @ sol) / N

    # Exact shell-by-shell curvature pair correlations C_kappa(d) for d = 1, 2, 3, 4
    # Use sparse adjacency powers with shortest-path masks (exact & fast via BFS up to depth 4)
    adj_list = [list(G.neighbors(i)) for i in range(N)]
    c_kappa = {1: 0.0, 2: 0.0, 3: 0.0, 4: 0.0}
    c_kappa_counts = {1: 0, 2: 0, 3: 0, 4: 0}
    # For N <= 5000 this BFS is very fast (~0.1-0.5s)
    for src in range(N):
        kc_src = kappa_c[src]
        visited = {src}
        frontier = [src]
        for d in range(1, 5):
            nxt = []
            s_val = 0.0
            for u in frontier:
                for w in adj_list[u]:
                    if w not in visited:
                        visited.add(w)
                        nxt.append(w)
                        s_val += kappa_c[w]
            if nxt:
                c_kappa[d] += kc_src * (s_val / len(nxt))
                c_kappa_counts[d] += 1
            frontier = nxt
    for d in range(1, 5):
        c_kappa[d] /= max(c_kappa_counts[d], 1)

    return {
        "ok": True,
        "n_waters_rep": N,
        "min_rings_per_water": int(np.min(n_rings_v)),
        "max_rings_per_water": int(np.max(n_rings_v)),
        "q_bar": q_bar,
        "q_diff": q_bar - Q0,
        "f_6ring": f_6ring,
        "s_glob": s_glob,
        "kappa_bar": kappa_bar,
        "s_loc": s_loc,
        "s_loc_skew": s_loc_skew,
        "s_loc_kurt": s_loc_kurt,
        "f_n6_0": f_n6[0],
        "f_n6_1": f_n6[1],
        "f_n6_2": f_n6[2],
        "f_n6_3": f_n6[3],
        "f_n6_ge4": f_n6_ge4,
        "f_m6_0": f_m6[0],
        "f_m6_1": f_m6[1],
        "f_m6_2": f_m6[2],
        "f_m6_3": f_m6[3],
        "var_m6": var_m6,
        "mean_adj6": mean_adj6,
        "mean_opp6": mean_opp6,
        "s_grad": s_grad,
        **{f"s_el_{k}": v for k, v in s_el.items()},
        **{f"s_el_adj_{k}": v for k, v in s_el_adj.items()},
        **{f"c_kappa_d{d}": c_kappa[d] for d in range(1, 5)},
    }


def fit_ridge_loocv(X: np.ndarray, y: np.ndarray, alphas: list[float]) -> dict:
    """Centered Ridge regression with exact analytic LOO-CV (hat matrix formula)."""
    n, p = X.shape
    x_mean = X.mean(axis=0)
    y_mean = y.mean()
    Xc = X - x_mean
    yc = y - y_mean

    # Standardize columns for fair Ridge penalty
    x_std = Xc.std(axis=0)
    x_std_safe = np.where(x_std > 1e-14, x_std, 1.0)
    Xs = Xc / x_std_safe

    best = None
    for alpha in alphas:
        if alpha == 0.0:
            # SVD minimum-norm OLS
            U, s, Vt = np.linalg.svd(Xs, full_matrices=False)
            tol = max(n, p) * np.finfo(float).eps * (s[0] if len(s) else 1.0)
            s_inv = np.where(s > tol, 1.0 / s, 0.0)
            w_s = (Vt.T * s_inv) @ (U.T @ yc)
            H_diag = np.sum((U[:, s > tol]) ** 2, axis=1)
        else:
            A_mat = Xs.T @ Xs + alpha * np.eye(p)
            A_inv = np.linalg.inv(A_mat)
            w_s = A_inv @ (Xs.T @ yc)
            H_diag = np.sum((Xs @ A_inv) * Xs, axis=1)

        y_hat = y_mean + Xs @ w_s
        resid = y - y_hat
        train_rmse = float(np.sqrt(np.mean(resid ** 2)))
        r2 = float(1.0 - np.sum(resid ** 2) / np.sum((y - y_mean) ** 2))

        denom = np.maximum(1.0 - H_diag, 1e-12)
        loo_resid = resid / denom
        # Check if any leverage ~ 1 (rank-deficient exact leave-out)
        if np.any(H_diag > 1.0 - 1e-9):
            loo_rmse = float("inf")
        else:
            loo_rmse = float(np.sqrt(np.mean(loo_resid ** 2)))

        if best is None or loo_rmse < best["loo_rmse_kj"]:
            w_orig = w_s / x_std_safe
            intercept = float(y_mean - x_mean @ w_orig)
            best = {
                "alpha": alpha,
                "train_rmse_kj": train_rmse,
                "train_rmse_j": train_rmse * 1000.0,
                "loo_rmse_kj": loo_rmse,
                "loo_rmse_j": loo_rmse * 1000.0,
                "r2": r2,
                "w": w_orig,
                "intercept": intercept,
                "y_hat": y_hat,
                "loo_resid": loo_resid,
            }
    return best


def main() -> None:
    t0 = time.time()

    # 1. Load mW and TIP4P/Ice FK catalogs
    mw_cat = json.loads((VOP_ROOT / "results/step3/fk_catalog_mw.json").read_text(encoding="utf-8"))
    t4_cat = json.loads((VOP_ROOT / "results/step3/fk_catalog_tip4pice.json").read_text(encoding="utf-8"))
    t4_by_name = {r["name"]: r for r in t4_cat if not r.get("is_duplicate", False)}

    unique_fk = [r for r in mw_cat if not r.get("is_duplicate", False)]
    print(f"Loaded {len(unique_fk)} unique FK topologies from vdwp+vop.")

    # 2. Extract Regge descriptors for all 75 unique FK structures
    fk_rows = []
    for r in unique_fk:
        name = r["name"]
        # Use relaxed mW structure if intact, else init.data (topology is identical!)
        p_tri = VOP_ROOT / f"work/step3/fk_mw/{name}/mw_tri.data"
        p_init = VOP_ROOT / f"work/step3/fk_mw/{name}/init.data"
        data_path = p_tri if (r.get("mw_4coord", False) and p_tri.exists()) else p_init
        H3, X = read_lmp_data(data_path)
        desc = extract_regge_descriptors(H3, X)
        if not desc["ok"]:
            # Fallback to init.data
            H3, X = read_lmp_data(p_init)
            desc = extract_regge_descriptors(H3, X)
        assert desc["ok"], f"Failed on {name}: {desc}"

        t4_r = t4_by_name.get(name, {})
        row = {
            "name": name,
            "family": "FK_catalog",
            "nw_unit": r["nw_unit"],
            "mw_4coord": bool(r.get("mw_4coord", False)),
            "mw_e0": r.get("mw_e0_kj_mol"),
            "mw_vw": r.get("mw_vw_cm3_mol"),
            "t4_e0": t4_r.get("t4_e0_kj_mol"),
            "t4_vw": t4_r.get("t4_vw_cm3_mol"),
            "x_yk": r["x_yk"],
            "y_yk": r["y_yk"],
            "z_yk": r["z_yk"],
            "alpha_12": r["alpha_12"],
            "alpha_14": r["alpha_14"],
            "alpha_15": r["alpha_15"],
            "alpha_16": r["alpha_16"],
            "vop_fracs": r["vop_fracs"],
            **desc,
        }
        fk_rows.append(row)

    print(f"Extracted Regge descriptors for {len(fk_rows)} FK structures in {time.time()-t0:.1f}s.")

    # 3. Extract Regge descriptors for held-out QC approximants (Cockayne + Stampfli)
    heldout_ref = {
        r["name"]: r
        for r in json.loads((VOP_ROOT / "results/step3/heldout_qc_vops.json").read_text(encoding="utf-8"))
    }
    qc_specs = [
        ("L3", "Cockayne_10fold", VOP_ROOT / "work/task1/mw/L3/mw_tri.data"),
        ("L3b", "Cockayne_10fold", VOP_ROOT / "work/task1/mw/L3b/mw_tri.data"),
        ("L5", "Cockayne_10fold", VOP_ROOT / "work/task1/mw/L5/mw_tri.data"),
        ("sq1", "Stampfli_12fold", VOP_ROOT / "work/step2/stampfli_series_mw/sq1/mw_tri.data"),
        ("tr1_0def", "Stampfli_12fold", VOP_ROOT / "work/step2/stampfli_series_mw/tr1_0def/mw_tri.data"),
        ("S1_0def", "Stampfli_12fold", VOP_ROOT / "work/step2/stampfli_series_mw/S1_0def/mw_tri.data"),
        ("S1_alt", "Stampfli_12fold", VOP_ROOT / "work/step2/stampfli_series_mw/S1_alt/mw_tri.data"),
    ]
    qc_rows = []
    for name, fam, path in qc_specs:
        if not path.exists():
            print(f"  [SKIP] {name}: {path} not found")
            continue
        t_qc = time.time()
        H3, X = read_lmp_data(path)
        desc = extract_regge_descriptors(H3, X)
        assert desc["ok"], f"Failed on QC {name}: {desc}"
        href = heldout_ref[name]
        row = {
            "name": name,
            "family": fam,
            "nw_unit": len(X),
            "mw_4coord": True,
            "mw_e0": href["mw_e0"],
            "mw_vw": href["mw_vw"],
            "t4_e0": href.get("t4_e0"),
            "t4_vw": href.get("t4_vw"),
            "x_yk": href["x_yk"],
            "y_yk": href["y_yk"],
            "z_yk": href["z_yk"],
            "vop_fracs": href["vop_fracs"],
            **desc,
        }
        qc_rows.append(row)
        print(f"  QC {name:10s} (N={len(X):5d}): s_loc={desc['s_loc']:.5f}, s_el_xi2={desc['s_el_xi2.0']:.5f}, f_m6_2={desc['f_m6_2']:.4f} ({time.time()-t_qc:.2f}s)")

    # 4. Compute YK-plane linear baseline energy E_yk = x*E(CS1) + y*E(CS2) + z*E(HS1)
    by_name = {r["name"]: r for r in fk_rows}
    for model_key, e_col in [("mw", "mw_e0"), ("t4", "t4_e0")]:
        e_cs1 = by_name["CS1"][e_col]
        e_cs2 = by_name["CS2"][e_col]
        e_hs1 = by_name["HS1"][e_col]
        for row in fk_rows + qc_rows:
            e_yk = row["x_yk"] * e_cs1 + row["y_yk"] * e_cs2 + row["z_yk"] * e_hs1
            row[f"{model_key}_e_yk"] = e_yk
            row[f"{model_key}_de_excess"] = (row[e_col] - e_yk) if row[e_col] is not None else None

    # Save catalog CSV
    csv_cols = [
        "name", "family", "nw_unit", "mw_4coord", "mw_e0", "t4_e0", "x_yk", "y_yk", "z_yk",
        "mw_de_excess", "t4_de_excess", "q_bar", "q_diff", "s_glob", "s_loc", "s_loc_skew",
        "f_m6_0", "f_m6_1", "f_m6_2", "f_m6_3", "var_m6", "mean_adj6", "mean_opp6",
        "s_grad", "s_el_xi0.5", "s_el_xi1.0", "s_el_xi2.0", "s_el_xi4.0", "s_el_xi8.0", "s_el_inf",
        "s_el_adj_xi1.0", "s_el_adj_xi2.0", "s_el_adj_xi4.0",
        "c_kappa_d1", "c_kappa_d2", "c_kappa_d3", "c_kappa_d4",
    ]
    with (DATA_OUT / "regge_strain_catalog.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for row in fk_rows + qc_rows:
            w.writerow({c: row.get(c) for c in csv_cols})

    # 5. Benchmark Models on mW (74 intact) and TIP4P/Ice (75 intact & 74 excl. Struct52)
    all_vops = sorted(fk_rows[0]["vop_fracs"].keys())
    active_vops = [v for v in all_vops if any(r["vop_fracs"].get(v, 0.0) > 0 for r in fk_rows)]
    alphas = [0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0]

    # Feature sets to benchmark
    feature_sets = {
        "Baseline_VOP30": ("raw", lambda r: [r["vop_fracs"].get(v, 0.0) for v in active_vops]),
        "A1_Regge_4param": (
            "raw",
            lambda r: [r["s_glob"], r["s_loc"], r["s_el_xi2.0"], r["mean_adj6"]],
        ),
        "A2_Regge_6param": (
            "raw",
            lambda r: [r["q_diff"], r["s_glob"], r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["s_el_xi2.0"]],
        ),
        "A3_Regge_GreenMulti_9param": (
            "raw",
            lambda r: [
                r["q_diff"], r["s_glob"], r["s_loc"], r["s_loc_skew"],
                r["f_m6_2"], r["f_m6_3"], r["mean_opp6"],
                r["s_grad"], r["s_el_xi2.0"], r["s_el_inf"],
            ],
        ),
        "A4_Regge_ShellCorr_10param": (
            "raw",
            lambda r: [
                r["q_diff"], r["s_glob"], r["s_loc"], r["f_m6_2"], r["f_m6_3"],
                r["mean_opp6"], r["c_kappa_d1"], r["c_kappa_d2"], r["c_kappa_d3"], r["c_kappa_d4"],
            ],
        ),
        "B1_YK_plus_Regge_4param": (
            "yk_resid",
            lambda r: [r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["s_el_xi2.0"]],
        ),
        "B2_YK_plus_Regge_8param": (
            "yk_resid",
            lambda r: [
                r["s_loc"], r["s_loc_skew"], r["f_m6_2"], r["f_m6_3"],
                r["mean_opp6"], r["s_grad"], r["s_el_xi2.0"], r["s_el_inf"],
            ],
        ),
        "B3_YK_plus_ShellCorr_8param": (
            "yk_resid",
            lambda r: [
                r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["mean_opp6"],
                r["c_kappa_d1"], r["c_kappa_d2"], r["c_kappa_d3"], r["c_kappa_d4"],
            ],
        ),
        "B4_YK_plus_ReggeAdj_9param": (
            "yk_resid",
            lambda r: [
                r["s_loc"], r["f_m6_2"], r["f_m6_3"], r["mean_opp6"],
                r["s_el_xi1.0"], r["s_el_xi4.0"], r["s_el_inf"],
                r["s_el_adj_xi1.0"], r["s_el_adj_xi4.0"],
            ],
        ),
        "C1_VOP30_plus_Regge4": (
            "raw",
            lambda r: [r["vop_fracs"].get(v, 0.0) for v in active_vops]
            + [r["f_m6_2"], r["f_m6_3"], r["s_el_xi2.0"], r["s_el_inf"]],
        ),
        "C2_VOP30_plus_ShellCorr": (
            "raw",
            lambda r: [r["vop_fracs"].get(v, 0.0) for v in active_vops]
            + [r["f_m6_2"], r["f_m6_3"], r["mean_opp6"], r["c_kappa_d1"], r["c_kappa_d2"], r["c_kappa_d3"], r["c_kappa_d4"]],
        ),
    }

    benchmarks = {}
    datasets = [
        ("mW_74", [r for r in fk_rows if r["mw_4coord"]], "mw_e0", "mw_e_yk"),
        ("TIP4P_75", [r for r in fk_rows if r["t4_e0"] is not None], "t4_e0", "t4_e_yk"),
        ("TIP4P_74_noS52", [r for r in fk_rows if r["t4_e0"] is not None and r["name"] != "Struct52"], "t4_e0", "t4_e_yk"),
    ]

    for ds_name, train_rows, e_col, yk_col in datasets:
        print(f"\n================ {ds_name} (N={len(train_rows)}) ================")
        ds_res = {}
        y_raw = np.array([r[e_col] for r in train_rows], dtype=float)
        y_yk = np.array([r[yk_col] for r in train_rows], dtype=float)

        for mname, (mode, feat_fn) in feature_sets.items():
            X_tr = np.array([feat_fn(r) for r in train_rows], dtype=float)
            y_target = y_raw if mode == "raw" else (y_raw - y_yk)
            fit = fit_ridge_loocv(X_tr, y_target, alphas)

            # Evaluate held-out QC errors (predicted - actual, in J/mol)
            qc_errs = {}
            for qr in qc_rows:
                if qr[e_col] is None:
                    continue
                xq = np.array(feat_fn(qr), dtype=float)
                pred_target = fit["intercept"] + float(xq @ fit["w"])
                pred_e = pred_target if mode == "raw" else (qr[yk_col] + pred_target)
                qc_errs[qr["name"]] = (pred_e - qr[e_col]) * 1000.0

            cock_vals = [qc_errs[k] for k in ("L3", "L3b", "L5") if k in qc_errs]
            stamp_vals = [qc_errs[k] for k in ("sq1", "tr1_0def", "S1_0def", "S1_alt") if k in qc_errs]
            cock_mae = float(np.mean(np.abs(cock_vals))) if cock_vals else float("nan")
            stamp_mae = float(np.mean(np.abs(stamp_vals))) if stamp_vals else float("nan")

            # Also check TS1 train residual
            ts1_idx = next(i for i, r in enumerate(train_rows) if r["name"] == "TS1")
            ts1_pred_target = fit["y_hat"][ts1_idx]
            ts1_err_j = (ts1_pred_target - y_target[ts1_idx]) * 1000.0

            print(
                f"  {mname:27s} | p={X_tr.shape[1]:2d} | a={fit['alpha']:<6g} | "
                f"Train={fit['train_rmse_j']:6.1f} | LOO={fit['loo_rmse_j']:6.1f} J/mol | "
                f"R2={fit['r2']:.4f} | TS1={ts1_err_j:+6.1f} | "
                f"CockMAE={cock_mae:5.1f} | StampMAE={stamp_mae:5.1f}"
            )
            ds_res[mname] = {
                "n_features": int(X_tr.shape[1]),
                "mode": mode,
                "alpha": fit["alpha"],
                "train_rmse_j": fit["train_rmse_j"],
                "loo_rmse_j": fit["loo_rmse_j"],
                "r2": fit["r2"],
                "ts1_err_j": float(ts1_err_j),
                "qc_errs_j": qc_errs,
                "cockayne_mae_j": cock_mae,
                "stampfli_mae_j": stamp_mae,
            }
        benchmarks[ds_name] = ds_res

    # 6. Print single-descriptor correlations with E0 and dE_excess (mW_74)
    print("\n================ Single-Descriptor Correlations (mW_74) ================")
    mw74 = [r for r in fk_rows if r["mw_4coord"]]
    e_arr = np.array([r["mw_e0"] for r in mw74])
    ex_arr = np.array([r["mw_de_excess"] for r in mw74])
    corrs = {}
    for col in [
        "q_diff", "s_glob", "s_loc", "s_loc_skew", "f_m6_2", "f_m6_3", "var_m6",
        "mean_adj6", "mean_opp6", "s_grad", "s_el_xi0.5", "s_el_xi1.0", "s_el_xi2.0",
        "s_el_xi4.0", "s_el_xi8.0", "s_el_inf", "s_el_adj_xi1.0", "s_el_adj_xi2.0",
        "c_kappa_d1", "c_kappa_d2", "c_kappa_d3", "c_kappa_d4",
    ]:
        v = np.array([r[col] for r in mw74], dtype=float)
        if np.std(v) < 1e-15:
            continue
        r_e = float(np.corrcoef(v, e_arr)[0, 1])
        r_ex = float(np.corrcoef(v, ex_arr)[0, 1])
        corrs[col] = {"r_e0": r_e, "r_de_excess": r_ex}
        print(f"  {col:16s} | corr(E0) = {r_e:+.4f} | corr(dE_excess) = {r_ex:+.4f}")

    # Print key reference structures
    print("\n================ Key Reference & QC Structures (Regge Profile) ================")
    for nm in ["CS2", "C14", "C36", "CS1", "TS1", "Hcomp", "HS1", "Struct08", "Struct52"]:
        r = by_name[nm]
        e_str = f"{r['mw_e0']:.4f}" if r["mw_e0"] is not None else "   N/A"
        ex_str = f"{r['mw_de_excess']*1000:+7.1f}" if r["mw_de_excess"] is not None else "    N/A"
        print(
            f"  {nm:10s} | mW={e_str} | dE_ex={ex_str} J | q-q0={r['q_diff']:+.5f} | "
            f"s_loc={r['s_loc']:.5f} | f_m6(2,3)=({r['f_m6_2']:.3f},{r['f_m6_3']:.3f}) | "
            f"s_el(xi2)={r['s_el_xi2.0']:.5f} | s_el(inf)={r['s_el_inf']:.5f}"
        )
    for r in qc_rows:
        print(
            f"  {r['name']:10s} | mW={r['mw_e0']:.4f} | dE_ex={r['mw_de_excess']*1000:+7.1f} J | q-q0={r['q_diff']:+.5f} | "
            f"s_loc={r['s_loc']:.5f} | f_m6(2,3)=({r['f_m6_2']:.3f},{r['f_m6_3']:.3f}) | "
            f"s_el(xi2)={r['s_el_xi2.0']:.5f} | s_el(inf)={r['s_el_inf']:.5f}"
        )

    out = {
        "benchmarks": benchmarks,
        "correlations_mw74": corrs,
        "n_fk": len(fk_rows),
        "n_qc": len(qc_rows),
    }
    (DATA_OUT / "regge_strain_benchmark.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results to {DATA_OUT / 'regge_strain_benchmark.json'} and regge_strain_catalog.csv.")


if __name__ == "__main__":
    main()
