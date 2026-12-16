#!/usr/bin/env python3
"""Import the 75 unique FK clathrate crystals + 7 held-out quasicrystal approximants
from the sibling `../vdwp+vop` dataset into a self-contained catalog inside `data/`.

Computes exact Moore-Penrose graph Laplacian spectral moments:
  - S_grad     = (1/N) kappa_c^T L       kappa_c  (order +1)
  - S_loc      = (1/N) kappa_c^T         kappa_c  (order  0)
  - S_el(xi)   = (1/N) kappa_c^T (L + xi^-2 I)^-1 kappa_c
  - S_el(inf)  = (1/N) kappa_c^T L^+     kappa_c  (order -1, harmonic nabla^-2)
  - S_bih(xi)  = (1/N) kappa_c^T (L + xi^-2 I)^-2 kappa_c
  - S_bih(inf) = (1/N) kappa_c^T (L^+)^2 kappa_c  (order -2, biharmonic nabla^-4)
  - S_tri(inf) = (1/N) kappa_c^T (L^+)^3 kappa_c  (order -3, nabla^-6)
along with exact angle-averaged <delta_q^2>, ring-averaged <delta_q^2>,
per-ring out-of-plane puckering RMSD (Angstrom), shell correlations C_kappa(d),
VOP fractions, and TIP4P/Ice multi-seed proton-disorder standard errors.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections import Counter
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

THETA_T = math.acos(1.0 / 3.0)
Q0 = 2.0 * math.pi / THETA_T


def delta_q(q: int) -> float:
    return (Q0 - q) * THETA_T


def read_lmp_data(path: Path) -> tuple[np.ndarray, np.ndarray]:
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


def build_periodic_hbond_graph(
    H3: np.ndarray, X: np.ndarray, rcut: float = 3.35
) -> tuple[nx.Graph, np.ndarray, np.ndarray]:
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

    S = np.ascontiguousarray((X @ H3_inv.T) % 1.0)
    cell_rows = np.ascontiguousarray(H3.T)
    N = len(X)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i, j, _ in pl.pairs_iter(S, rcut, cell_rows):
        G.add_edge(int(i), int(j))
    return G, H3, X


def exact_pinv_solve(L: sparse.csr_matrix, rhs: np.ndarray) -> np.ndarray:
    """Exact Moore-Penrose pseudoinverse solve L^+ rhs for a connected graph
    with zero-sum rhs (1^T rhs = 0), by pinning vertex 0 and re-centering."""
    rhs_c = rhs - float(np.mean(rhs))
    L_red = L[1:, 1:].tocsc()
    sol_red = spsolve(L_red, rhs_c[1:])
    sol = np.empty_like(rhs_c)
    sol[0] = 0.0
    sol[1:] = sol_red
    sol -= float(np.mean(sol))
    return sol


def ring_puckering_rmsd(
    cyc: tuple[int, ...], X: np.ndarray, H3: np.ndarray, H3_inv: np.ndarray
) -> float:
    """Unwrap ring vertices via minimum-image along ring edges and return RMS
    out-of-plane deviation (Angstrom) from the best-fit plane."""
    q = len(cyc)
    pts = np.zeros((q, 3), dtype=float)
    pts[0] = X[cyc[0]]
    for k in range(1, q):
        dv = X[cyc[k]] - X[cyc[k - 1]]
        ds = H3_inv @ dv
        ds -= np.round(ds)
        pts[k] = pts[k - 1] + H3 @ ds
    pts -= pts.mean(axis=0, keepdims=True)
    # Smallest singular value squared / q = mean squared distance to best-fit plane
    sv = np.linalg.svd(pts, compute_uv=False)
    return float(sv[-1] / math.sqrt(q))


def extract_full_descriptors(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> dict:
    G, H3_rep, X_rep = build_periodic_hbond_graph(H3, X, rcut=rcut)
    N = G.number_of_nodes()
    degs = [G.degree(i) for i in range(N)]
    used_rcut = rcut
    if min(degs) != 4 or max(degs) != 4:
        for rc in (3.15, 3.25, 3.45, 3.55):
            G, H3_rep, X_rep = build_periodic_hbond_graph(H3, X, rcut=rc)
            N = G.number_of_nodes()
            degs = [G.degree(i) for i in range(N)]
            if min(degs) == 4 and max(degs) == 4:
                used_rcut = rc
                break
        else:
            return {"ok": False, "reason": f"not_4coord(min={min(degs)},max={max(degs)})"}

    assert nx.is_connected(G), "Graph is not connected"

    cycles = [tuple(c) for c in cycles_iter(G, maxsize=6)]
    q_counts = Counter(len(c) for c in cycles)
    n_rings = len(cycles)
    q_bar = sum(len(c) for c in cycles) / n_rings
    f_6ring = q_counts[6] / n_rings
    s_glob = (q_bar - Q0) ** 2

    # Ring puckering RMSD by ring size
    H3_inv = np.linalg.inv(H3_rep)
    puck_by_q: dict[int, list[float]] = {}
    n_rings_v = np.zeros(N, dtype=int)
    n6_v = np.zeros(N, dtype=int)
    kappa_v = np.zeros(N, dtype=float)
    dq2_v = np.zeros(N, dtype=float)

    edge_m6: dict[tuple[int, int], int] = {(min(u, v), max(u, v)): 0 for u, v in G.edges()}

    for cyc in cycles:
        q = len(cyc)
        dq = delta_q(q)
        puck_by_q.setdefault(q, []).append(ring_puckering_rmsd(cyc, X_rep, H3_rep, H3_inv))
        for idx, u in enumerate(cyc):
            n_rings_v[u] += 1
            kappa_v[u] += dq
            dq2_v[u] += dq * dq
            if q == 6:
                n6_v[u] += 1
            v = cyc[(idx + 1) % q]
            e = (u, v) if u < v else (v, u)
            if q == 6:
                edge_m6[e] += 1

    assert int(np.min(n_rings_v)) == 6 and int(np.max(n_rings_v)) == 6, "Non-FK angle ring count"
    kappa_v /= 6.0
    dq2_ang_mean = float(np.mean(dq2_v / 6.0))
    dq2_ring_mean = sum(cnt * (delta_q(q) ** 2) for q, cnt in q_counts.items()) / n_rings

    kappa_bar = float(np.mean(kappa_v))
    kappa_c = kappa_v - kappa_bar

    s_loc = float(np.mean(kappa_c ** 2))
    s_loc_skew = float(np.mean(kappa_c ** 3))

    # Bond-level 6-ring multiplicity m6(e)
    n_edges = len(edge_m6)
    m6_vals = np.fromiter(edge_m6.values(), dtype=float, count=n_edges)
    m6_hist = Counter(int(x) for x in m6_vals)
    f_m6 = {k: m6_hist.get(k, 0) / n_edges for k in range(4)}
    var_m6 = float(np.var(m6_vals))

    v_adj6 = np.zeros(N, dtype=int)
    for (u, v), m6 in edge_m6.items():
        if m6 >= 2:
            pairs = m6 * (m6 - 1) // 2
            v_adj6[u] += pairs
            v_adj6[v] += pairs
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

    # Order +1: Dirichlet gradient energy
    s_grad = float(kappa_c @ (L @ kappa_c)) / N

    # Exact Moore-Penrose pseudoinverse solutions:
    # phi1 = L^+ kappa_c  -> S_el(inf)  = (1/N) kappa_c^T L^+ kappa_c
    #                     -> S_bih(inf) = (1/N) ||phi1||^2 = (1/N) kappa_c^T (L^+)^2 kappa_c
    # phi2 = L^+ phi1     -> S_tri(inf) = (1/N) phi1^T phi2 = (1/N) kappa_c^T (L^+)^3 kappa_c
    phi1 = exact_pinv_solve(L, kappa_c)
    s_el_inf = float(kappa_c @ phi1) / N
    s_bih_inf = float(phi1 @ phi1) / N
    phi2 = exact_pinv_solve(L, phi1)
    s_tri_inf = float(phi1 @ phi2) / N
    s_quad_inf = float(phi2 @ phi2) / N

    # Verify residual of exact solve
    res_norm = float(np.linalg.norm(L @ phi1 - kappa_c) / max(np.linalg.norm(kappa_c), 1e-15))
    assert res_norm < 1e-10, f"Inaccurate L^+ solve: residual={res_norm}"

    # Screened Green's functions S_el(xi) and screened biharmonic S_bih(xi)
    s_el = {"inf": s_el_inf}
    s_bih = {"inf": s_bih_inf}
    for label, inv_xi2 in [
        ("xi0.5", 4.0),
        ("xi1.0", 1.0),
        ("xi2.0", 0.25),
        ("xi4.0", 0.0625),
        ("xi8.0", 0.015625),
    ]:
        M = (L + sparse.diags(np.full(N, inv_xi2), format="csr")).tocsc()
        sol = spsolve(M, kappa_c)
        sol -= float(np.mean(sol))
        s_el[label] = float(kappa_c @ sol) / N
        s_bih[label] = float(sol @ sol) / N

    # Screened adj6 Green's functions (for complete historical comparison with B4)
    adj_c = v_adj6.astype(float) - float(np.mean(v_adj6))
    s_el_adj = {}
    for label, inv_xi2 in [("xi1.0", 1.0), ("xi2.0", 0.25), ("xi4.0", 0.0625)]:
        M = (L + sparse.diags(np.full(N, inv_xi2), format="csr")).tocsc()
        sol = spsolve(M, adj_c)
        sol -= float(np.mean(sol))
        s_el_adj[label] = float(adj_c @ sol) / N

    # Exact shell-by-shell curvature pair correlations C_kappa(d) for d = 1..6
    adj_list = [list(G.neighbors(i)) for i in range(N)]
    c_kappa = {d: 0.0 for d in range(1, 7)}
    c_counts = {d: 0 for d in range(1, 7)}
    for src in range(N):
        kc_src = kappa_c[src]
        visited = {src}
        frontier = [src]
        for d in range(1, 7):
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
                c_counts[d] += 1
            frontier = nxt
    for d in range(1, 7):
        c_kappa[d] /= max(c_counts[d], 1)

    all_puck = [v for vs in puck_by_q.values() for v in vs]
    return {
        "ok": True,
        "rcut_used": used_rcut,
        "n_waters_rep": N,
        "q_bar": q_bar,
        "q_diff": q_bar - Q0,
        "f_6ring": f_6ring,
        "s_glob": s_glob,
        "kappa_bar": kappa_bar,
        "dq2_ang": dq2_ang_mean,
        "dq2_ring": dq2_ring_mean,
        "s_loc": s_loc,
        "s_loc_skew": s_loc_skew,
        "s_grad": s_grad,
        "f_m6_0": f_m6[0],
        "f_m6_1": f_m6[1],
        "f_m6_2": f_m6[2],
        "f_m6_3": f_m6[3],
        "var_m6": var_m6,
        "mean_adj6": mean_adj6,
        "mean_opp6": mean_opp6,
        **{f"s_el_{k}": v for k, v in s_el.items()},
        **{f"s_bih_{k}": v for k, v in s_bih.items()},
        "s_tri_inf": s_tri_inf,
        "s_quad_inf": s_quad_inf,
        **{f"s_el_adj_{k}": v for k, v in s_el_adj.items()},
        **{f"c_kappa_d{d}": c_kappa[d] for d in range(1, 7)},
        "puck_5_mean": float(np.mean(puck_by_q.get(5, [0.0]))),
        "puck_6_mean": float(np.mean(puck_by_q.get(6, [0.0]))),
        "puck_all_mean": float(np.mean(all_puck)),
    }


def main() -> None:
    t0 = time.time()
    mw_cat = json.loads((VOP_ROOT / "results/step3/fk_catalog_mw.json").read_text(encoding="utf-8"))
    t4_cat = json.loads((VOP_ROOT / "results/step3/fk_catalog_tip4pice.json").read_text(encoding="utf-8"))
    t4_by_name = {r["name"]: r for r in t4_cat if not r.get("is_duplicate", False)}
    unique_fk = [r for r in mw_cat if not r.get("is_duplicate", False)]

    fk_rows = []
    for r in unique_fk:
        name = r["name"]
        p_tri = VOP_ROOT / f"work/step3/fk_mw/{name}/mw_tri.data"
        p_init = VOP_ROOT / f"work/step3/fk_mw/{name}/init.data"
        data_path = p_tri if (r.get("mw_4coord", False) and p_tri.exists()) else p_init
        H3, X = read_lmp_data(data_path)
        desc = extract_full_descriptors(H3, X)
        if not desc["ok"]:
            H3, X = read_lmp_data(p_init)
            desc = extract_full_descriptors(H3, X)
        assert desc["ok"], f"Failed on {name}: {desc}"

        t4_r = t4_by_name.get(name, {})
        fk_rows.append({
            "name": name,
            "family": "FK_catalog",
            "nw_unit": r["nw_unit"],
            "mw_4coord": bool(r.get("mw_4coord", False)),
            "mw_e0": r.get("mw_e0_kj_mol"),
            "mw_vw": r.get("mw_vw_cm3_mol"),
            "t4_e0": t4_r.get("t4_e0_kj_mol"),
            "t4_e0_se": t4_r.get("t4_e0_se_kj_mol"),
            "t4_n_intact": t4_r.get("t4_n_intact"),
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
        })

    print(f"Extracted {len(fk_rows)} FK structures in {time.time() - t0:.1f}s.")

    heldout_ref = {
        r["name"]: r
        for r in json.loads((VOP_ROOT / "results/step3/heldout_qc_vops.json").read_text(encoding="utf-8"))
    }
    # Also grab TIP4P/Ice SE for QC structures from task1 / step2 summaries if present
    qc_t4_se = {}
    for p in (
        VOP_ROOT / "results/task1/tip4pice_aniso_0k_summary.json",
        VOP_ROOT / "results/step2/stampfli_tip4pice_summary.json",
    ):
        if p.exists():
            for rec in json.loads(p.read_text(encoding="utf-8")):
                qc_t4_se[rec["name"]] = (rec.get("e_se_kj_mol"), rec.get("n_intact"))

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
        H3, X = read_lmp_data(path)
        desc = extract_full_descriptors(H3, X)
        assert desc["ok"], f"Failed on QC {name}"
        href = heldout_ref[name]
        se, ni = qc_t4_se.get(name, (None, None))
        qc_rows.append({
            "name": name,
            "family": fam,
            "nw_unit": len(X),
            "mw_4coord": True,
            "mw_e0": href["mw_e0"],
            "mw_vw": href["mw_vw"],
            "t4_e0": href.get("t4_e0"),
            "t4_e0_se": se,
            "t4_n_intact": ni,
            "t4_vw": href.get("t4_vw"),
            "x_yk": href["x_yk"],
            "y_yk": href["y_yk"],
            "z_yk": href["z_yk"],
            "vop_fracs": href["vop_fracs"],
            **desc,
        })
        print(
            f"  QC {name:10s} (N={len(X):5d}): S_el={desc['s_el_inf']:.5f}, "
            f"S_bih={desc['s_bih_inf']:.5f}, puck5={desc['puck_5_mean']:.4f} A, puck6={desc['puck_6_mean']:.4f} A"
        )

    # Compute YK linear baseline & excess energies
    by_name = {r["name"]: r for r in fk_rows}
    for model_key, e_col in [("mw", "mw_e0"), ("t4", "t4_e0")]:
        e_cs1 = by_name["CS1"][e_col]
        e_cs2 = by_name["CS2"][e_col]
        e_hs1 = by_name["HS1"][e_col]
        for row in fk_rows + qc_rows:
            e_yk = row["x_yk"] * e_cs1 + row["y_yk"] * e_cs2 + row["z_yk"] * e_hs1
            row[f"{model_key}_e_yk"] = e_yk
            row[f"{model_key}_de_excess"] = (row[e_col] - e_yk) if row[e_col] is not None else None

    all_rows = fk_rows + qc_rows
    (DATA_OUT / "fk_qc_full_catalog.json").write_text(json.dumps(all_rows, indent=2), encoding="utf-8")

    # Save flat CSV (without nested vop_fracs)
    csv_cols = [k for k in all_rows[0].keys() if k != "vop_fracs"]
    with (DATA_OUT / "regge_strain_catalog.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for row in all_rows:
            w.writerow({c: row.get(c) for c in csv_cols})

    # Print TIP4P/Ice proton-disorder SE summary
    ses = [r["t4_e0_se"] * 1000.0 for r in fk_rows if r.get("t4_e0_se") is not None and r.get("t4_n_intact", 0) >= 2]
    n_counts = Counter(r.get("t4_n_intact") for r in fk_rows)
    print(f"\nTIP4P/Ice proton-disorder summary (75 FK): n_intact counts={dict(n_counts)}")
    print(f"  Multi-seed SE (n={len(ses)}): median={np.median(ses):.2f} J/mol, mean={np.mean(ses):.2f} J/mol, max={np.max(ses):.2f} J/mol")
    print(f"Saved self-contained catalog to data/fk_qc_full_catalog.json and data/regge_strain_catalog.csv in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
