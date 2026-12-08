#!/usr/bin/env python3
"""Test the FK-trained Regge-Green elastic strain model on regimes where VOP is undefined:
  1. Non-YK / non-FK clathrates, clathrasils, zeolitic ices, crystalline ices, and CRNs (via GenIce3).
  2. Explicit 4-coordinated topological defects (4-ring / 7-ring WWW bond-switch kinks) embedded
     in pure FK hosts (CS1, CS2, TS1, HS1) generated via GenIce3.

All structures are relaxed in mW (0 K full triclinic box relaxation via LAMMPS) and evaluated
using the universal shortest-path-per-angle Regge curvature field & unscreened Graph Green's
function S_el(inf) = (1/N) kappa_c^T L^+ kappa_c.
"""

from __future__ import annotations

import csv
import json
import math
import subprocess
import time
from collections import Counter, deque
from pathlib import Path

import networkx as nx
import numpy as np
import pairlist as pl
from genice3.plugin import UnitCell
from scipy import sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent.parent
FF_MW = ROOT / "ff" / "mW.sw"
WORK = ROOT / "work" / "nonyk_kinks"
DATA = ROOT / "data"
WORK.mkdir(parents=True, exist_ok=True)
DATA.mkdir(parents=True, exist_ok=True)

LMP_BIN = "/opt/homebrew/bin/lmp_serial"
KCAL_TO_KJ = 4.184
AVOGADRO = 6.02214076e23

THETA_T = math.acos(1.0 / 3.0)
Q0 = 2.0 * math.pi / THETA_T


def cell_to_lammps_triclinic(cell_rows_A: np.ndarray, X_A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Rotate cell (rows = a, b, c in Angstrom) and coords into LAMMPS upper-triangular triclinic frame."""
    a, b, c = cell_rows_A[0], cell_rows_A[1], cell_rows_A[2]
    ax = np.linalg.norm(a)
    e1 = a / ax
    bx = float(np.dot(b, e1))
    b_perp = b - bx * e1
    by = float(np.linalg.norm(b_perp))
    e2 = b_perp / by
    e3 = np.cross(e1, e2)
    if np.dot(c, e3) < 0:
        e3 = -e3
    cx = float(np.dot(c, e1))
    cy = float(np.dot(c, e2))
    cz = float(np.dot(c, e3))
    R = np.vstack([e1, e2, e3])  # rows = new basis vectors
    H3 = np.array([[ax, bx, cx], [0.0, by, cy], [0.0, 0.0, cz]], dtype=float)
    X_rot = (R @ X_A.T).T
    # Wrap into unit cell
    S = (np.linalg.inv(H3) @ X_rot.T).T % 1.0
    X_wrap = (H3 @ S.T).T
    return H3, X_wrap


def write_lmp_data(path: Path, H3: np.ndarray, X: np.ndarray) -> None:
    """Write single-atom-type mW LAMMPS data file (H3 columns = a, b, c in Angstrom)."""
    ax, bx, cx = H3[0, 0], H3[0, 1], H3[0, 2]
    by, cy = H3[1, 1], H3[1, 2]
    cz = H3[2, 2]
    is_tri = (abs(bx) > 1e-8 or abs(cx) > 1e-8 or abs(cy) > 1e-8)
    lines = [
        "LAMMPS mW structure generated from GenIce3",
        "",
        f"{len(X)} atoms",
        "1 atom types",
        "",
        f"0.0 {ax:.10f} xlo xhi",
        f"0.0 {by:.10f} ylo yhi",
        f"0.0 {cz:.10f} zlo zhi",
    ]
    if is_tri:
        lines.append(f"{bx:.10f} {cx:.10f} {cy:.10f} xy xz yz")
    lines.extend(["", "Masses", "", "1 18.015", "", "Atoms # atomic", ""])
    for i, (x, y, z) in enumerate(X, start=1):
        lines.append(f"{i} 1 {x:.10f} {y:.10f} {z:.10f}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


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
    H3 = np.array([[xhi - xlo, xy, xz], [0.0, yhi - ylo, yz], [0.0, 0.0, zhi - zlo]], dtype=float)
    X = np.zeros((nat, 3), dtype=float)
    for line in lines[ast:]:
        tok = line.split()
        if not tok:
            continue
        if tok[0][0].isalpha():
            break
        X[int(tok[0]) - 1] = [float(tok[2]) - xlo, float(tok[3]) - ylo, float(tok[4]) - zlo]
    return H3, X


def run_lammps_mw_relax(work_dir: Path, H3: np.ndarray, X: np.ndarray) -> dict:
    """Full triclinic 0 K relaxation in mW (Stillinger-Weber) using LAMMPS."""
    work_dir.mkdir(parents=True, exist_ok=True)
    init_data = work_dir / "init.data"
    out_data = work_dir / "mw_tri.data"
    in_file = work_dir / "relax.in"
    log_file = work_dir / "relax.log"
    res_json = work_dir / "mw_result.json"

    if res_json.exists() and out_data.exists():
        return json.loads(res_json.read_text(encoding="utf-8"))

    write_lmp_data(init_data, H3, X)
    # Check if box is triclinic; always convert to triclinic for full anisotropic relaxation
    script = f"""units real
atom_style atomic
boundary p p p
read_data {init_data}
change_box all triclinic
pair_style sw
pair_coeff * * {FF_MW} mW
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes

# Stage 1: atomic positions only
min_style cg
minimize 1.0e-12 1.0e-12 10000 100000

# Stage 2: full triclinic box + atomic positions
fix 1 all box/relax tri 0.0 vmax 0.002 nreset 20
min_style cg
minimize 1.0e-12 1.0e-12 15000 150000
unfix 1

# Stage 3: polish positions & box
fix 2 all box/relax tri 0.0 vmax 0.0005 nreset 10
min_style cg
minimize 1.0e-13 1.0e-13 15000 150000
unfix 2

min_style cg
minimize 1.0e-13 1.0e-13 10000 100000

variable nat equal count(all)
variable epa equal pe/v_nat
variable vpa equal vol/v_nat
variable press_val equal press
print "FINAL_RESULT nat=${{nat}} epa=${{epa}} vpa=${{vpa}} press=${{press_val}}"
write_data {out_data}
"""
    in_file.write_text(script, encoding="utf-8")
    proc = subprocess.run(
        [LMP_BIN, "-in", str(in_file), "-log", str(log_file)],
        capture_output=True,
        text=True,
        check=True,
    )
    epa = vpa = press = None
    nat = len(X)
    for line in proc.stdout.splitlines():
        if line.startswith("FINAL_RESULT"):
            for tok in line.split()[1:]:
                k, v = tok.split("=")
                if k == "nat":
                    nat = int(float(v))
                elif k == "epa":
                    epa = float(v)
                elif k == "vpa":
                    vpa = float(v)
                elif k == "press":
                    press = float(v)
    assert epa is not None, f"LAMMPS failed in {work_dir}"
    res = {
        "nat": nat,
        "mw_e0_kj_mol": epa * KCAL_TO_KJ,
        "mw_vw_cm3_mol": vpa * 1e-24 * AVOGADRO,
        "mw_p_bar": press * 1.01325,
    }
    res_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    return res


def load_genice3_structure(name: str, min_box_A: float = 14.0) -> tuple[np.ndarray, np.ndarray, int]:
    """Load unitcell from GenIce3, convert nm -> Angstrom, replicate if needed so box >= min_box_A."""
    uc = UnitCell(name)
    cell_A = np.asarray(uc.cell, dtype=float) * 10.0  # rows = a, b, c in Angstrom
    S = np.asarray(uc.lattice_sites, dtype=float) % 1.0
    X_A = S @ cell_A
    nw_unit = len(X_A)
    H3, X_wrap = cell_to_lammps_triclinic(cell_A, X_A)

    H3_inv = np.linalg.inv(H3)
    heights = 1.0 / np.linalg.norm(H3_inv, axis=1)
    reps = [max(1, int(math.ceil(min_box_A / h))) for h in heights]
    if reps != [1, 1, 1]:
        rx, ry, rz = reps
        X_list = []
        for ix in range(rx):
            for iy in range(ry):
                for iz in range(rz):
                    shift = H3 @ np.array([ix, iy, iz], dtype=float)
                    X_list.append(X_wrap + shift[None, :])
        X_wrap = np.vstack(X_list)
        H3 = H3.copy()
        H3[:, 0] *= rx
        H3[:, 1] *= ry
        H3[:, 2] *= rz
    return H3, X_wrap, nw_unit


def build_periodic_graph(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> nx.Graph:
    """Build periodic H-bond graph with minimum-image distance <= rcut."""
    H3_inv = np.linalg.inv(H3)
    S = (H3_inv @ X.T).T % 1.0
    N = len(X)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i, j, _ in pl.pairs_iter(S, rcut, H3.T):
        G.add_edge(int(i), int(j))
    return G


def extract_universal_regge_descriptors(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> dict:
    """Compute universal shortest-path-per-angle Regge curvature & Graph Green's function descriptors.

    Works on ANY 4-coordinated periodic network (pure FK, non-YK, 4/7/8-ring clathrates,
    phason kinks, zeolites, crystalline ices, CRNs) without relying on FK cage definitions!
    """
    # Ensure box is large enough for shortest-path ring detection (heights >= 15 A)
    H3_inv = np.linalg.inv(H3)
    heights = 1.0 / np.linalg.norm(H3_inv, axis=1)
    reps = [max(1, int(math.ceil(15.0 / h))) for h in heights]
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

    G = build_periodic_graph(H3, X, rcut=rcut)
    N = G.number_of_nodes()
    degs = [G.degree(i) for i in range(N)]
    if min(degs) != 4 or max(degs) != 4:
        for rc in (3.15, 3.25, 3.45, 3.55, 3.65):
            G = build_periodic_graph(H3, X, rcut=rc)
            degs = [G.degree(i) for i in range(N)]
            if min(degs) == 4 and max(degs) == 4:
                break
        else:
            return {"ok": False, "reason": f"not_4coord(min={min(degs)},max={max(degs)})"}

    adj = [list(G.neighbors(i)) for i in range(N)]

    # For each water i and each of its 6 neighbor pairs (na, nb), find shortest path avoiding i
    # Ring size q = dist_{G \ {i}}(na, nb) + 2
    angle_qs = np.zeros((N, 6), dtype=int)
    q_hist = Counter()
    for i in range(N):
        nbrs = adj[i]
        # BFS from each of the first 3 neighbors avoiding i
        pair_idx = 0
        for a_idx in range(4):
            src = nbrs[a_idx]
            targets = set(nbrs[a_idx + 1 :])
            if not targets:
                continue
            dist = {src: 0}
            dq_bfs = deque([src])
            found = {}
            while dq_bfs and len(found) < len(targets):
                u = dq_bfs.popleft()
                du = dist[u]
                if du >= 10:  # cap at 12-ring
                    continue
                for w in adj[u]:
                    if w == i or w in dist:
                        continue
                    dist[w] = du + 1
                    if w in targets:
                        found[w] = du + 1
                    dq_bfs.append(w)
            for b_idx in range(a_idx + 1, 4):
                nb = nbrs[b_idx]
                q_val = found.get(nb, 10) + 2
                angle_qs[i, pair_idx] = q_val
                q_hist[q_val] += 1
                pair_idx += 1

    # Angle-weighted mean ring size and ring-weighted estimate:
    # Note: a q-ring contributes to q angles, so ring count ~ angle_count(q) / q
    est_ring_counts = {q: cnt / q for q, cnt in q_hist.items()}
    tot_rings_est = sum(est_ring_counts.values())
    q_bar_ring = sum(q * c for q, c in est_ring_counts.items()) / tot_rings_est
    q_bar_ang = float(np.mean(angle_qs))
    q_diff = q_bar_ring - Q0
    s_glob = q_diff ** 2

    # Per-water Regge curvature kappa_i = (1/6) sum_{alpha=1}^6 (Q0 - q_{i,alpha}) * THETA_T
    kappa_v = np.mean((Q0 - angle_qs) * THETA_T, axis=1)
    kappa_bar = float(np.mean(kappa_v))
    kappa_c = kappa_v - kappa_bar

    s_loc = float(np.mean(kappa_c ** 2))
    s_loc_skew = float(np.mean(kappa_c ** 3))

    # Sparse Graph Laplacian L = 4*I - A
    rows, cols = [], []
    for u, v in G.edges():
        rows.extend([u, v])
        cols.extend([v, u])
    A = sparse.csr_matrix((np.ones(len(rows), dtype=float), (rows, cols)), shape=(N, N))
    L = sparse.diags(np.full(N, 4.0), format="csr") - A

    s_grad = float(kappa_c @ (L @ kappa_c)) / N

    # Screened & unscreened Graph Green's function
    M2 = L + sparse.diags(np.full(N, 0.25), format="csr")
    phi_xi2 = spsolve(M2, kappa_c)
    phi_xi2 -= np.mean(phi_xi2)
    s_el_xi2 = float(kappa_c @ phi_xi2) / N

    Minf = L + sparse.diags(np.full(N, 1e-6), format="csr")
    phi_inf = spsolve(Minf, kappa_c)
    phi_inf -= np.mean(phi_inf)
    s_el_inf = float(kappa_c @ phi_inf) / N

    ring_fracs = {q: est_ring_counts.get(q, 0.0) / tot_rings_est for q in sorted(q_hist.keys())}
    return {
        "ok": True,
        "n_waters": N,
        "q_bar": q_bar_ring,
        "q_bar_ang": q_bar_ang,
        "q_diff": q_diff,
        "s_glob": s_glob,
        "kappa_bar": kappa_bar,
        "s_loc": s_loc,
        "s_loc_skew": s_loc_skew,
        "s_grad": s_grad,
        "s_el_xi2.0": s_el_xi2,
        "s_el_inf": s_el_inf,
        "ring_fracs": ring_fracs,
        "f_q4": ring_fracs.get(4, 0.0),
        "f_q5": ring_fracs.get(5, 0.0),
        "f_q6": ring_fracs.get(6, 0.0),
        "f_q7": ring_fracs.get(7, 0.0),
        "f_qge8": sum(v for k, v in ring_fracs.items() if k >= 8),
    }


def make_www_bond_switch(H3: np.ndarray, X: np.ndarray, edge_rank: int = 0) -> tuple[np.ndarray, np.ndarray, bool]:
    """Create a 4-coordinated Wooten-Winer-Weaire (Stone-Wales) topological defect (4-ring + 7-ring kink)
    by rotating a bond (b, c) in a 4-atom chain a - b - c - d to form a - c and b - d, nudging b, c
    toward their new neighbors so LAMMPS mW relaxation converges into the switched 4-coordinated topology.
    """
    G = build_periodic_graph(H3, X, rcut=3.35)
    H3_inv = np.linalg.inv(H3)

    def min_img_vec(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        ds = H3_inv @ (p2 - p1)
        ds -= np.round(ds)
        return H3 @ ds

    # Find candidate 4-atom chains a - b - c - d where a != d and no shortcut (a, c) or (b, d)
    candidates = []
    edges = sorted(G.edges())
    for b, c in edges:
        nb_b = [u for u in G.neighbors(b) if u != c]
        nb_c = [u for u in G.neighbors(c) if u != b]
        for a in nb_b:
            for d in nb_c:
                if a == d or G.has_edge(a, c) or G.has_edge(b, d) or G.has_edge(a, d):
                    continue
                # Prefer planar-ish cis/trans chain with short a-c and b-d distances
                dac = float(np.linalg.norm(min_img_vec(X[a], X[c])))
                dbd = float(np.linalg.norm(min_img_vec(X[b], X[d])))
                score = dac + dbd
                candidates.append((score, a, b, c, d))
    candidates.sort(key=lambda t: t[0])
    if edge_rank >= len(candidates):
        return H3, X, False

    _, a, b, c, d = candidates[edge_rank]
    X_new = X.copy()
    # Compute positions in b's local unwrapped frame
    pb = X[b]
    pa = pb + min_img_vec(pb, X[a])
    pc = pb + min_img_vec(pb, X[c])
    pd = pc + min_img_vec(pc, X[d])

    # Midpoint of bond b-c
    mid = 0.5 * (pb + pc)
    # Move b toward d (away from a) and c toward a (away from d)
    # Specifically, place b_new along mid -> d and c_new along mid -> a at ~1.4 A from mid
    dir_ac = pa - pd
    nrm = np.linalg.norm(dir_ac)
    if nrm < 1e-6:
        return H3, X, False
    u = dir_ac / nrm
    # Keep bond length b-c ~ 2.75 A, rotated to align b with d and c with a
    pb_new = mid - 1.38 * u
    pc_new = mid + 1.38 * u
    # Also gently nudge toward the centroids of their new 3 other neighbors
    # New neighbors of b: (nb_b \ {a}) + {d}
    nb_b_new = [u_n for u_n in G.neighbors(b) if u_n not in (a, c)] + [d]
    nb_c_new = [u_n for u_n in G.neighbors(c) if u_n not in (b, d)] + [a]
    cent_b = np.mean([pb + min_img_vec(pb, X[u_n]) for u_n in nb_b_new], axis=0)
    cent_c = np.mean([pc + min_img_vec(pc, X[u_n]) for u_n in nb_c_new], axis=0)

    pb_final = 0.65 * pb_new + 0.35 * cent_b
    pc_final = 0.65 * pc_new + 0.35 * cent_c
    # Wrap back into box
    X_new[b] = H3 @ ((H3_inv @ pb_final) % 1.0)
    X_new[c] = H3 @ ((H3_inv @ pc_final) % 1.0)
    return H3, X_new, True


def fit_fk_regge_models() -> dict:
    """Fit Regge-Green 4p, 5p, and 6p models strictly on the 74 intact pure FK structures (mW)."""
    fk_rows = []
    with (DATA / "regge_strain_catalog.csv").open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["family"] == "FK_catalog" and r["mw_4coord"] == "True":
                fk_rows.append({k: (float(v) if k not in ("name", "family", "mw_4coord") and v not in ("", "None") else v) for k, v in r.items()})

    y = np.array([r["mw_e0"] for r in fk_rows], dtype=float)
    models = {}
    specs = {
        "Regge_4p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad"],
        "Regge_5p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad", "q_diff"],
        "Regge_6p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad", "q_diff", "s_glob"],
    }
    for mname, cols in specs.items():
        X = np.array([[r[c] for c in cols] for r in fk_rows], dtype=float)
        xm = X.mean(axis=0)
        ym = y.mean()
        Xc = X - xm
        yc = y - ym
        xs = Xc.std(axis=0)
        Xs = Xc / xs
        # Small ridge alpha=1e-4 (matches optimal LOO-CV from benchmark)
        A_inv = np.linalg.inv(Xs.T @ Xs + 1e-4 * np.eye(len(cols)))
        w_s = A_inv @ (Xs.T @ yc)
        w = w_s / xs
        intercept = float(ym - xm @ w)
        models[mname] = {"cols": cols, "w": w.tolist(), "intercept": intercept}
    return models


def predict_model(model: dict, desc: dict) -> float:
    x = np.array([desc[c] for c in model["cols"]], dtype=float)
    return model["intercept"] + float(x @ np.array(model["w"], dtype=float))


def main() -> None:
    t0 = time.time()
    fk_models = fit_fk_regge_models()
    print("Fitted FK-only Regge-Green models (74 pure FK, mW).")
    for mn, m in fk_models.items():
        print(f"  {mn}: cols={m['cols']}")

    # --- PART 1: Non-YK / Non-FK Clathrates, Zeolitic Ices, Ices, CRNs via GenIce3 ---
    nonyk_names = [
        ("CS1", "FK_ref"),
        ("CS2", "FK_ref"),
        ("TS1", "FK_ref"),
        ("HS1", "FK_ref"),
        ("HS3", "Clathrate_nonFK"),    # sH: 5^12 + 4^3 5^6 6^3 + 5^12 6^8
        ("HS2", "SpaceFullerene"),     # sV
        ("delta", "SpaceFullerene"),
        ("zra-d", "SpaceFullerene"),
        ("NON", "Clathrasil_nonFK"),
        ("DDR", "Clathrasil_nonFK"),
        ("SGT", "Clathrasil_nonFK"),
        ("SOD", "Zeolite_4_6"),
        ("ice0", "Ice_5_6_7"),
        ("ice17", "Ice_porous"),
        ("Ih", "Ice_pure6"),
        ("Ic", "Ice_pure6"),
        ("CRN1", "Amorphous_CRN"),
        ("CRN2", "Amorphous_CRN"),
        ("CRN3", "Amorphous_CRN"),
    ]

    results = []
    print("\n================ PART 1: GenIce3 Non-YK / Non-FK Structures (mW) ================")
    for name, cat in nonyk_names:
        H3, X, nw_unit = load_genice3_structure(name, min_box_A=15.0)
        mw = run_lammps_mw_relax(WORK / f"genice3_{name}", H3, X)
        H3_rel, X_rel = read_lmp_data(WORK / f"genice3_{name}" / "mw_tri.data")
        desc = extract_universal_regge_descriptors(H3_rel, X_rel)
        if not desc["ok"]:
            print(f"  {name:8s} ({cat:16s}): COLLAPSED / {desc['reason']} (mW={mw['mw_e0_kj_mol']:.4f})")
            continue
        preds = {mn: predict_model(m, desc) for mn, m in fk_models.items()}
        err5 = (preds["Regge_5p"] - mw["mw_e0_kj_mol"]) * 1000.0
        err6 = (preds["Regge_6p"] - mw["mw_e0_kj_mol"]) * 1000.0
        print(
            f"  {name:8s} ({cat:16s}) | N={mw['nat']:4d} | mW={mw['mw_e0_kj_mol']:8.4f} | "
            f"qbar={desc['q_bar']:.4f} (4:{desc['f_q4']:.2f},5:{desc['f_q5']:.2f},6:{desc['f_q6']:.2f},7:{desc['f_q7']:.2f}) | "
            f"S_el={desc['s_el_inf']:.5f} | Pred5={preds['Regge_5p']:8.4f} ({err5:+7.1f} J) | "
            f"Pred6={preds['Regge_6p']:8.4f} ({err6:+7.1f} J)"
        )
        results.append({
            "name": name,
            "category": cat,
            "nw": mw["nat"],
            "mw_e0": mw["mw_e0_kj_mol"],
            "mw_vw": mw["mw_vw_cm3_mol"],
            "mw_p_bar": mw["mw_p_bar"],
            "pred_4p": preds["Regge_4p"],
            "pred_5p": preds["Regge_5p"],
            "pred_6p": preds["Regge_6p"],
            **{k: v for k, v in desc.items() if k != "ring_fracs"},
        })

    # --- PART 2: 4-Ring / 7-Ring Topological Defects (WWW Bond-Switch Kinks) in Pure FK Hosts ---
    print("\n================ PART 2: 4-Ring / 7-Ring Topological Defects in Pure FK Hosts ================")
    host_specs = [
        ("CS1", 22.0),
        ("CS2", 18.0),
        ("TS1", 22.0),
        ("HS1", 20.0),
    ]
    kink_results = []
    for host_name, min_box in host_specs:
        H3_h, X_h, _ = load_genice3_structure(host_name, min_box_A=min_box)
        mw_h = run_lammps_mw_relax(WORK / f"host_{host_name}", H3_h, X_h)
        H3_hr, X_hr = read_lmp_data(WORK / f"host_{host_name}" / "mw_tri.data")
        desc_h = extract_universal_regge_descriptors(H3_hr, X_hr)
        assert desc_h["ok"]
        pred_h = {mn: predict_model(m, desc_h) for mn, m in fk_models.items()}

        found_defects = 0
        for rank in range(0, 60, 5):
            if found_defects >= 3:
                break
            H3_d, X_d, ok_sw = make_www_bond_switch(H3_hr, X_hr, edge_rank=rank)
            if not ok_sw:
                continue
            d_label = f"{host_name}_www{rank}"
            mw_d = run_lammps_mw_relax(WORK / f"defect_{d_label}", H3_d, X_d)
            H3_dr, X_dr = read_lmp_data(WORK / f"defect_{d_label}" / "mw_tri.data")
            desc_d = extract_universal_regge_descriptors(H3_dr, X_dr)
            if not desc_d["ok"]:
                continue
            # Verify it actually created a new topology (non-zero 4-rings or 7-rings, and E_def > E_host)
            de_per_water = mw_d["mw_e0_kj_mol"] - mw_h["mw_e0_kj_mol"]
            if de_per_water < 1e-4 or (desc_d["f_q4"] == 0 and desc_d["f_q7"] == 0):
                continue

            found_defects += 1
            e_def_total_kj = de_per_water * mw_d["nat"]
            pred_d = {mn: predict_model(m, desc_d) for mn, m in fk_models.items()}
            pred_e_def_4p = (pred_d["Regge_4p"] - pred_h["Regge_4p"]) * mw_d["nat"]
            pred_e_def_5p = (pred_d["Regge_5p"] - pred_h["Regge_5p"]) * mw_d["nat"]
            pred_e_def_6p = (pred_d["Regge_6p"] - pred_h["Regge_6p"]) * mw_d["nat"]
            ds_el_total = (desc_d["s_el_inf"] - desc_h["s_el_inf"]) * mw_d["nat"]
            ds_loc_total = (desc_d["s_loc"] - desc_h["s_loc"]) * mw_d["nat"]

            print(
                f"  {d_label:12s} | N={mw_d['nat']:4d} | E_def={e_def_total_kj:6.2f} kJ/def "
                f"(dE={de_per_water*1000:5.1f} J/mol) | "
                f"f4={desc_d['f_q4']:.4f}, f7={desc_d['f_q7']:.4f} | "
                f"N*dS_el={ds_el_total:.4f} | "
                f"Pred4={pred_e_def_4p:6.2f} | Pred5={pred_e_def_5p:6.2f} | Pred6={pred_e_def_6p:6.2f} kJ/def"
            )
            kink_results.append({
                "name": d_label,
                "host": host_name,
                "nw": mw_d["nat"],
                "host_e0": mw_h["mw_e0_kj_mol"],
                "def_e0": mw_d["mw_e0_kj_mol"],
                "de_per_water_j": de_per_water * 1000.0,
                "e_def_total_kj": e_def_total_kj,
                "pred_e_def_4p_kj": pred_e_def_4p,
                "pred_e_def_5p_kj": pred_e_def_5p,
                "pred_e_def_6p_kj": pred_e_def_6p,
                "n_ds_el_inf": ds_el_total,
                "n_ds_loc": ds_loc_total,
                "f_q4": desc_d["f_q4"],
                "f_q7": desc_d["f_q7"],
                "s_el_inf": desc_d["s_el_inf"],
                "host_s_el_inf": desc_h["s_el_inf"],
            })

    out = {
        "fk_models": fk_models,
        "nonyk_results": results,
        "kink_results": kink_results,
        "elapsed_s": time.time() - t0,
    }
    (DATA / "nonyk_kink_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved results to {DATA / 'nonyk_kink_results.json'} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
