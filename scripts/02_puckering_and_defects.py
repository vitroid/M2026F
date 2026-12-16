#!/usr/bin/env python3
"""Phase 2 (self-contained, sandbox-safe):
  1. Re-analyze ALL relaxed non-FK structures in `work/nonyk_kinks/genice3_*` (excluding
     duplicate HS2 == C14, reporting collapsed structures explicitly, and including ice0,
     ice17, CRN1, CRN2):
       - Exact angle-averaged intra-vertex ring strain <delta_q^2>_ang = (1/6N) sum_{i,a} delta_{q_{i,a}}^2
         (consistent with kappa_i = (1/6) sum_a delta_{q_{i,a}}, fixing the SOD definition mismatch)
       - Exact Moore-Penrose biharmonic S_bih(inf), S_bih(4), harmonic S_el(inf), S_el(2), S_loc, S_grad
       - Direct geometric out-of-plane ring puckering RMSD z_rms (Angstrom) per ring size q
       - Zero-refit extrapolation from FK-trained 1p S_bih(inf), 1p S_bih(4), and 4p/5p models
  2. Multi-site symmetry-inequivalent WWW 4/7-ring topological defects in pure FK hosts
     (CS1, CS2, TS1, HS1):
       - Group candidate 4-atom chains by local topological/geometric signature to sample genuinely
         distinct sites (not symmetry-equivalent duplicates!)
       - Relax each in mW via LAMMPS, verify strict 4-coordination, deduplicate relaxed states
       - Measure ring puckering z_rms of newly formed 4-rings and 7-rings vs host 5/6-rings
  3. Supercell size-convergence test (periodic image elastic interaction) for WWW defects
     in CS2 (N=136 vs 1088), TS1 (N=344 vs 688), and HS1 (N=320 vs 640 vs 1280).

Outputs `data/nonyk_puckering_defects_full.json`.
"""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import networkx as nx
import numpy as np
import pairlist as pl
from scipy import sparse
from scipy.sparse.linalg import spsolve

ROOT = Path(__file__).resolve().parent.parent
FF_MW = ROOT / "ff" / "mW.sw"
WORK = ROOT / "work" / "nonyk_kinks"
WORK_MULTI = ROOT / "work" / "www_multisite"
DATA = ROOT / "data"
WORK_MULTI.mkdir(parents=True, exist_ok=True)

LMP_BIN = "/opt/homebrew/bin/lmp_serial"
KCAL_TO_KJ = 4.184
AVOGADRO = 6.02214076e23
THETA_T = math.acos(1.0 / 3.0)
Q0 = 2.0 * math.pi / THETA_T


def delta_q(q: int) -> float:
    return (Q0 - q) * THETA_T


def write_lmp_data(path: Path, H3: np.ndarray, X: np.ndarray) -> None:
    ax, bx, cx = H3[0, 0], H3[0, 1], H3[0, 2]
    by, cy = H3[1, 1], H3[1, 2]
    cz = H3[2, 2]
    is_tri = abs(bx) > 1e-8 or abs(cx) > 1e-8 or abs(cy) > 1e-8
    lines = [
        "LAMMPS mW structure",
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


def replicate_cell(H3: np.ndarray, X: np.ndarray, reps: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
    rx, ry, rz = reps
    if reps == (1, 1, 1):
        return H3.copy(), X.copy()
    X_list = []
    for ix in range(rx):
        for iy in range(ry):
            for iz in range(rz):
                shift = H3 @ np.array([ix, iy, iz], dtype=float)
                X_list.append(X + shift[None, :])
    H3_new = H3.copy()
    H3_new[:, 0] *= rx
    H3_new[:, 1] *= ry
    H3_new[:, 2] *= rz
    return H3_new, np.vstack(X_list)


def run_lammps_mw_relax(work_dir: Path, H3: np.ndarray, X: np.ndarray) -> dict:
    work_dir.mkdir(parents=True, exist_ok=True)
    init_data = work_dir / "init.data"
    out_data = work_dir / "mw_tri.data"
    in_file = work_dir / "relax.in"
    log_file = work_dir / "relax.log"
    res_json = work_dir / "mw_result.json"

    if res_json.exists() and out_data.exists():
        return json.loads(res_json.read_text(encoding="utf-8"))

    write_lmp_data(init_data, H3, X)
    script = f"""units real
atom_style atomic
boundary p p p
read_data {init_data}
change_box all triclinic
pair_style sw
pair_coeff * * {FF_MW} mW
neighbor 2.0 bin
neigh_modify every 1 delay 0 check yes

min_style cg
minimize 1.0e-12 1.0e-12 10000 100000

fix 1 all box/relax tri 0.0 vmax 0.002 nreset 20
min_style cg
minimize 1.0e-12 1.0e-12 15000 150000
unfix 1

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


def build_periodic_graph(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> nx.Graph:
    H3_inv = np.linalg.inv(H3)
    S = np.ascontiguousarray((X @ H3_inv.T) % 1.0)
    cell_rows = np.ascontiguousarray(H3.T)
    N = len(X)
    G = nx.Graph()
    G.add_nodes_from(range(N))
    for i, j, _ in pl.pairs_iter(S, rcut, cell_rows):
        G.add_edge(int(i), int(j))
    return G


def exact_pinv_solve(L: sparse.csr_matrix, rhs: np.ndarray) -> np.ndarray:
    rhs_c = rhs - float(np.mean(rhs))
    L_red = L[1:, 1:].tocsc()
    sol_red = spsolve(L_red, rhs_c[1:])
    sol = np.empty_like(rhs_c)
    sol[0] = 0.0
    sol[1:] = sol_red
    sol -= float(np.mean(sol))
    return sol


def ring_puckering_rmsd(cyc: list[int], X: np.ndarray, H3: np.ndarray, H3_inv: np.ndarray) -> float:
    q = len(cyc)
    pts = np.zeros((q, 3), dtype=float)
    pts[0] = X[cyc[0]]
    for k in range(1, q):
        dv = X[cyc[k]] - X[cyc[k - 1]]
        ds = H3_inv @ dv
        ds -= np.round(ds)
        pts[k] = pts[k - 1] + H3 @ ds
    pts -= pts.mean(axis=0, keepdims=True)
    sv = np.linalg.svd(pts, compute_uv=False)
    return float(sv[-1] / math.sqrt(q))


def extract_universal_with_puckering(H3: np.ndarray, X: np.ndarray, rcut: float = 3.35) -> dict:
    """Universal shortest-path-per-angle Regge descriptors + exact biharmonic + direct ring puckering."""
    H3_inv = np.linalg.inv(H3)
    heights = 1.0 / np.linalg.norm(H3_inv, axis=1)
    reps = tuple(max(1, int(math.ceil(15.0 / h))) for h in heights)
    H3_r, X_r = replicate_cell(H3, X, reps)
    H3_inv_r = np.linalg.inv(H3_r)

    G = build_periodic_graph(H3_r, X_r, rcut=rcut)
    N = G.number_of_nodes()
    degs = [G.degree(i) for i in range(N)]
    used_rc = rcut
    if min(degs) != 4 or max(degs) != 4:
        for rc in (3.15, 3.25, 3.45, 3.55, 3.65):
            G = build_periodic_graph(H3_r, X_r, rcut=rc)
            degs = [G.degree(i) for i in range(N)]
            if min(degs) == 4 and max(degs) == 4:
                used_rc = rc
                break
        else:
            return {"ok": False, "reason": f"not_4coord(min={min(degs)},max={max(degs)})"}

    if not nx.is_connected(G):
        return {"ok": False, "reason": "disconnected_graph"}

    adj = [list(G.neighbors(i)) for i in range(N)]
    angle_qs = np.zeros((N, 6), dtype=int)
    puck_by_q: dict[int, list[float]] = {}
    all_angle_pucks = []
    q_hist = Counter()

    for i in range(N):
        nbrs = adj[i]
        pair_idx = 0
        for a_idx in range(4):
            src = nbrs[a_idx]
            targets = set(nbrs[a_idx + 1 :])
            if not targets:
                continue
            parent = {src: -1}
            dist = {src: 0}
            dq_bfs = deque([src])
            found = {}
            while dq_bfs and len(found) < len(targets):
                u = dq_bfs.popleft()
                du = dist[u]
                if du >= 10:
                    continue
                for w in adj[u]:
                    if w == i or w in dist:
                        continue
                    dist[w] = du + 1
                    parent[w] = u
                    if w in targets:
                        found[w] = du + 1
                    dq_bfs.append(w)
            for b_idx in range(a_idx + 1, 4):
                nb = nbrs[b_idx]
                if nb in found:
                    # Reconstruct shortest cycle [i, src, ..., nb]
                    path = []
                    cur = nb
                    while cur != -1:
                        path.append(cur)
                        cur = parent[cur]
                    path.reverse()
                    cyc = [i] + path
                    q_val = len(cyc)
                    z_rms = ring_puckering_rmsd(cyc, X_r, H3_r, H3_inv_r)
                    puck_by_q.setdefault(q_val, []).append(z_rms)
                    all_angle_pucks.append(z_rms)
                else:
                    q_val = 12
                angle_qs[i, pair_idx] = q_val
                q_hist[q_val] += 1
                pair_idx += 1

    est_ring_counts = {q: cnt / q for q, cnt in q_hist.items()}
    tot_rings_est = sum(est_ring_counts.values())
    q_bar_ring = sum(q * c for q, c in est_ring_counts.items()) / tot_rings_est
    q_bar_ang = float(np.mean(angle_qs))
    q_diff = q_bar_ring - Q0
    s_glob = q_diff ** 2

    dq_mat = (Q0 - angle_qs) * THETA_T
    kappa_v = np.mean(dq_mat, axis=1)
    dq2_ang = float(np.mean(dq_mat ** 2))
    dq2_ring = sum(c * (delta_q(q) ** 2) for q, c in est_ring_counts.items()) / tot_rings_est

    kappa_bar = float(np.mean(kappa_v))
    kappa_c = kappa_v - kappa_bar
    s_loc = float(np.mean(kappa_c ** 2))

    rows, cols = [], []
    for u, v in G.edges():
        rows.extend([u, v])
        cols.extend([v, u])
    A = sparse.csr_matrix((np.ones(len(rows), dtype=float), (rows, cols)), shape=(N, N))
    L = sparse.diags(np.full(N, 4.0), format="csr") - A

    s_grad = float(kappa_c @ (L @ kappa_c)) / N

    phi1 = exact_pinv_solve(L, kappa_c)
    s_el_inf = float(kappa_c @ phi1) / N
    s_bih_inf = float(phi1 @ phi1) / N

    M2 = (L + sparse.diags(np.full(N, 0.25), format="csr")).tocsc()
    sol2 = spsolve(M2, kappa_c)
    sol2 -= float(np.mean(sol2))
    s_el_xi2 = float(kappa_c @ sol2) / N

    M4 = (L + sparse.diags(np.full(N, 0.0625), format="csr")).tocsc()
    sol4 = spsolve(M4, kappa_c)
    sol4 -= float(np.mean(sol4))
    s_bih_xi4 = float(sol4 @ sol4) / N

    ring_fracs = {q: est_ring_counts.get(q, 0.0) / tot_rings_est for q in sorted(q_hist.keys())}
    angle_fracs = {q: cnt / (6.0 * N) for q, cnt in sorted(q_hist.items())}
    puck_stats = {str(q): float(np.mean(vs)) for q, vs in sorted(puck_by_q.items())}

    return {
        "ok": True,
        "rcut_used": used_rc,
        "n_waters_rep": N,
        "q_bar": q_bar_ring,
        "q_bar_ang": q_bar_ang,
        "q_diff": q_diff,
        "s_glob": s_glob,
        "kappa_bar": kappa_bar,
        "dq2_ang": dq2_ang,
        "dq2_ring": dq2_ring,
        "s_loc": s_loc,
        "s_grad": s_grad,
        "s_el_xi2.0": s_el_xi2,
        "s_el_inf": s_el_inf,
        "s_bih_xi4.0": s_bih_xi4,
        "s_bih_inf": s_bih_inf,
        "f_q4_ring": ring_fracs.get(4, 0.0),
        "f_q5_ring": ring_fracs.get(5, 0.0),
        "f_q6_ring": ring_fracs.get(6, 0.0),
        "f_q7_ring": ring_fracs.get(7, 0.0),
        "f_qge8_ring": sum(v for k, v in ring_fracs.items() if k >= 8),
        "f_q4_ang": angle_fracs.get(4, 0.0),
        "f_q5_ang": angle_fracs.get(5, 0.0),
        "f_q6_ang": angle_fracs.get(6, 0.0),
        "f_q7_ang": angle_fracs.get(7, 0.0),
        "f_qge8_ang": sum(v for k, v in angle_fracs.items() if k >= 8),
        "puck_by_q_A": puck_stats,
        "puck_mean_A": float(np.mean(all_angle_pucks)) if all_angle_pucks else 0.0,
    }


def enumerate_distinct_www_chains(H3: np.ndarray, X: np.ndarray) -> list[tuple[tuple, tuple[int, int, int, int]]]:
    """Enumerate valid 4-atom chains a-b-c-d and select one representative per geometric/topological class."""
    G = build_periodic_graph(H3, X, rcut=3.35)
    H3_inv = np.linalg.inv(H3)

    def min_img(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        ds = H3_inv @ (p2 - p1)
        ds -= np.round(ds)
        return H3 @ ds

    # Quick vertex shortest-ring count signature
    adj = [list(G.neighbors(i)) for i in range(G.number_of_nodes())]
    v_n6 = np.zeros(G.number_of_nodes(), dtype=int)
    for i in range(G.number_of_nodes()):
        nbrs = adj[i]
        for a_i in range(4):
            src = nbrs[a_i]
            targs = set(nbrs[a_i + 1 :])
            if not targs:
                continue
            dist = {src: 0}
            q = deque([src])
            while q:
                u = q.popleft()
                if dist[u] >= 4:
                    continue
                for w in adj[u]:
                    if w == i or w in dist:
                        continue
                    dist[w] = dist[u] + 1
                    q.append(w)
            for nb in targs:
                if dist.get(nb, 9) + 2 == 6:
                    v_n6[i] += 1

    by_class: dict[tuple, tuple[float, tuple[int, int, int, int]]] = {}
    for b, c in sorted(G.edges()):
        nb_b = [u for u in adj[b] if u != c]
        nb_c = [u for u in adj[c] if u != b]
        for a in nb_b:
            for d in nb_c:
                if a == d or G.has_edge(a, c) or G.has_edge(b, d) or G.has_edge(a, d):
                    continue
                dac = float(np.linalg.norm(min_img(X[a], X[c])))
                dbd = float(np.linalg.norm(min_img(X[b], X[d])))
                dad = float(np.linalg.norm(min_img(X[a], X[d])))
                # Symmetry-invariant class key
                pair_d = tuple(sorted([round(dac, 2), round(dbd, 2)]))
                bc_n6 = tuple(sorted([int(v_n6[b]), int(v_n6[c])]))
                ad_n6 = tuple(sorted([int(v_n6[a]), int(v_n6[d])]))
                key = (pair_d, round(dad, 1), bc_n6, ad_n6)
                score = dac + dbd
                if key not in by_class or score < by_class[key][0]:
                    by_class[key] = (score, (a, b, c, d))

    # Sort classes by shortest switch distance first
    ranked = sorted(by_class.items(), key=lambda kv: kv[1][0])
    return [(k, v[1]) for k, v in ranked]


def apply_www_switch(
    H3: np.ndarray, X: np.ndarray, chain: tuple[int, int, int, int], alpha_blend: float = 0.65
) -> tuple[np.ndarray, np.ndarray, bool]:
    a, b, c, d = chain
    G = build_periodic_graph(H3, X, rcut=3.35)
    H3_inv = np.linalg.inv(H3)

    def min_img(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        ds = H3_inv @ (p2 - p1)
        ds -= np.round(ds)
        return H3 @ ds

    X_new = X.copy()
    pb = X[b]
    pa = pb + min_img(pb, X[a])
    pc = pb + min_img(pb, X[c])
    pd = pc + min_img(pc, X[d])
    mid = 0.5 * (pb + pc)
    dir_ac = pa - pd
    nrm = float(np.linalg.norm(dir_ac))
    if nrm < 1e-6:
        return H3, X, False
    u = dir_ac / nrm
    pb_new = mid - 1.38 * u
    pc_new = mid + 1.38 * u
    nb_b_new = [u_n for u_n in G.neighbors(b) if u_n not in (a, c)] + [d]
    nb_c_new = [u_n for u_n in G.neighbors(c) if u_n not in (b, d)] + [a]
    cent_b = np.mean([pb + min_img(pb, X[u_n]) for u_n in nb_b_new], axis=0)
    cent_c = np.mean([pc + min_img(pc, X[u_n]) for u_n in nb_c_new], axis=0)
    pb_final = alpha_blend * pb_new + (1.0 - alpha_blend) * cent_b
    pc_final = alpha_blend * pc_new + (1.0 - alpha_blend) * cent_c
    X_new[b] = H3 @ ((H3_inv @ pb_final) % 1.0)
    X_new[c] = H3 @ ((H3_inv @ pc_final) % 1.0)
    return H3, X_new, True


def map_chain_to_supercell(
    chain: tuple[int, int, int, int],
    H3_b: np.ndarray,
    X_b: np.ndarray,
    H3_s: np.ndarray,
    X_s: np.ndarray,
) -> tuple[int, int, int, int]:
    """Map a 4-atom chain (a,b,c,d) from base cell to a replicated supercell preserving exact bonds."""
    a, b, c, d = chain
    H3_b_inv = np.linalg.inv(H3_b)
    H3_s_inv = np.linalg.inv(H3_s)

    def min_img_b(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
        ds = H3_b_inv @ (p2 - p1)
        ds -= np.round(ds)
        return H3_b @ ds

    pb = X_b[b]
    pa = pb + min_img_b(pb, X_b[a])
    pc = pb + min_img_b(pb, X_b[c])
    pd = pc + min_img_b(pc, X_b[d])

    mapped = []
    for pt in (pa, pb, pc, pd):
        dv = X_s - pt[None, :]
        ds = (H3_s_inv @ dv.T).T
        ds -= np.round(ds)
        dr = (H3_s @ ds.T).T
        dists = np.linalg.norm(dr, axis=1)
        idx = int(np.argmin(dists))
        if dists[idx] > 0.15:
            raise RuntimeError(f"Failed to map chain atom to supercell (min dist={dists[idx]:.3f} A)")
        mapped.append(idx)
    return (mapped[0], mapped[1], mapped[2], mapped[3])


def _eval_www_candidate(args):
    host_name, c_idx, chain_s, H3_h, X_h, mw_h_e0, desc_h, pred_h, models = args
    for blend in (0.65, 0.50):
        H3_d, X_d, ok_sw = apply_www_switch(H3_h, X_h, chain_s, alpha_blend=blend)
        if not ok_sw:
            continue
        tag = f"{host_name}_large_cls{c_idx:03d}_b{int(blend*100)}"
        mw_d = run_lammps_mw_relax(WORK_MULTI / tag, H3_d, X_d)
        H3_dr, X_dr = read_lmp_data(WORK_MULTI / tag / "mw_tri.data")
        desc_d = extract_universal_with_puckering(H3_dr, X_dr)
        if not desc_d["ok"]:
            continue
        de_w = mw_d["mw_e0_kj_mol"] - mw_h_e0
        if de_w < 1e-5 or (desc_d["f_q4_ang"] == 0.0 and desc_d["f_q7_ang"] == 0.0):
            continue
        e_def = de_w * mw_d["nat"]
        pred_d = predict_models(models, desc_d)
        pred_e_defs = {mn: (pred_d[mn] - pred_h[mn]) * mw_d["nat"] for mn in models}
        return {
            "c_idx": c_idx,
            "tag": tag,
            "host": host_name,
            "nw": mw_d["nat"],
            "e_def_kj": e_def,
            "pred_e_def_kj": pred_e_defs,
            "n_ds_el_inf": (desc_d["s_el_inf"] - desc_h["s_el_inf"]) * mw_d["nat"],
            "n_ds_bih_inf": (desc_d["s_bih_inf"] - desc_h["s_bih_inf"]) * mw_d["nat"],
            "f_q4_ang": desc_d["f_q4_ang"],
            "f_q7_ang": desc_d["f_q7_ang"],
            "puck_by_q_A": desc_d["puck_by_q_A"],
            "host_puck_by_q_A": desc_h["puck_by_q_A"],
        }
    return None


def load_fk_trained_models() -> dict:
    bench = json.loads((DATA / "fk_benchmarks_full.json").read_text(encoding="utf-8"))
    mw_b = bench["benchmarks"]["mW_74"]
    model_cols = {
        "M2_Biharmonic_1p": ["s_bih_inf"],
        "M3_Biharmonic_xi4_1p": ["s_bih_xi4.0"],
        "M6_ReggeGreen_4p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad"],
        "M7_ReggeGreen_5p": ["s_el_inf", "s_el_xi2.0", "s_loc", "s_grad", "q_diff"],
    }
    models = {}
    for mn, cols in model_cols.items():
        models[mn] = {
            "cols": cols,
            "w": np.array(mw_b[mn]["w"], dtype=float),
            "intercept": float(mw_b[mn]["intercept"]),
        }
    return models


def predict_models(models: dict, desc: dict) -> dict[str, float]:
    out = {}
    for mn, m in models.items():
        x = np.array([desc[c] for c in m["cols"]], dtype=float)
        out[mn] = m["intercept"] + float(x @ m["w"])
    return out


def main() -> None:
    t0 = time.time()
    models = load_fk_trained_models()

    # --- PART 1: Complete non-FK structure diagnostic (excluding duplicate HS2 == C14) ---
    nonyk_specs = [
        ("CS1", "FK_ref"),
        ("CS2", "FK_ref"),
        ("TS1", "FK_ref"),
        ("HS1", "FK_ref"),
        ("zra-d", "SpaceFullerene"),
        ("delta", "SpaceFullerene"),
        ("HS3", "Clathrate_nonFK"),
        ("NON", "Clathrasil_nonFK"),
        ("SGT", "Clathrasil_nonFK"),
        ("DDR", "Clathrasil_nonFK"),
        ("SOD", "Zeolite_4_6"),
        ("ice0", "Ice_5_6_7"),
        ("ice17", "Ice_porous"),
        ("Ih", "Ice_pure6"),
        ("Ic", "Ice_pure6"),
        ("CRN1", "Amorphous_CRN"),
        ("CRN2", "Amorphous_CRN"),
        ("CRN3", "Amorphous_CRN"),
    ]

    nonyk_rows = []
    collapsed_list = []
    print("================ PART 1: ALL Non-FK Structures + Direct Ring Puckering ================")
    for name, cat in nonyk_specs:
        d = WORK / f"genice3_{name}"
        if not (d / "mw_tri.data").exists():
            continue
        mw = json.loads((d / "mw_result.json").read_text(encoding="utf-8"))
        H3, X = read_lmp_data(d / "mw_tri.data")
        desc = extract_universal_with_puckering(H3, X)
        if not desc["ok"]:
            collapsed_list.append({"name": name, "category": cat, "reason": desc["reason"], "mw_e0": mw["mw_e0_kj_mol"]})
            print(f"  {name:8s} ({cat:16s}): COLLAPSED ({desc['reason']})")
            continue
        preds = predict_models(models, desc)
        rec = {
            "name": name,
            "category": cat,
            "nw": mw["nat"],
            "mw_e0": mw["mw_e0_kj_mol"],
            "mw_vw": mw["mw_vw_cm3_mol"],
            "preds": preds,
            **desc,
        }
        nonyk_rows.append(rec)
        puck_str = ", ".join(f"q{k}:{v:.3f}" for k, v in desc["puck_by_q_A"].items())
        print(
            f"  {name:7s} | mW={mw['mw_e0_kj_mol']:7.3f} | Bih1p={preds['M2_Biharmonic_1p']:7.3f} "
            f"| Bih4={preds['M3_Biharmonic_xi4_1p']:7.3f} | 4p={preds['M6_ReggeGreen_4p']:7.3f} "
            f"| <d2>_ang={desc['dq2_ang']:.3f} | S_bih={desc['s_bih_inf']*1000:6.2f} | puck(A)=[{puck_str}]"
        )

    # --- PART 2: Multi-site symmetry-inequivalent WWW 4/7-ring defects (matched large supercells >= 40 A) ---
    print("\n================ PART 2: Multi-Site Symmetry-Inequivalent WWW Defects (Matched Large Supercells) ================")
    host_plans = [
        ("CS1", WORK / "host_CS1" / "mw_tri.data", (2, 2, 2)),     # N=2944, 46.4 x 46.4 x 46.4 A
        ("CS2", WORK / "genice3_CS2" / "mw_tri.data", (3, 3, 3)),  # N=3672, 50.1 x 50.1 x 50.1 A
        ("TS1", WORK / "host_TS1" / "mw_tri.data", (2, 2, 2)),     # N=2752, 44.8 x 44.8 x 46.8 A
        ("HS1", WORK / "host_HS1" / "mw_tri.data", (2, 2, 2)),     # N=2560, 40.1 x 46.3 x 47.0 A
    ]
    multisite_results = {}
    for host_name, base_path, reps in host_plans:
        H3_b, X_b = read_lmp_data(base_path)
        classes = enumerate_distinct_www_chains(H3_b, X_b)

        H3_s, X_s = replicate_cell(H3_b, X_b, reps)
        mw_h = run_lammps_mw_relax(WORK_MULTI / f"host_large_{host_name}", H3_s, X_s)
        H3_h, X_h = read_lmp_data(WORK_MULTI / f"host_large_{host_name}" / "mw_tri.data")
        min_h = float(np.min(1.0 / np.linalg.norm(np.linalg.inv(H3_h), axis=1)))
        desc_h = extract_universal_with_puckering(H3_h, X_h)
        assert desc_h["ok"]
        pred_h = predict_models(models, desc_h)

        print(f"\nHost {host_name} (matched supercell N={mw_h['nat']}, minH={min_h:.1f} A, {len(classes)} distinct chain classes):")
        step = max(1, len(classes) // 20)
        trial_indices = list(range(0, min(len(classes), 15))) + list(range(15, len(classes), step))
        trial_indices = sorted(set(trial_indices))[:25]

        tasks = []
        for c_idx in trial_indices:
            _, chain_b = classes[c_idx]
            chain_s = map_chain_to_supercell(chain_b, H3_b, X_b, H3_h, X_h)
            tasks.append((host_name, c_idx, chain_s, H3_h, X_h, mw_h["mw_e0_kj_mol"], desc_h, pred_h, models))

        with ProcessPoolExecutor(max_workers=6) as ex:
            cand_results = list(ex.map(_eval_www_candidate, tasks))

        seen_sigs = set()
        host_defs = []
        for rec in cand_results:
            if rec is None or len(host_defs) >= 8:
                continue
            sig = (
                round(rec["e_def_kj"], 2),
                round(rec["n_ds_bih_inf"], 3),
                round(rec["f_q4_ang"] * rec["nw"], 2),
                round(rec["f_q7_ang"] * rec["nw"], 2),
            )
            if sig in seen_sigs:
                continue
            seen_sigs.add(sig)
            rec.pop("c_idx", None)
            host_defs.append(rec)
            print(
                f"  {rec['tag']:24s} | E_def={rec['e_def_kj']:6.2f} kJ/def | Bih1p={rec['pred_e_def_kj']['M2_Biharmonic_1p']:6.1f} "
                f"| Bih4={rec['pred_e_def_kj']['M3_Biharmonic_xi4_1p']:6.1f} | 4p={rec['pred_e_def_kj']['M6_ReggeGreen_4p']:6.1f} "
                f"| puck(4/7)=({rec['puck_by_q_A'].get('4', float('nan')):.3f}/{rec['puck_by_q_A'].get('7', float('nan')):.3f} A)"
            )

        e_vals = [x["e_def_kj"] for x in host_defs]
        multisite_results[host_name] = {
            "n_distinct": len(host_defs),
            "nw": mw_h["nat"],
            "min_box_height_A": min_h,
            "e_def_mean_kj": float(np.mean(e_vals)) if e_vals else None,
            "e_def_sd_kj": float(np.std(e_vals, ddof=1)) if len(e_vals) > 1 else 0.0,
            "e_def_min_kj": float(np.min(e_vals)) if e_vals else None,
            "e_def_max_kj": float(np.max(e_vals)) if e_vals else None,
            "defects": host_defs,
        }
        if e_vals:
            p4_vals = [x["pred_e_def_kj"]["M3_Biharmonic_xi4_1p"] for x in host_defs]
            print(
                f"  -> {host_name} summary (n={len(e_vals)} distinct, N={mw_h['nat']}): "
                f"E_def = {np.mean(e_vals):.2f} +/- {np.std(e_vals, ddof=1) if len(e_vals)>1 else 0:.2f} kJ/def "
                f"(range {np.min(e_vals):.2f}-{np.max(e_vals):.2f}); "
                f"Bih4 = {np.mean(p4_vals):.1f} +/- {np.std(p4_vals, ddof=1) if len(p4_vals)>1 else 0:.1f}"
            )

    # --- PART 3: Supercell Size-Convergence Check (Periodic Image Interaction) ---
    print("\n================ PART 3: Supercell Size Convergence for WWW Defects ================")
    size_conv = []
    conv_plans = [
        ("CS1", WORK / "host_CS1" / "mw_tri.data", [(1, 1, 1), (2, 2, 2)]),
        ("CS2", WORK / "genice3_CS2" / "mw_tri.data", [(1, 1, 1), (2, 2, 2), (3, 3, 3)]),
        ("TS1", WORK / "host_TS1" / "mw_tri.data", [(1, 1, 1), (1, 1, 2), (2, 2, 2)]),
        ("HS1", WORK / "host_HS1" / "mw_tri.data", [(1, 1, 1), (2, 1, 1), (2, 2, 2)]),
    ]
    for host_name, base_path, rep_list in conv_plans:
        H3_b, X_b = read_lmp_data(base_path)
        classes_b = enumerate_distinct_www_chains(H3_b, X_b)
        chosen_chain = None
        for c_idx in range(min(10, len(classes_b))):
            _, ch = classes_b[c_idx]
            H3_t, X_t, ok_s = apply_www_switch(H3_b, X_b, ch, alpha_blend=0.65)
            if not ok_s:
                continue
            mw_t = run_lammps_mw_relax(WORK_MULTI / f"conv_probe_{host_name}_{c_idx}", H3_t, X_t)
            H3_tr, X_tr = read_lmp_data(WORK_MULTI / f"conv_probe_{host_name}_{c_idx}" / "mw_tri.data")
            desc_t = extract_universal_with_puckering(H3_tr, X_tr)
            if desc_t["ok"] and (desc_t["f_q4_ang"] > 0 or desc_t["f_q7_ang"] > 0):
                chosen_chain = ch
                break
        if chosen_chain is None:
            continue

        host_conv = []
        for reps in rep_list:
            H3_s, X_s = replicate_cell(H3_b, X_b, reps)
            tag_h = f"conv_host_{host_name}_{reps[0]}x{reps[1]}x{reps[2]}"
            mw_hs = run_lammps_mw_relax(WORK_MULTI / tag_h, H3_s, X_s)
            H3_hr, X_hr = read_lmp_data(WORK_MULTI / tag_h / "mw_tri.data")
            desc_hs = extract_universal_with_puckering(H3_hr, X_hr)
            pred_hs = predict_models(models, desc_hs)
            mapped_chain = map_chain_to_supercell(chosen_chain, H3_b, X_b, H3_hr, X_hr)
            H3_ds, X_ds, ok_s = apply_www_switch(H3_hr, X_hr, mapped_chain, alpha_blend=0.65)
            assert ok_s
            tag_d = f"conv_def_{host_name}_{reps[0]}x{reps[1]}x{reps[2]}"
            mw_ds = run_lammps_mw_relax(WORK_MULTI / tag_d, H3_ds, X_ds)
            H3_dr, X_dr = read_lmp_data(WORK_MULTI / tag_d / "mw_tri.data")
            desc_ds = extract_universal_with_puckering(H3_dr, X_dr)
            e_def = (mw_ds["mw_e0_kj_mol"] - mw_hs["mw_e0_kj_mol"]) * mw_ds["nat"]
            pred_ds = predict_models(models, desc_ds) if desc_ds["ok"] else {}
            pred_inf = (pred_ds["M2_Biharmonic_1p"] - pred_hs["M2_Biharmonic_1p"]) * mw_ds["nat"] if desc_ds["ok"] else None
            pred_xi4 = (pred_ds["M3_Biharmonic_xi4_1p"] - pred_hs["M3_Biharmonic_xi4_1p"]) * mw_ds["nat"] if desc_ds["ok"] else None
            rec = {
                "host": host_name,
                "reps": list(reps),
                "nw": mw_ds["nat"],
                "e_def_kj": e_def,
                "pred_bih_inf_kj": pred_inf,
                "pred_bih_xi4_kj": pred_xi4,
                "ok_4coord": desc_ds["ok"],
                "min_box_height_A": float(np.min(1.0 / np.linalg.norm(np.linalg.inv(H3_hr), axis=1))),
            }
            host_conv.append(rec)
            print(
                f"  {host_name} rep={reps} (N={mw_ds['nat']:4d}, minH={rec['min_box_height_A']:.1f} A): "
                f"E_def={e_def:.2f} | Bih4={pred_xi4 if pred_xi4 else -1:.1f} | Bih_inf={pred_inf if pred_inf else -1:.1f} kJ/def (4coord={desc_ds['ok']})"
            )
        size_conv.extend(host_conv)

    out = {
        "nonyk_rows": nonyk_rows,
        "collapsed_nonyk": collapsed_list,
        "multisite_www": multisite_results,
        "supercell_convergence": size_conv,
        "elapsed_s": time.time() - t0,
    }
    (DATA / "nonyk_puckering_defects_full.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nSaved Phase 2 results to {DATA / 'nonyk_puckering_defects_full.json'} in {time.time()-t0:.1f}s.")


if __name__ == "__main__":
    main()
