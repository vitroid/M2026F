#!/usr/bin/env python3
"""Generate publication-grade Figure 1 (`figures/major_skeleton_disclinations.png`):
  3 large, crisp panels showing the exact 3D hydrogen-bond networks, shaded 6-membered
  water rings, and 6-ring disclination line networks (major skeletons) extracted from
  relaxed mW structures of CS-II, CS-I, and HS-I in a matched 20.5 A cubic volume.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import networkx as nx
import numpy as np
import pairlist as pl
from cycless.cycles import cycles_iter
from cycless.polyhed import polyhedra_iter

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "work" / "nonyk_kinks"
FIGS = ROOT / "figures"
FIGS.mkdir(parents=True, exist_ok=True)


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


def extract_major_skeleton(H3: np.ndarray, X: np.ndarray) -> dict:
    H3_inv = np.linalg.inv(H3)
    S = np.ascontiguousarray((X @ H3_inv.T) % 1.0)
    G = nx.Graph()
    G.add_nodes_from(range(len(X)))
    for i, j, _ in pl.pairs_iter(S, 3.35, np.ascontiguousarray(H3.T)):
        G.add_edge(int(i), int(j))

    cycs = [tuple(c) for c in cycles_iter(G, maxsize=6)]
    polys = list(polyhedra_iter(cycs, maxnfaces=16))

    cage_centers = []
    cage_nfaces = []
    ring6_to_cages: dict[int, list[int]] = {}
    for ci, poly in enumerate(polys):
        verts = sorted({v for rid in poly for v in cycs[rid]})
        ref = X[verts[0]]
        pts = []
        for v in verts:
            dv = X[v] - ref
            ds = H3_inv @ dv
            ds -= np.round(ds)
            pts.append(ref + H3 @ ds)
        cent = np.mean(pts, axis=0)
        sc = (H3_inv @ cent) % 1.0
        cage_centers.append(H3 @ sc)
        cage_nfaces.append(len(poly))
        for rid in poly:
            if len(cycs[rid]) == 6:
                ring6_to_cages.setdefault(rid, []).append(ci)

    ms_edges = []
    rings6 = []
    for rid, cids in ring6_to_cages.items():
        if len(cids) == 2:
            ms_edges.append((cids[0], cids[1]))
            rings6.append(cycs[rid])

    return {
        "H3": H3,
        "H3_inv": H3_inv,
        "X": X,
        "hb_edges": list(G.edges()),
        "rings6": rings6,
        "cage_centers": np.array(cage_centers, dtype=float),
        "cage_nfaces": np.array(cage_nfaces, dtype=int),
        "ms_edges": ms_edges,
    }


def draw_3d_skeleton(
    ax,
    data: dict,
    title: str,
    subtitle: str,
    clip_box: tuple[float, float, float],
    elev: float,
    azim: float,
    mode: str,
    shift_frac: tuple[float, float, float] = (0.0, 0.0, 0.0),
) -> None:
    H3 = data["H3"]
    H3_inv = data["H3_inv"]
    C = data["cage_centers"]
    nf = data["cage_nfaces"]
    ms_edges = data["ms_edges"]
    X = data["X"]
    hb_edges = data["hb_edges"]

    lx, ly, lz = clip_box
    pad = 0.6

    shift_vec = H3 @ np.array(shift_frac, dtype=float)

    def wrap_shift(pts: np.ndarray) -> np.ndarray:
        s = (pts + shift_vec) @ H3_inv.T
        s = s % 1.0
        return s @ H3.T

    C_s = wrap_shift(C)
    X_s = wrap_shift(X)

    def in_box(p: np.ndarray, margin: float = 0.3) -> bool:
        return (-margin <= p[0] <= lx + margin and -margin <= p[1] <= ly + margin and -margin <= p[2] <= lz + margin)

    # 1. Hydrogen-bond network in light blue-gray
    for u, v in hb_edges:
        dv = X_s[v] - X_s[u]
        ds = H3_inv @ dv
        ds -= np.round(ds)
        vec = H3 @ ds
        for ix in (-1, 0, 1, 2):
            for iy in (-1, 0, 1, 2):
                for iz in (-1, 0, 1, 2):
                    sh = H3 @ np.array([ix, iy, iz], dtype=float)
                    p1 = X_s[u] + sh
                    p2 = p1 + vec
                    if in_box(p1, 0.2) and in_box(p2, 0.2):
                        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                                color="#8da0b8", lw=0.80, alpha=0.46, zorder=1)

    # 2. Shaded 6-membered water rings
    ring6_polys = []
    for cyc in data["rings6"]:
        pts = np.zeros((6, 3), dtype=float)
        pts[0] = X_s[cyc[0]]
        for k in range(1, 6):
            dv = X_s[cyc[k]] - X_s[cyc[k - 1]]
            ds = H3_inv @ dv
            ds -= np.round(ds)
            pts[k] = pts[k - 1] + H3 @ ds
        for ix in (-1, 0, 1, 2):
            for iy in (-1, 0, 1, 2):
                for iz in (-1, 0, 1, 2):
                    sh = H3 @ np.array([ix, iy, iz], dtype=float)
                    poly_pts = pts + sh[None, :]
                    if in_box(poly_pts.mean(axis=0), 0.25):
                        ring6_polys.append(poly_pts)

    if ring6_polys:
        face_col = {"CS2": "#9ecae1", "CS1": "#a1d99b", "HS1": "#fcbba1"}[mode]
        edge_col = {"CS2": "#3182bd", "CS1": "#31a354", "HS1": "#de2d26"}[mode]
        pc = Poly3DCollection(
            ring6_polys,
            facecolors=face_col,
            edgecolors=edge_col,
            linewidths=0.82,
            alpha=0.33,
            zorder=3,
        )
        ax.add_collection3d(pc)

    # 3. Major-skeleton disclination lines and connected nodes
    vis_edges = []
    used_nodes: dict[int, list[np.ndarray]] = {14: [], 15: [], 16: []}
    used_keys = set()

    for c1, c2 in ms_edges:
        dv = C_s[c2] - C_s[c1]
        ds = H3_inv @ dv
        ds -= np.round(ds)
        vec = H3 @ ds
        n1, n2 = int(nf[c1]), int(nf[c2])
        if mode == "CS2":
            col, lw = "#08519c", 3.1
        elif mode == "CS1":
            ax_dir = int(np.argmax(np.abs(vec)))
            col = ["#1b9e77", "#2171b5", "#756bb1"][ax_dir]
            lw = 3.1
        else:
            if n1 == 15 and n2 == 15:
                col, lw = "#cb181d", 3.3
            elif abs(vec[2]) > max(abs(vec[0]), abs(vec[1])):
                col, lw = "#fd8d3c", 2.5
            else:
                col, lw = "#e6550d", 2.7

        for ix in (-1, 0, 1, 2):
            for iy in (-1, 0, 1, 2):
                for iz in (-1, 0, 1, 2):
                    p1 = C_s[c1] + H3 @ np.array([ix, iy, iz], dtype=float)
                    p2 = p1 + vec
                    if in_box(p1, pad) and in_box(p2, pad):
                        vis_edges.append((p1, p2, col, lw))
                        for p, nk in ((p1, n1), (p2, n2)):
                            k_pt = (nk, round(p[0], 2), round(p[1], 2), round(p[2], 2))
                            if k_pt not in used_keys:
                                used_keys.add(k_pt)
                                used_nodes[nk].append(p)

    for p1, p2, col, lw in vis_edges:
        ax.plot([p1[0], p2[0]], [p1[1], p2[1]], [p1[2], p2[2]],
                color=col, lw=lw, solid_capstyle="round", alpha=0.96, zorder=5)

    node_style = {
        16: ("#2171b5", 66, r"$5^{12}6^4$ (4-coord)"),
        14: ("#2ca25f" if mode == "CS1" else "#fd8d3c", 52, r"$5^{12}6^2$ (2-coord)"),
        15: ("#cb181d", 66, r"$5^{12}6^3$ (3-coord)"),
    }
    for k in (14, 15, 16):
        pts = used_nodes[k]
        if not pts:
            continue
        arr = np.array(pts)
        col, sz, lbl = node_style[k]
        ax.scatter(arr[:, 0], arr[:, 1], arr[:, 2], c=col, s=sz, edgecolors="k", lw=0.65,
                   depthshade=False, zorder=8, label=lbl)

    corners = np.array([[x, y, z] for x in (0, lx) for y in (0, ly) for z in (0, lz)])
    box_edges = [
        (0, 1), (0, 2), (0, 4), (7, 6), (7, 5), (7, 3),
        (1, 3), (1, 5), (2, 3), (2, 6), (4, 5), (4, 6),
    ]
    for i, j in box_edges:
        ax.plot([corners[i, 0], corners[j, 0]], [corners[i, 1], corners[j, 1]], [corners[i, 2], corners[j, 2]],
                color="#969696", lw=0.70, ls="--", alpha=0.6)

    ax.set_xlim(-0.5, lx + 0.5)
    ax.set_ylim(-0.5, ly + 0.5)
    ax.set_zlim(-0.5, lz + 0.5)
    ax.set_box_aspect((lx, ly, lz))
    ax.view_init(elev=elev, azim=azim)
    ax.set_axis_off()
    ax.set_title(title, fontsize=11.2, fontweight="bold", pad=4)
    ax.text2D(0.5, 0.01, subtitle, transform=ax.transAxes, ha="center", va="bottom",
              fontsize=9.2, bbox=dict(boxstyle="round,pad=0.30", fc="#f8f9fa", ec="#cccccc", alpha=0.94))
    ax.legend(loc="upper right", fontsize=8.4, framealpha=0.90, markerscale=0.9)


def main() -> None:
    cs2 = extract_major_skeleton(*read_lmp_data(WORK / "genice3_CS2" / "mw_tri.data"))
    cs1 = extract_major_skeleton(*read_lmp_data(WORK / "genice3_CS1" / "mw_tri.data"))
    hs1 = extract_major_skeleton(*read_lmp_data(WORK / "genice3_HS1" / "mw_tri.data"))

    fig = plt.figure(figsize=(15.0, 5.4), dpi=220)
    gs = fig.add_gridspec(1, 3, wspace=0.02)

    ax1 = fig.add_subplot(gs[0, 0], projection="3d")
    draw_3d_skeleton(
        ax1, cs2,
        title="(a) CS-II: 3D diamond network",
        subtitle="Uniform 3D dispersion\n$10^3 S_{\\mathrm{bih}}(\\infty) = 1.01$  ($E^0 = -51.31$ kJ/mol)",
        clip_box=(20.5, 20.5, 20.5), elev=18, azim=30, mode="CS2", shift_frac=(0.12, 0.12, 0.12),
    )

    ax2 = fig.add_subplot(gs[0, 1], projection="3d")
    draw_3d_skeleton(
        ax2, cs1,
        title="(b) CS-I: Orthogonal 1D chains",
        subtitle="Non-intersecting linear rods\n$10^3 S_{\\mathrm{bih}}(\\infty) = 1.40$  ($E^0 = -51.14$ kJ/mol)",
        clip_box=(20.5, 20.5, 20.5), elev=18, azim=30, mode="CS1", shift_frac=(0.12, 0.12, 0.12),
    )

    ax3 = fig.add_subplot(gs[0, 2], projection="3d")
    draw_3d_skeleton(
        ax3, hs1,
        title="(c) HS-I: Dense 2D planar sheets",
        subtitle="Localized planar crowding\n$10^3 S_{\\mathrm{bih}}(\\infty) = 6.50$  ($E^0 = -50.97$ kJ/mol)",
        clip_box=(20.5, 20.5, 20.5), elev=14, azim=26, mode="HS1", shift_frac=(0.0, 0.0, 0.18),
    )

    fig.subplots_adjust(left=0.01, right=0.99, top=0.92, bottom=0.03)
    out_png = FIGS / "major_skeleton_disclinations.png"
    fig.savefig(out_png, dpi=220)
    print(f"Saved 3-panel Figure 1 to {out_png}")


if __name__ == "__main__":
    main()
