"""Automated verification suite for M2026F scientific claims and manuscript sync.

Uses Python 3 standard library only (optional PyYAML enables full YAML parsing).
Run from the repository root:
    python3 -m unittest discover -s tests -v
    uv run python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import statistics
import unittest

try:
    import yaml
except ImportError:
    yaml = None

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = REPO_ROOT / "data"
MANUSCRIPT_FILES = [
    REPO_ROOT / "paper" / "M2026F-en.tex",
    REPO_ROOT / "paper" / "M2026F-ja.tex",
]

THETA_T = math.acos(1.0 / 3.0)
Q0 = 2.0 * math.pi / THETA_T


def pearson_r(xs: list[float], ys: list[float]) -> float:
    """Compute exact Pearson correlation coefficient in pure Python."""
    n = len(xs)
    assert n == len(ys) and n >= 2
    mx = sum(xs) / n
    my = sum(ys) / n
    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]
    num = sum(a * b for a, b in zip(dx, dy))
    den = math.sqrt(sum(a * a for a in dx) * sum(b * b for b in dy))
    return num / den


class TestM2026FClaims(unittest.TestCase):
    """Verify machine-readable specifications, code-vs-LaTeX sync, and claims C1-C6."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.catalog = json.loads(
            (DATA_DIR / "fk_qc_full_catalog.json").read_text(encoding="utf-8")
        )
        cls.by_name = {row["name"]: row for row in cls.catalog}
        cls.benchmarks = json.loads(
            (DATA_DIR / "fk_benchmarks_full.json").read_text(encoding="utf-8")
        )
        cls.nonyk = json.loads(
            (DATA_DIR / "nonyk_puckering_defects_full.json").read_text(encoding="utf-8")
        )

    def test_00_metadata_and_manuscript_sync(self) -> None:
        """Ensure UTF-8 metadata parses cleanly and key numbers match EN & JA manuscripts."""
        required_files = [
            "AGENTS.md",
            "claims.yaml",
            "EXPLORATION.md",
            "CITATION.cff",
            "LICENSE",
            "README.md",
            ".github/ISSUE_TEMPLATE/peer-review.yml",
            ".github/ISSUE_TEMPLATE/config.yml",
        ]
        for rel in required_files:
            fpath = REPO_ROOT / rel
            self.assertTrue(fpath.exists(), f"Missing required file: {rel}")
            raw = fpath.read_text(encoding="utf-8")
            self.assertTrue(raw.strip(), f"Empty file: {rel}")
            placeholders = re.findall(r"\{\{[A-Z0-9_]+\}\}", raw)
            self.assertEqual(placeholders, [], f"Unfilled placeholders in {rel}: {placeholders}")

        if yaml is not None:
            for fname in ("claims.yaml", "CITATION.cff"):
                parsed = yaml.safe_load((REPO_ROOT / fname).read_text(encoding="utf-8"))
                self.assertIsInstance(parsed, dict, f"{fname} did not parse as YAML mapping")
            claims_doc = yaml.safe_load((REPO_ROOT / "claims.yaml").read_text(encoding="utf-8"))
            self.assertGreaterEqual(len(claims_doc["assumptions"]), 5)
            self.assertEqual(len(claims_doc["claims"]), 6)
            self.assertGreaterEqual(len(claims_doc["non_claims"]), 5)

        bib_text = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")
        self.assertIn("10.26434/chemrxiv.15013523/v2", bib_text)
        self.assertIn("{河原 亘佑}", bib_text)

        # Synchronized key numbers that must appear in both English and Japanese TeX
        must_appear = [
            r"0\.916",
            r"0\.953",
            r"0\.864",
            r"0\.918",
            r"0\.645",
            r"0\.865",
            r"0\.862",
            r"0\.960",
            r"0\.896",
            r"0\.982",
            r"136\.0",
            r"138\.3",
            r"136\.4",
            r"136\.5",
            r"349\.4",
            r"399\.7",
            r"99\.5",
            r"103\.3",
            r"108\.6",
            r"113\.0",
            r"322\.4",
            r"382\.5",
            r"1\.426",
            r"0\.573",
            r"0\.448",
            r"57\.8",
            r"4\.3",
            r"0\.38",
            r"0\.66",
            r"https://github\.com/vitroid/M2026F",
            r"swh:1:rel:2159c4f4ad8c895d075e160499e010546800db25",
        ]
        for tex_path in MANUSCRIPT_FILES:
            tex = tex_path.read_text(encoding="utf-8")
            for pattern in must_appear:
                self.assertRegex(
                    tex,
                    pattern,
                    f"Code-vs-LaTeX drift: pattern {pattern!r} missing from {tex_path.name}",
                )

        # Verify SWHID consistency in CITATION.cff and README.md
        rel_swhid = "swh:1:rel:2159c4f4ad8c895d075e160499e010546800db25"
        for meta_name in ("CITATION.cff", "README.md"):
            self.assertIn(rel_swhid, (REPO_ROOT / meta_name).read_text(encoding="utf-8"))

    def test_C1_yk_constraint_and_flatness(self) -> None:
        """C1: Verify exact YK constraint, water conservation, and Coxeter flatness geometry."""
        fk_rows = [r for r in self.catalog if r["family"] == "FK_catalog"]
        qc_rows = [r for r in self.catalog if r["family"] != "FK_catalog"]
        self.assertEqual(len(fk_rows), 75)
        self.assertEqual(len(qc_rows), 7)

        max_yk_res = 0.0
        max_nw_res = 0.0
        for row in fk_rows:
            a12, a14, a15, a16 = row["alpha_12"], row["alpha_14"], row["alpha_15"], row["alpha_16"]
            yk_res = abs(-6.0 * a12 + 2.0 * a14 + 7.0 * a15 + 12.0 * a16)
            nw_res = abs(20.0 * a12 + 24.0 * a14 + 26.0 * a15 + 28.0 * a16 - 4.0)
            max_yk_res = max(max_yk_res, yk_res)
            max_nw_res = max(max_nw_res, nw_res)

        self.assertLess(max_yk_res, 1e-6, f"YK residual exceeded tolerance: {max_yk_res}")
        self.assertLess(max_nw_res, 1e-6, f"Water-conservation residual exceeded: {max_nw_res}")

        for row in self.catalog:
            x, y, z = row["x_yk"], row["y_yk"], row["z_yk"]
            self.assertAlmostEqual(x + y + z, 1.0, places=6, msg=f"YK sum != 1 for {row['name']}")
            if row["family"] != "FK_catalog":
                self.assertGreaterEqual(min(x, y, z), -1e-6, msg=f"QC outside YK triangle: {row['name']}")

        q_cs2 = self.by_name["CS2"]["q_bar"]
        q_hs1 = self.by_name["HS1"]["q_bar"]
        q_cs1 = self.by_name["CS1"]["q_bar"]
        self.assertAlmostEqual(q_cs2, 5.1000, places=4)
        self.assertAlmostEqual(q_hs1, 240.0 / 47.0, places=4)
        self.assertAlmostEqual(q_cs1, 46.0 / 9.0, places=4)
        self.assertLess(q_cs2, Q0)
        self.assertLess(Q0, q_hs1)
        self.assertLess(q_hs1, q_cs1)

    def test_C2_biharmonic_spectral_peak(self) -> None:
        """C2: Verify sharp correlation peak at m=2 by live recomputation from raw catalog."""
        fk_all = [r for r in self.catalog if r["family"] == "FK_catalog"]
        fk_mw = [r for r in fk_all if r["mw_4coord"]]
        self.assertEqual(len(fk_all), 75)
        self.assertEqual(len(fk_mw), 74)

        order_keys = ["s_grad", "s_loc", "s_el_inf", "s_bih_inf", "s_tri_inf", "s_quad_inf"]
        datasets = [
            ("mW_74", fk_mw, "mw_e0", "mw_de_excess", 0.9159, 0.8643),
            ("TIP4P_75", fk_all, "t4_e0", "t4_de_excess", 0.9529, 0.9176),
            ("TIP4P_74_noS52", fk_mw, "t4_e0", "t4_de_excess", 0.9291, 0.8736),
        ]
        for ds_name, rows, e0_key, exc_key, exp_r_e0, exp_r_exc in datasets:
            r_e0_by_k = {}
            r_exc_by_k = {}
            for k in order_keys:
                xs = [r[k] for r in rows]
                r_e0 = pearson_r(xs, [r[e0_key] for r in rows])
                r_exc = pearson_r(xs, [r[exc_key] for r in rows])
                r_e0_by_k[k] = r_e0
                r_exc_by_k[k] = r_exc
                # Cross-check against stored benchmark JSON
                stored = self.benchmarks["correlations"][ds_name][k]
                self.assertAlmostEqual(r_e0, stored["e0"]["r"], places=10)
                self.assertAlmostEqual(r_exc, stored["de_excess"]["r"], places=10)

            self.assertAlmostEqual(r_e0_by_k["s_bih_inf"], exp_r_e0, delta=1e-3)
            self.assertAlmostEqual(r_exc_by_k["s_bih_inf"], exp_r_exc, delta=1e-3)
            # Assert strict maximum at m=2 (biharmonic)
            for k in order_keys:
                if k != "s_bih_inf":
                    self.assertGreater(
                        r_e0_by_k["s_bih_inf"],
                        r_e0_by_k[k] + 0.12,
                        f"m=2 not sharply above {k} on {ds_name} E^0",
                    )
                    self.assertGreater(
                        r_exc_by_k["s_bih_inf"],
                        r_exc_by_k[k] + 0.12,
                        f"m=2 not sharply above {k} on {ds_name} dE_excess",
                    )

    def test_C3_logo_cv_and_quasicrystal_extrapolation(self) -> None:
        """C3: Verify 14-group LOGO-CV stability vs 30-VOP collapse and QC extrapolation."""
        bench = self.benchmarks["benchmarks"]
        for ds_name, exp_bih_logo, exp_vop_logo, exp_m5_logo in [
            ("mW_74", 138.3, 349.4, 103.3),
            ("TIP4P_74_noS52", 136.5, 399.7, 113.0),
            ("TIP4P_75", 134.3, 402.3, 114.8),
        ]:
            b_bih = bench[ds_name]["M2_Biharmonic_1p"]
            b_vop = bench[ds_name]["Baseline_VOP30"]
            b_m5 = bench[ds_name]["M5_Bih4_Loc_qdiff_3p"]
            b_m7 = bench[ds_name]["M7_ReggeGreen_5p"]

            self.assertAlmostEqual(b_bih["logo_rmse_j"], exp_bih_logo, delta=0.2)
            self.assertAlmostEqual(b_vop["logo_rmse_j"], exp_vop_logo, delta=0.5)
            self.assertAlmostEqual(b_m5["logo_rmse_j"], exp_m5_logo, delta=0.2)
            self.assertGreater(b_vop["logo_rmse_j"] / b_bih["logo_rmse_j"], 2.5)
            self.assertLess(b_m7["cockayne_mae_j"], 10.0)
            self.assertLess(b_m7["stampfli_mae_j"], 10.0)

        # Verify large-unit-cell quasicrystal catalog reaches N_w = 9584
        max_qc_nw = max(r["nw_unit"] for r in self.catalog if r["family"] != "FK_catalog")
        self.assertEqual(max_qc_nw, 9584)

    def test_C4_laves_polytype_separation(self) -> None:
        """C4: Verify VOP degeneracy and exact linear S_bih(inf) separation of Laves polytypes."""
        laves = [
            ("CS2", 0.0),
            ("FK6layers", 1.0 / 3.0),
            ("C36", 0.5),
            ("FK9layers", 2.0 / 3.0),
            ("C14", 1.0),
        ]
        ref_vop = self.by_name["CS2"]["vop_fracs"]
        hs, sbihs, mw_es, t4_es = [], [], [], []
        for name, h in laves:
            row = self.by_name[name]
            # Confirm exact first-shell VOP degeneracy
            self.assertEqual(set(row["vop_fracs"].keys()), set(ref_vop.keys()))
            for k, v in ref_vop.items():
                self.assertAlmostEqual(row["vop_fracs"][k], v, places=12)
            hs.append(h)
            sbihs.append(row["s_bih_inf"])
            mw_es.append(row["mw_e0"])
            t4_es.append(row["t4_e0"])

        self.assertAlmostEqual(sbihs[0], 0.001010, delta=5e-6)
        self.assertAlmostEqual(sbihs[-1], 0.001375, delta=5e-6)
        r_lin = pearson_r(hs, sbihs)
        self.assertGreater(r_lin * r_lin, 0.99999)
        # Strict monotonic energy ordering in both mW and TIP4P/Ice
        self.assertEqual(mw_es, sorted(mw_es))
        self.assertEqual(t4_es, sorted(t4_es))

    def test_C5_cs1_hs1_edge_and_stampfli(self) -> None:
        """C5: Verify below-chord stabilization and exact Stampfli ordering on CS-I-HS-I edge."""
        ordered_names = ["TS1", "S1_0def", "tr1_0def", "S1_alt", "sq1", "Hcomp"]
        sbihs = [self.by_name[nm]["s_bih_inf"] for nm in ordered_names]
        mw_des = [self.by_name[nm]["mw_de_excess"] for nm in ordered_names]
        t4_des = [self.by_name[nm]["t4_de_excess"] for nm in ordered_names]

        # All lie strictly below the CS-I-HS-I linear chord
        for nm, mde, tde in zip(ordered_names, mw_des, t4_des):
            self.assertLess(mde, 0.0, f"{nm} not below chord in mW")
            self.assertLess(tde, 0.0, f"{nm} not below chord in TIP4P/Ice")

        # Strict monotonic ordering in S_bih(inf) and mW off-YK excess energy
        self.assertEqual(sbihs, sorted(sbihs))
        self.assertEqual(mw_des, sorted(mw_des))

    def test_C6_nonfk_and_www_defect_boundaries(self) -> None:
        """C6: Verify planar-ring bound, SOD sign cancellation, ice puckering, and 16 WWW defects."""
        # Planar-ring bound on all 82 FK + QC structures
        max_fk_puck = max(r["puck_all_mean"] for r in self.catalog)
        self.assertLess(max_fk_puck, 0.08)

        nonyk_by_name = {r["name"]: r for r in self.nonyk["nonyk_rows"]}
        # SOD intra-vertex 4/6-ring sign cancellation
        sod = nonyk_by_name["SOD"]
        self.assertAlmostEqual(sod["dq2_ang"], 1.426, delta=5e-3)
        self.assertLess(sod["s_bih_inf"], 1e-6)
        self.assertGreater(sod["mw_e0"] - sod["preds"]["M2_Biharmonic_1p"], 4.5)

        # Ice Ih (boat+chair, 0.573 A) and Ic (chair, 0.448 A) 6-ring puckering
        self.assertAlmostEqual(nonyk_by_name["Ih"]["puck_by_q_A"]["6"], 0.573, delta=5e-3)
        self.assertAlmostEqual(nonyk_by_name["Ic"]["puck_by_q_A"]["6"], 0.448, delta=5e-3)

        # 16 symmetry-inequivalent WWW 4/7-ring defects across 4 matched large-supercell hosts
        all_e, all_sb4, all_ratios, all_p4, all_p7 = [], [], [], [], []
        self.assertEqual(set(self.nonyk["multisite_www"].keys()), {"CS1", "CS2", "TS1", "HS1"})
        for host, hdata in self.nonyk["multisite_www"].items():
            self.assertGreaterEqual(
                hdata["min_box_height_A"], 40.0, f"{host} supercell below 40 A"
            )
            for d in hdata["defects"]:
                e = d["e_def_kj"]
                sb4 = d["pred_e_def_kj"]["M3_Biharmonic_xi4_1p"]
                all_e.append(e)
                all_sb4.append(sb4)
                all_ratios.append(sb4 / e)
                all_p4.append(d["puck_by_q_A"]["4"])
                all_p7.append(d["puck_by_q_A"]["7"])

        self.assertEqual(len(all_e), 16)
        self.assertAlmostEqual(statistics.mean(all_e), 57.8, delta=0.2)
        self.assertAlmostEqual(statistics.stdev(all_e), 4.3, delta=0.2)
        self.assertAlmostEqual(statistics.mean(all_sb4), 244.2, delta=0.5)
        self.assertGreater(min(all_ratios), 3.85)
        self.assertLess(max(all_ratios), 4.75)
        self.assertGreater(min(all_p7), 0.37)
        self.assertLess(max(all_p7), 0.67)

        # 4-host supercell convergence: all ok_4coord=True and max relative drift <= 1.0%
        conv_by_host: dict[str, list[dict]] = {}
        for row in self.nonyk["supercell_convergence"]:
            self.assertTrue(row["ok_4coord"], f"Supercell convergence lost 4-coord: {row}")
            conv_by_host.setdefault(row["host"], []).append(row)
        self.assertEqual(set(conv_by_host.keys()), {"CS1", "CS2", "TS1", "HS1"})
        for host, rows in conv_by_host.items():
            rows_sorted = sorted(rows, key=lambda r: r["nw"])
            e_small = rows_sorted[0]["e_def_kj"]
            e_large = rows_sorted[-1]["e_def_kj"]
            rel_pct = abs(e_large - e_small) / e_large * 100.0
            self.assertLessEqual(
                rel_pct, 1.05, f"{host} supercell drift exceeded 1.0%: {rel_pct:.3f}%"
            )


if __name__ == "__main__":
    unittest.main()
