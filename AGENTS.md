# AGENTS.md — AI-Agent Entry Point for M2026F

This repository is structured as an **Agent-Native Research Artifact** for:

> **Masakazu Matsumoto**, *Topological Origin of Framework Strain in Empty Clathrate Hydrates: Biharmonic Graph Elasticity of Six-Ring Disclinations* (2026).  
> Repository: https://github.com/vitroid/M2026F

## 1. Source-of-Truth Hierarchy

Treat files in the following authority order when inspecting, auditing, or extending this work:

1. **Executable logic, self-contained data & automated assertions**:
   - `scripts/01_run_fk_benchmarks.py` (reads `data/fk_qc_full_catalog.json` → `data/fk_benchmarks_full.json`)
   - `scripts/02_puckering_and_defects.py` (mW non-FK puckering + matched-supercell 16-site WWW defect relaxations → `data/nonyk_puckering_defects_full.json`)
   - `scripts/03_plot_major_skeleton.py`, `scripts/plot_regge_benchmark.py`, `scripts/02_plot_nonyk_kinks.py`
   - `tests/test_claims.py`
   - Pinned/referenced structure-generation dependencies: `GenIce2` (Matsumoto et al., 2018), `GenIce3` v3.0a3 (`DOI: 10.26434/chemrxiv.15013523/v2`), `LAMMPS` (29 Aug 2024), `GROMACS`.
   - *(Note: `scripts/benchmark_regge_strain.py`, `scripts/01_test_nonyk_and_kinks.py`, `data/regge_strain_benchmark.json`, and `data/nonyk_kink_results.json` are retained as historical pre-revision prototypes from initial commit `c1acbda`; the primary paper pipeline uses `00_extract_fk_spectral_catalog.py`, `01_run_fk_benchmarks.py`, `02_puckering_and_defects.py`, and the three plotting scripts above.)*
2. **Machine-readable scientific specification**: `claims.yaml` (assumptions `A1`–`A5`, model provenance, quantitative claims `C1`–`C6`, explicit `non_claims` `NC1`–`NC5`).
3. **Exploration & review record**: `EXPLORATION.md` (dead ends, numerical pitfalls, parameter-space thresholds, adversarial peer-review audit log).
4. **Human-readable manuscript renderings**: `paper/M2026F-en.tex` (English) and `paper/M2026F-ja.tex` (Japanese), synchronized with `paper/references.bib`.

If any discrepancy is detected between a manuscript and the code/`claims.yaml`, **treat it as a bug** and open a `peer-review` Issue or PR.

## 2. Environment & Verification Commands

- **Zero-dependency claim & manuscript-sync verification**: Python 3.10+ standard library (`unittest`). Optional `PyYAML` and `numpy` enable extra live YAML parsing and raw-catalog recomputation checks when installed.
- **Full benchmark & figure reproduction**: Python 3.11+ with `numpy`, `scipy`, `matplotlib`, `networkx`, `pairlist`, `cycless`.
- **Full mW defect relaxation (`02_puckering_and_defects.py`)**: requires `lmp_serial` (LAMMPS 29 Aug 2024) and `ff/mW.sw`.
- **PDF compilation**: TeX Live with `latexmk`, `lualatex` (Japanese), `pdflatex` (English), and `bibtex`.

```bash
# 1. Verify all scientific claims (C1-C6), metadata, and bilingual LaTeX sync (< 5 s)
python3 -m unittest discover -s tests -v
# Or with uv / Python 3.11 (with PyYAML + numpy live recomputation checks):
uv run python -m unittest discover -s tests -v

# 2. Reproduce FK spectral sweep, CV benchmarks, and figures from self-contained data/
make benchmarks
make figs

# 3. Reproduce full non-FK puckering + 16-site matched-supercell WWW defects (requires LAMMPS)
make defects

# 4. Rebuild both Japanese and English manuscripts
make paper-ja paper-en
```

## 3. Core Assumptions & Explicit Non-Claims

Read `claims.yaml` (`assumptions` and `non_claims`) before extrapolating or citing:

- **Core assumptions**: 0 K static potential energies $E^0$ (`A1`); planar-ring discrete Regge deficit $\delta_q = (q_0 - q)\theta_T$ valid for $z_{\mathrm{rms}} < 0.08\,\text{\AA}$ (`A2`); 6-angle King shortest-ring vertex curvature with $q_0$-invariant centering (`A3`); scalar graph-Laplacian spectral family $S^{(m)}$ (`A4`); cross-model validation in mW and TIP4P/Ice (`A5`).
- **Parameter / data provenance**: `data/fk_qc_full_catalog.json` stores all 75 FK structures and 7 held-out quasicrystal approximants with exact spectral moments, ring puckering, VOP fractions, and multi-seed TIP4P/Ice standard errors; all 10 exploratory models (`A1`–`A4`, `B1`–`B4`, `C1`–`C2`) are fully disclosed in `data/fk_benchmarks_full.json` and Appendix Table A1 to eliminate model-selection bias.
- **Explicit non-claims (do NOT over-extrapolate)**: Do NOT apply FK-fitted $S_{\mathrm{bih}}(\infty)$ quantitatively to 4-ring non-FK frameworks (intra-vertex sign cancellation), puckered ice polymorphs/CRNs/WWW defects ($z_{\mathrm{rms}} \gg 0.08\,\text{\AA}$), or finite-temperature phase equilibria without vibrational free energies (`NC1`–`NC5`).

## 4. Open Extension Hooks (For Forking Agents & Researchers)

1. **Non-YK space-fullerene counterexamples**: Evaluate $S_{\mathrm{bih}}(\infty)$ on topological non-YK FK structures (e.g., Dutour Sikirić et al., 2010) to test whether biharmonic disclination elasticity generalizes off the YK plane to $N_{12}$–$N_{16}$ compositions violating $-6N_{12}+2N_{14}+7N_{15}+12N_{16}=0$.
2. **Puckering-aware universal 4-coordinated descriptor**: Combine $S_{\mathrm{bih}}$ with angle-averaged $\langle \delta_q^2 \rangle_{\mathrm{ang}}$ and an explicit continuous out-of-plane ring-puckering coordinate ($z_{\mathrm{rms}}$ or dihedral torsion energy) to bridge the planar-ring FK regime and the puckered-ring ice/CRN/defect regime.
3. **Tensorial disclination elasticity & finite-$T$ phonons**: Replace the scalar graph Laplacian with a vector/tensor elastic operator capturing major-skeleton line orientation, and correlate $S_{\mathrm{bih}}(\infty)$ against harmonic/anharmonic vibrational free energies.
4. **Open peer review**: Submit structured verification reports, counterexamples, or critiques using `.github/ISSUE_TEMPLATE/peer-review.yml`.
