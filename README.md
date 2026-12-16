# M2026F — Topological Origin of Framework Strain in Empty Clathrate Hydrates

[![SWH](https://archive.softwareheritage.org/badge/swh:1:rel:2159c4f4ad8c895d075e160499e010546800db25/)](https://archive.softwareheritage.org/swh:1:rel:2159c4f4ad8c895d075e160499e010546800db25;origin=https://github.com/vitroid/M2026F;visit=swh:1:snp:a5acbd1b897d2781a8debe350e5cd4cabca8e50c)

**Masakazu Matsumoto** (Research Institute for Interdisciplinary Science, Okayama University)

> **Title (EN):** *Topological Origin of Framework Strain in Empty Clathrate Hydrates: Biharmonic Graph Elasticity of Six-Ring Disclinations*  
> **Title (JA):** 包接水和物空骨格における歪みエネルギーのトポロジカルな起源：6 員環転傾線の双調和グラフ弾性

This repository is packaged as an **Agent-Native Research Artifact**: executable analysis code, self-contained datasets, machine-readable scientific claims (`claims.yaml`), automated verification tests (`tests/test_claims.py`), and an exploration/peer-review audit log (`EXPLORATION.md`) serve as the primary source of truth, synchronized with the English and Japanese LaTeX manuscripts.

## Key Findings

- **Sharp biharmonic peak ($m=2$)**: Across 75 Frank–Kasper (FK) clathrate topologies (mW and TIP4P/Ice), sweeping the graph-Laplacian spectral order $S^{(m)} = \frac{1}{N_w}\boldsymbol{\kappa}_c^\top(L^+)^m\boldsymbol{\kappa}_c$ peaks sharply at the biharmonic order $m=2$ ($r = 0.916\text{–}0.953$; off-YK excess $r = 0.864\text{–}0.918$), matching the $\nabla^{-4}$ kernel of continuum disclination elasticity.
- **Out-of-family generalization vs 30-VOP collapse**: Under 14-group Leave-One-Group-Out (LOGO) cross-validation, the zero-hyperparameter single-variable $S_{\mathrm{bih}}(\infty)$ model maintains $136.5\text{–}138.3\,\mathrm{J\,mol^{-1}}$ RMSE whereas the 30-variable local VOP model collapses to $349.4\text{–}399.7\,\mathrm{J\,mol^{-1}}$ ($402.3$ on TIP4P 75), and compact 3p–5p multi-scale models extrapolate accurately to 7 held-out large-unit-cell quasicrystal approximants (up to $N_w = 9584$).
- **Parameter-free polymorph ordering**: $S_{\mathrm{bih}}(\infty)$ separates the locally degenerate Laves polytypes (`CS-II`, `FK6layers`, `C36`, `FK9layers`, `C14`) strictly linearly in hexagonality $h$, and reproduces below-chord stabilization along the `CS-I`–`HS-I` edge including the exact monotonic ordering of all four Stampfli 12-fold approximants.
- **Physical limits**: Diagnostics on 12 non-FK structures (`GenIce3`) and 16 symmetry-inequivalent WWW 4/7-ring defects across four FK hosts on matched large supercells ($\min H \ge 40.1\,\text{\AA}$) show that planar-ring biharmonic elasticity ($z_{\mathrm{rms}} < 0.08\,\text{\AA}$) is bounded by intra-vertex 4/6-ring sign cancellation (`SOD`, underestimation) and 3D ring puckering of 6/7-rings (`Ih`/`Ic`, `CRN1`/`CRN2`, WWW defects, overestimation).

## Repository Map

| Path | Role |
| :--- | :--- |
| [`AGENTS.md`](AGENTS.md) | AI-agent entry point, Source-of-Truth Hierarchy, extension hooks |
| [`claims.yaml`](claims.yaml) | Machine-readable assumptions (`A1`–`A5`), models, claims (`C1`–`C6`), and `non_claims` (`NC1`–`NC5`) |
| [`EXPLORATION.md`](EXPLORATION.md) | Dead ends, numerical pitfalls, parameter thresholds, and peer-review audit log |
| [`tests/test_claims.py`](tests/test_claims.py) | Fast automated verification of `claims.yaml`, numerical invariants, and bilingual TeX sync |
| [`CITATION.cff`](CITATION.cff) | CFF 1.2.0 citation metadata |
| [`LICENSE`](LICENSE) | Dual license: **MIT** (code/data/tests/metadata) + **CC-BY-4.0** (manuscripts/figures/prose) |
| `.github/ISSUE_TEMPLATE/peer-review.yml` | Structured open peer-review Issue template for humans and AI agents |
| `data/fk_qc_full_catalog.json` | Self-contained 75 FK + 7 quasicrystal approximant catalog (mW & TIP4P/Ice) |
| `data/fk_benchmarks_full.json` | Spectral sweep, bootstrap CIs, LOO/nested-LOO/LOGO-CV, and all 10 exploratory models |
| `data/nonyk_puckering_defects_full.json` | 12 non-FK frameworks + 16 matched-supercell WWW defects + 4-host convergence |
| `scripts/01_run_fk_benchmarks.py` | Reproduces `data/fk_benchmarks_full.json` directly from `data/fk_qc_full_catalog.json` |
| `scripts/02_puckering_and_defects.py` | Reproduces `data/nonyk_puckering_defects_full.json` (requires LAMMPS + `ff/mW.sw`) |
| `scripts/03_plot_major_skeleton.py`, `scripts/plot_regge_benchmark.py`, `scripts/02_plot_nonyk_kinks.py` | Reproduces Figs. 1–3 in `figures/` |
| `paper/M2026F-en.tex`, `paper/M2026F-ja.tex`, `paper/references.bib` | Synchronized English and Japanese manuscripts |

## Quick Verification & Reproduction

```bash
# 1. Verify all scientific claims and code-vs-LaTeX sync (stdlib only, < 5 s)
python3 -m unittest discover -s tests -v

# 2. Recompute all FK benchmarks and regenerate all figures
make benchmarks figs

# 3. Compile both manuscripts (requires TeX Live: lualatex, pdflatex, bibtex)
make paper-ja paper-en
```

## Permanent Archive (Software Heritage)

Release **`v1.0`** of this Agent-Native Research Artifact is permanently archived on [Software Heritage](https://www.softwareheritage.org/) with verified ISO/IEC 18670 SWHIDs:

- **Release (`refs/tags/v1.0`)**: [`swh:1:rel:2159c4f4ad8c895d075e160499e010546800db25`](https://archive.softwareheritage.org/swh:1:rel:2159c4f4ad8c895d075e160499e010546800db25;origin=https://github.com/vitroid/M2026F;visit=swh:1:snp:a5acbd1b897d2781a8debe350e5cd4cabca8e50c)
- **Commit (`acb3290`)**: [`swh:1:rev:acb329091809906107463e5e525a2f5c4cd4b10b`](https://archive.softwareheritage.org/swh:1:rev:acb329091809906107463e5e525a2f5c4cd4b10b;origin=https://github.com/vitroid/M2026F;visit=swh:1:snp:a5acbd1b897d2781a8debe350e5cd4cabca8e50c)
- **Snapshot**: [`swh:1:snp:a5acbd1b897d2781a8debe350e5cd4cabca8e50c`](https://archive.softwareheritage.org/swh:1:snp:a5acbd1b897d2781a8debe350e5cd4cabca8e50c)

## Open Peer Review

Human researchers and AI agents are welcome to submit verification reports, counterexamples, or extension proposals using the [Open Peer Review issue template](.github/ISSUE_TEMPLATE/peer-review.yml). Please consult [`AGENTS.md`](AGENTS.md) and [`claims.yaml`](claims.yaml) first.

## License

- **Code, scripts, tests, data, and structured metadata**: [MIT License](LICENSE)
- **Manuscripts, figures, and prose documentation**: [CC BY 4.0](LICENSE)
