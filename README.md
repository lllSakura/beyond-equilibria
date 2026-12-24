# Beyond equilibria: synchrony gates for one-dimensional reductions of networked population maps

When can a single equation describe a network of interacting populations after the equilibrium loses stability? This study tests a spectral criterion for transverse stability in coupled Lotka–Volterra and Ricker maps. The simulations cover 59 networks and examine where synchrony breaks down, when quasi-extinction occurs, and which predictions for time averages and fluctuations survive beyond synchrony.

This distribution follows the revised manuscript. **Run the main workflow and the four additional analyses separately.** The package includes the network inputs and a fixed list of parameters for a targeted rerun. Simulations, summary tables and figures are generated locally. See [Reproducibility limits](#reproducibility-limits) before comparing individual rows with the paper.

## Files

```text
code/
  reproduce_results.py            Numerical workflow and result verification
  reproduce.py                    Task definitions imported by the workflow
  ibe_core.py, ibe_rev.py         Map dynamics, spectra and simulation routines
  nets.py, data/                  Network generators, inputs and source catalogue
  exp_*.py, run_rev_webs_all.py   Experiment drivers
  make_msf.py, msf_hist.py        Master stability functions (MSFs)
  make_numbers*.py                Aggregation and statistical analysis
  make_counterexamples.py         Small-network examples
  figs_rev.py, figstyle.py        Figure generation
  tests/                          Two regression scripts
revision/
  atlas_excluded.py               Marginal points and neutral tasks
  phase2_points.json              Fixed input coordinates for the second pass
  nonnormality.py                 Eigenbasis condition numbers
  webs_departure.py               Early departures from the two-guild state
  fss_analysis.py                 Finite-size fits and variation across realizations
requirements.txt
LICENSE
```

## Environment

The checks described below used 64-bit CPython 3.14.6 on Windows with the six packages pinned in [requirements.txt](requirements.txt). Numba used llvmlite 0.47.0. The original simulation record lists Python 3.11.16, NumPy 2.4.6, SciPy 1.17.1, Numba 0.67.0, NetworkX 3.6.1, pandas 2.3.3 and Matplotlib 3.11.1. That environment was not retested. Record your processor, BLAS/LAPACK implementation and software versions when comparing runs.

Work in a fresh copy. Run all commands from the directory containing this README. Create a virtual environment with `python -m venv .venv`, then activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

```sh
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python code/reproduce_results.py --help
```

Keep Python assertions enabled. Use one numerical thread per process. The following settings also give the additional analyses an explicit working directory. Use the block for your shell.

**PowerShell**

```powershell
$env:CS_WORKDIR = (Get-Location).Path
$env:MKL_CBWR = "COMPATIBLE"
$env:OMP_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:NUMBA_NUM_THREADS = "1"
```

**Bash**

```bash
export CS_WORKDIR="$PWD"
export MKL_CBWR=COMPATIBLE
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
```

The MKL setting matters on systems using Intel MKL. The main driver selects a noninteractive Matplotlib backend. The simulations run on the CPU and can take many hours. Some graph sizes require large dense matrices. Begin with one worker and increase the count only if memory permits.

## 1. Run the main experiments

Start with `code/results/` absent or completely empty. Even empty subdirectories created by importing a driver can prevent a fresh run. Preserve previous runs in separate working copies.

```sh
python code/reproduce_results.py full --workers 1
python code/reproduce_results.py verify
```

The driver runs the initial simulations, builds intermediate tables, launches the experiments that depend on those tables, aggregates the results, draws the figures and runs both regression scripts. Use `reproduce_results.py` throughout. The older `reproduce.py` also calls manuscript builders that are outside this distribution.

- **Numerical results** go to `code/results/`. Start with `numbers_rev.json` and the files in `tables_rev/`. The initial analyses also write `numbers.json` and `tables/`.
- **Figures** appear in `code/figs_rev/` as PDF and PNG files. Check the log for `FAILED` or tracebacks. Some aggregation functions catch exceptions and continue.
- **Verification** compares simulation directories with the `MANIFEST.sha256` created by that run. It excludes top-level files, table directories, figures and the additional analyses. A successful check establishes local file integrity only.

After a complete run, use `python code/reproduce_results.py figures` to redraw or `python code/reproduce_results.py quick` to verify, rerun aggregation, redraw and test. Both reuse existing outputs. The package contains no raw-results archive despite a legacy error message. For tests alone, use a separate copy and run `python code/tests/test_core.py` followed by `python code/tests/test_rev_core.py`.

## 2. Run the additional analyses

### 2.1. Prepare the working directories

Three scripts use `$CS_WORKDIR/.cache/ibe/` and `$CS_WORKDIR/.cache/rev3work/`. The following commands copy the required files into that layout. Run them once in a fresh working directory. They leave the original results in place.

```sh
python -c "from shutil import copytree, ignore_patterns; copytree('code', '.cache/ibe', ignore=ignore_patterns('results', 'figs_rev', '.matplotlib-cache', '__pycache__'))"
python -c "from pathlib import Path; from shutil import copyfile; p = Path('.cache/rev3work/atlas'); p.mkdir(parents=True); copyfile('revision/phase2_points.json', p / 'phase2_points.json')"
```

The atlas and nonnormality calculations can run independently of the main simulations. The other two analyses need `rev_webs/base/` and `rev_fss/` from step 1. To compute **only** these two inputs in a separate fresh copy, run `python code/exp_rev_webs.py 0 1 base` and `python code/exp_rev_fss.py 0 1`. Both are substantial simulations. Skip those two commands if step 1 is complete.

Copy the completed inputs before running sections 2.4 and 2.5.

```sh
python -c "from shutil import copytree; copytree('code/results/rev_webs/base', '.cache/ibe/results/rev_webs/base'); copytree('code/results/rev_fss', '.cache/ibe/results/rev_fss')"
```

### 2.2. Excluded atlas points · Table S2 and Section S3

```sh
python revision/atlas_excluded.py phase1 0 1
python revision/atlas_excluded.py phase2 0 1
```

The final two arguments are the zero-based worker index and total number of workers. For parallel execution, run each index once for each phase and wait for all workers in the first phase to finish before starting the second. Existing task files are skipped.

Phase 1 writes `p1__*.json` under `.cache/rev3work/atlas/`. The 918 tasks include 56 without grid rows. The 862 remaining tasks cover 328,422 parameter points. The total of 328,478 in Table S2 includes the 56 status records. Excluding 29,912 points leaves 298,510 for analysis.

Phase 2 reads `phase2_points.json` and writes `p2__*.json` containing the growth rate, extinction count and transverse dispersion. The original selector and task file were absent. The [fixed input](revision/phase2_points.json) regroups the `net`, `model`, `gamma`, `norm` and `alpha` fields in the revision's `atlas_excluded_outcomes.csv`. Its 353 task keys cover 17,275 neutral-task points and 1,210 non-neutral marginal points. It contains no measured outcomes. This replays the same coordinates even if a new phase 1 places different points near the threshold.

To compare the two passes, match each task key and growth rate. Each phase 1 row lists the growth rate, exclusion flag, maximum transverse exponent and reduced Lyapunov exponent, in that order. Discard rows flagged as excluded. Neutral tasks have `abs(kmin) <= 1e-9`. The marginal band is `abs(exponent) < 0.002`. For the four outcomes in Table S2, identify extinctions first (`n_ext > 0`). Among the remaining points, `d_trans < 1e-9` indicates synchrony and `d_trans > 1e-4` indicates desynchronization. The rest are ambiguous.

### 2.3. Nonnormality · Section 2.3

```sh
python -c "import sys; sys.path.insert(0,'code'); from revision.nonnormality import main; main()"
```

This writes `nonnormality_factors.csv` in the working directory and prints a Jacobian-product check. The paper reports 431 configurations, a maximum weighted condition number of 35.7 and a median of 3.7.

### 2.4. Early web departures · Section S7

```sh
python revision/webs_departure.py
```

The script reads 200 baseline scans and writes `.cache/rev3work/webs_departure.json`. Each case records the two-guild orbit, the two initializations and 20 further perturbations. The reference set contains 47 of 192 empirical cases and one of eight synthetic cases.

### 2.5. Finite-size scaling · Tables S11–S12 and Section S9

`fss_analysis.py` exposes functions. Call them explicitly to save the two returned tables.

```sh
python -c "from revision import fss_analysis as f; d=f.load(); s=f.published_slopes(d); r=f.realization_spread(d); print(len(d), len(s), len(r)); s.to_csv('.cache/rev3work/fss_slopes.csv', index=False); r.to_csv('.cache/rev3work/fss_spread.csv', index=False)"
```

The reference experiment has 1,320 runs, 1,192 retained realizations and 22 fitted groups. `published_slopes` fits pooled slopes and resamples runs. `realization_spread` fits medians, measures spread and resamples within size groups. Both use 2,000 bootstrap replicates.

## Guide to the paper

Table names are relative to `code/results/tables_rev/`. Paths beginning with `results/` are relative to `code/`. Tables 1 and 4 give definitions and a synthesis of the findings.

| Paper item | Drivers and selected outputs |
| --- | --- |
| Table S1, Fig. 1, Fig. S7 | `nets.py`, `exp_bif.py`, `exp_gate.py`, `results/tables/networks.csv` |
| Fig. 2, Table 2, Figs. S1–S2, Tables S2, S4–S5 | `exp_gate_v2.py`, `make_msf.py`, `exp_rev_msfconv.py`, `agreement_by_regime.csv`, `table2_agreement.csv`, `coverage_accuracy.csv`, `conv_rescored.csv`, section 2.2 above |
| Fig. 3, Tables S6–S7 | `exp_rev_bubble.py`, `exp_rev_upo.py`, `exp_rev_basin*.py`, `disagreement_mechanisms.csv`, `basin_summary.csv` |
| Fig. 4, Figs. S3–S4 | `exp_rev_misc.py`, `mutualism_preemption_rev.csv`, `flip_*.csv`, `mismatch_rows.csv`, `results/rev_misc/cont.json` |
| Fig. 5, Table 3, Table S8 | `exp_webs*.py`, `run_rev_webs_all.py`, `exp_rev_webs.py`, `webs_summary_rev.csv`, `web_robustness.csv`, `web_ic.csv`, section 2.4 above |
| Fig. 6, Fig. S5, Tables S3, S9–S10 | `exp_hetero.py`, `exp_hetcheck.py`, `exp_rev_hetero.py`, `hetero_flow.csv`, `hetero_by_sigma.csv`, `hetero_counterexamples.json` |
| Fig. 7, Fig. S6, Tables S11–S12 | `exp_fluct.py`, `exp_rev_mean.py`, `exp_rev_fss.py`, `mean_law_rev.csv`, `fss_runs.csv`, `fss_slopes.csv`, section 2.5 above |
| Fig. 8, Section S6 | `exp_rev_gate_extra.py`, `first_loss_rev.csv`, `xq_atlas.csv`, `rawwebs_first_loss.csv` |

The supplementary figure numbers follow the **printed** order. The plotting script retains its original filenames.

| Printed figure | Output stem | Printed figure | Output stem |
| --- | --- | --- | --- |
| S1 | `figS2_msf_convergence` | S5 | `figS6_heterogeneity_bounds` |
| S2 | `figS7_msf_unclipped` | S6 | `figS5_finite_size` |
| S3 | `figS3_mismatch` | S7 | `figS1_bifurcations` |
| S4 | `figS4_continuation` | | |

## Reproducibility limits

- Reaggregation of archived simulation data recovered 279,975 agreements among 280,000 decisive points and generated all 15 figures. Both test scripts passed. A complete simulation run from empty directories was not performed during packaging. Two plotting routines warned about empty slices. Check `code/figs_rev/bbox_report.json` and inspect the plotted data.
- For the atlas, use the classification in `make_numbers_rev.py`. Three legacy summary fields (`fl_n_kmin_neg`, `fl_kmin_neg_pred_ok` and `comp_n`) compare an eigenvalue directly with zero and changed under round-off. The revised classification uses a tolerance of `1e-9`.
- Floating-point differences can alter chaotic trajectories. A local rerun found 1,214 non-neutral marginal points in phase 1. On the fixed phase 2 list, 58 of 18,485 four-way outcome labels differed from the revision table when extinction was counted separately. The supplied scripts do not export the final combined atlas or web CSV tables.
- The finite-size code groups by the recorded component size `N`. The revision reports six nominal sizes. In the archived Erdős–Rényi data, two realizations have 799 and 3,199 nodes instead of 800 and 3,200. This gives eight distinct sizes and affects the spread and stratified intervals. The original revision-specific grouping and final table export are unavailable.
- Of 272 synchronized chaotic points, 267 have a positive and four a negative embedded-orbit indicator in the archived analysis. One GLV point (`ER_k60`, degree normalization, γ = −0.5, α = 2.65) is outside the initial orbit search because the initial exponent is marginal. It remains unclassified in that comparison.

## Data and license

The [network catalogue](code/data/data_manifest.csv) gives identifiers, sources, references and adjacency fingerprints. The 27 empirical unipartite networks come from [Netzschleuder](https://networks.skewed.de/). The 24 plant–pollinator webs come from [bipartite 2.24](https://cran.r-project.org/package=bipartite). The main analyses use binary interactions. The weighted robustness analysis uses visit counts. The loaders retain the largest connected component. Eight synthetic networks and the finite-size ensembles are generated with fixed seeds.

The three JSON inputs in `code/data/` are ready to use offline. Keep their names and order intact. The empirical data describe network structure. The population trajectories are simulated.

The authors' code is distributed under the [MIT License](LICENSE). Third-party data remain subject to their respective terms and attribution requirements. Cite the paper and the original data sources used in your analysis.
