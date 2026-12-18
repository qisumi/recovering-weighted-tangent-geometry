# Recovering Weighted Tangent Geometry from a Single-Scale Score Field

**ICLR 2027** · Ziqi Zhao, Run Xu, Yu Chen, Chuanzheng Shi, and Qingjian Ni

School of Computer Science and Engineering, Southeast University, Nanjing, China

Correspondence: Qingjian Ni ([nqj@seu.edu.cn](mailto:nqj@seu.edu.cn)). Contact: `{ziqizhao, chenyu02, shichuanzheng, nqj}@seu.edu.cn`, `leibudao@gmail.com`.

A three-ray junction and a four-ray junction can have the same log-density Hessian at the vertex.
Can the score at one noise scale distinguish them? We estimate the vertex and the homogeneity
degree by integrating a score identity against Gaussian test functions. We then query the score
on a sphere around the estimated vertex and recover angular moments from its tangential component.

## Check the published results

From the repository root, with Python 3.9 or later:

~~~sh
python3 scripts/check_results.py
python3 scripts/generate_tables.py
~~~

Both commands use the standard library. The first checks eleven groups of results, including
recovery thresholds, training pairs, validation choices and moment errors. The second writes
nine LaTeX tables and two files of constants to `outputs/tables/`. Neither command trains a model.

The CSVs in `results/` are the inputs to these commands. New runs write to `outputs/`.
Keep these directories separate when comparing a fresh run with the paper.
The simulations generate their own data. No model weights or external datasets are needed.

## Run the experiments

For numerical experiments and plotting, use Python 3.10–3.12 in a virtual environment.
The pinned versions were tested with Python 3.12 on an Apple silicon CPU.

~~~sh
python3 -m venv .venv
source .venv/bin/activate
python3 -m pip install -r requirements.txt
python3 -m experiments.joint_recovery.experiment --stage check
python3 scripts/draw_replay_spectrum.py
python3 -m analysis.tangent_bias_rate --figure
python3 -m analysis.learned_score_convergence --figure
~~~

The numerical check integrates radial kernels independently, tests the KDE score and checks
spherical harmonics at degree 1.5. The spectrum command reads the saved mode errors and writes
`outputs/figures/replay_spectrum.pdf`. The two `--figure` commands plot the saved
bias and convergence data under `outputs/original/` without training.

### Geometry and finite samples

~~~sh
python3 -m analysis.shell_hessian_feasibility
python3 -m analysis.tangent_bias_rate
python3 -m analysis.single_scale_joint_recovery --device cpu --pilot
python3 -m analysis.finite_query_recovery
python3 -m analysis.empirical_kde_recovery
python3 -m analysis.appendix_constants
~~~

Remove `--pilot` for the full calibration experiment. The spherical inverse accepts a positive
`homogeneity` and defaults to 1. The finite-query sweep aggregates 104,352 trials. The KDE
study keeps 6,528 individual trials. These programs write to `outputs/original/`.
The constants program reads the published CSVs, including the recorded training times.

### Estimated center and homogeneity

~~~sh
python3 -m experiments.joint_recovery.experiment --jobs 2
python3 -m experiments.joint_recovery.summarize --results outputs/joint_recovery
~~~

The planar experiment uses independent calibration and reconstruction samples.
The sample sizes 1,152 and 9,216 refer to each fold. The four input combinations share
the same geometry and random draws. The spherical experiment uses the same 20 cones
at quadrature orders 13, 25 and 49. Order 49 is a follow-up precision check.
Use `--stage planar` or `--stage sphere` to run one part. The summary command without
`--results` checks both published trial files and writes a new summary under `outputs/`.

### Learned fields

~~~sh
python3 -m analysis.learned_score_sensitivity --device auto
python3 -m analysis.learned_score_evaluation --device auto
python3 -m analysis.learned_score_convergence --device auto
python3 -m experiments.learned_5d --jobs 2
python3 -m experiments.replay_spectrum --jobs 2
python3 -m experiments.scale_and_convergence
~~~

Use `--check` on any of the three training modules in `analysis/` to verify saved
aggregations without training. Sensitivity and evaluation accept `--pilot --device cpu`
for shorter runs. The convergence pilot still trains four models for 50,000 updates each.
For parallel runs, give each worker `--partial-only --shard-count N --shard-index I`
with a distinct index from 0 through N−1. Use a shared output directory and run
`python3 -m analysis.learned_score_convergence --finalize` after all workers finish.

The five-dimensional experiment fits five networks on one six-ray geometry. It measures
the first moment and the traceless second moment. Each recovery uses 589,824 vector
queries for calibration and 65,536 shared by the two moments. The spectrum experiment
fits paired 1k and 5k models from the same seeds on CPU. Both programs accept `--pilot`
for one seed at the original training budget.

The last command reads the published runs. It pairs 5k and 50k checkpoints and chooses
a scale for each 50k plain MLP by minimizing score discrepancy from the training-sample
KDE on a rotated validation grid. Test angles are disjoint. With the center and degree
given, 25 of 40 models recover the full geometry, compared with 20 at the best fixed scale.
The 6/40 result in Appendix K.5 concerns a separate set of 5k models.

### Recorded costs

On an Apple silicon CPU with two workers, the paired recovery, five-dimensional and
spectrum experiments took about 14, 9 and 40 seconds respectively in a local rerun.
The sensitivity and cross-geometry runs took 8.16 and 15.51 minutes on CUDA.
Their CPU pilots took 18.5 and 12.0 seconds. For the convergence study, the sum of
per-model training times on an NVIDIA GeForce RTX 5070 Ti was 7.51 hours across
110 full runs (5.5 million updates). Filter the run log by `mode == "full"` before
summing. Four pilot records overlap with the full design. Elapsed time depends on
parallelism. Numerical results can vary with hardware and library versions.

## Paper and data

Paths in the last column are relative to `results/`. An unqualified filename belongs
to `original/`. The table generator uses the saved rows. The tangent-bias and convergence
programs also render their own figures. For the other plots we provide numerical inputs
where indicated. The method overview is a schematic.

| Paper location | Program | Data |
| --- | --- | --- |
| Hessian collision and shell harmonics | `analysis/shell_hessian_feasibility.py` | `hessian_collision.csv`, `shell_hessian_metrics.csv`, `harmonic_conditioning.csv` |
| Calibration and reconstruction table | `analysis/single_scale_joint_recovery.py` | `single_scale_joint_recovery.csv` |
| Tangent-bias figure, Appendix B | `analysis/tangent_bias_rate.py` | `tangent_bias_rate.csv`, `tangent_bias_rate_figure_data.csv` |
| Paired input table, K.1 | `experiments/joint_recovery/experiment.py`, `summarize.py` | `joint_recovery/planar-trials.csv`, `joint_recovery/sphere-trials.csv` |
| Five-dimensional moments, K.1 | `experiments/learned_5d.py` | `learned_5d/learned-5d.csv` |
| Finite-query figure and certificate table, K.2 | `analysis/finite_query_recovery.py` | `finite_query_sweep.csv`, `certificate_execution_sweep.csv` |
| Empirical KDE figure, K.3 | `analysis/empirical_kde_recovery.py` | `empirical_kde_rows.csv`, `empirical_kde_aggregate.csv` |
| Training budget figure, K.4 | `analysis/learned_score_sensitivity.py` | `learned_score_sensitivity_rows.csv` |
| Cross-geometry figure and tables, K.5 and K.7 | `analysis/learned_score_evaluation.py` | `learned_score_evaluation_rows.csv`, `learned_score_threshold_sensitivity.csv` |
| Spectrum table and figure, K.5 | `experiments/replay_spectrum.py`, `scripts/draw_replay_spectrum.py` | `spectrum/replayed-spectrum.csv` |
| Convergence table and figure, K.6 | `analysis/learned_score_convergence.py` | `learned_score_convergence_rows.csv`, `learned_score_convergence_monitor.csv`, `learned_score_convergence_runs.csv` |
| Paired errors and scale table, K.6 | `experiments/scale_and_convergence.py` | `scale_selection/paired-5k-50k.csv`, `scale_selection/scale-diagnostic.csv` |
| Numerical constants | `analysis/appendix_constants.py`, `scripts/generate_tables.py` | `appendix_constants.csv` and the convergence files above |

## Citation

~~~bibtex
@inproceedings{zhao2027recovering,
  title     = {Recovering Weighted Tangent Geometry from a Single-Scale Score Field},
  author    = {Zhao, Ziqi and Xu, Run and Chen, Yu and Shi, Chuanzheng and Ni, Qingjian},
  booktitle = {International Conference on Learning Representations},
  year      = {2027}
}
~~~

## License

[MIT](LICENSE)
