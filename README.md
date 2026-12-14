# AURORA: simulator, RL agent and experiments

Code and data for the paper **"AURORA: An AI-Driven Multi-Objective Consensus Optimization Framework for Adaptive
Layer-2 Blockchain Networks"** by Omer Aziz (National University of Modern Languages), Muhammad Shoaib Farooq (University
of Management and Technology) and Momina Shaheen (University of Roehampton), submitted to *ACM Transactions on Autonomous
and Adaptive Systems* (TAAS).

AURORA selects the consensus protocol (PoW, APoW, PoS, DPoS or PBFT) of a Layer-2 sidechain or sequencer committee at
epoch boundaries. It uses a shielded Lagrangian Double DQN that trades off latency, fee (gas) cost, energy, security risk,
throughput and the cost of switching. This repository contains the simulator, the agent, every baseline, the scripts that
produce each table and figure in the paper, the raw results of the runs reported there, and the figures themselves.

**Simulation results only.** No testbed validation on Geth or Ganache has been done. Protocol parameters are
calibrated against values read by eye from the published Fig. 5 of VERAONET (doi:10.1038/s40494-026-02366-1), because
the raw logs are not available. The model's latency fit is off by 12–22% on that data. The PBFT parameters are
assumptions. All assumptions are listed under "Modelling assumptions and limitations" below.

License: MIT (see `LICENSE`). How to cite: see `CITATION.cff`.

## Quick start

```bash
git clone <repository-url> && cd aurora-l2-consensus
python3.13 -m venv .venv && source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0   # optional: CPU-only torch (~200 MB, not ~5 GB of CUDA libraries)
pip install -r requirements.txt

# smoke test (about 3 min on 4 cores): runs every code path with 5 training episodes, writes results_quick/ and figures_quick/
python run_experiments.py --quick --workers 4
PYTHONPATH=. python fig6_w4_policy.py --quick
PYTHONPATH=. python analyze.py --quick
```

Quick-mode numbers are **not** results. They only show that the pipeline runs. Tested in a fresh virtual environment on
Linux with Python 3.13 (2026-12-14). No GPU is needed. (Windows: set `PYTHONPATH` with `set PYTHONPATH=.`.)

## Headline results (balanced profile, 10 seeds, cumulative cost per 2-day episode, lower is better)

| Workload | AURORA | Best static | VERAONET-Rule | VERAONET-Hyst | Greedy | Oracle |
|---|---|---|---|---|---|---|
| W1 steady | 106.4 | 105.1 (PBFT) | 140.1 | 136.9 | 104.2 | 103.9 |
| W2 diurnal | 93.2 | 91.7 (PBFT) | 112.1 | 104.6 | 92.1 | 91.7 |
| W3 exhibition burst | 92.3 | 91.3 (PBFT) | 115.0 | 105.6 | 91.4 | 91.3 |
| W4 adversarial | 98.4 | 110.2 (PBFT) | 132.8 | 125.4 | 96.8 | 96.2 |

Full tables with 95% CIs: `results/table_main_<W>_<profile>.md`; tests: `results/significance_cum_cost.md`.

What the numbers say, including where the paper's hypotheses fail:

- **Against VERAONET's rules, AURORA is clearly better.** Cost is 17–26% lower than VERAONET-Rule and 11–22% lower than the
  tuned hysteresis version on every workload (balanced profile), and 14–37% and 8–34% lower across all four preference
  profiles (Wilcoxon, Holm-corrected p < 0.001).
  Most of this gap comes from VERAONET's rule running PoW/APoW at low load. In VERAONET's own Geth data, PoS and DPoS are
  cheaper, faster and use less energy than PoW at every load, so the PoW branch of the rule costs fees and energy without a
  measured benefit. The rule also switches about 45–72 times per 1,000 epochs, against 0.5–4 for AURORA.
- **H1 is not supported in benign conditions.** On W2 and W3, AURORA beats PoW, APoW, PoS and DPoS but is 1.0–1.6% *worse*
  than static PBFT (significant). With the assumed PBFT parameters, PBFT is the best protocol in every benign epoch, so the
  right policy is not to switch at all, and the learned policy is a little worse than doing that. In the 4-protocol
  (VERAONET-only) catalog, the same pattern holds against static DPoS (`cat4_*` runs).
- **Adaptivity pays under faults and attacks (W4).** AURORA is 10.8% cheaper than static PBFT and 19–21% cheaper than
  static PoS/DPoS, and it keeps security risk above R_max in 0.08% of epochs, against 5.0% for VERAONET-Rule. When crashes
  push BFT-style protocols past 1/3 faulty, AURORA moves to APoW, which keeps running, and moves back afterwards (Fig. 6b).
- **AURORA does not beat a model-based myopic controller.** Greedy, which knows the simulator's performance models, is
  0.6–2.2% cheaper than AURORA under three of the four profiles, and the hindsight Oracle is 0.6–2.6% cheaper. Under the
  security-first profile AURORA is cheaper than Greedy by 1.7–4.3% on W2–W4. Because the best protocol changes rarely, Proposition 1's
  oscillation penalty hardly arises for Greedy, which switches only 2–6 times per 1,000 epochs.
- **H2 (fewer switches): supported.** 68–103× fewer switches than VERAONET-Rule on W2/W3, and about 3–9× fewer than VERAONET-Hyst.
- **H3 (risk near zero under W4): partly supported.** AURORA stays near zero, and VERAONET-Rule does not. But the unshielded
  ablation also stays near zero (0.12%), because risk is in the reward and BFT protocols stall above 1/3 faulty. In this
  simulator the shield is a guarantee that costs nothing, not a measurable improvement.
- **H4 (components):** removing the switching cost raises W3 switches from 0.7 to 40 per 1,000 epochs (high seed variance)
  and cost by 2.3%. Removing the forecaster raises W3 cost by 1.9% (p < 0.001), although the GRU is barely more accurate than
  persistence. PPO is 1.3% worse than Double DQN on W3 (p = 0.008) and converges faster (Fig. 9).
- **H5 (steady load):** AURORA is within 1.7–2.9% of the best static protocol at every load level, and switches at most
  3.5 times per 1,000 epochs (mostly at 10 users).
- **Sensitivity (Fig. 8, 3 seeds per setting):** AURORA's switch count falls from 64 to about 0 per 1,000 epochs as σ goes
  from 0 to 4, while its cost stays within about 4%. The dwell time matters little.

For the paper, the honest framing these results support is that a learned, shielded controller removes the oscillation
and the PoW-at-low-load overhead of rule-based switching, and earns its keep under validator faults and stake
concentration. In benign conditions, a well-chosen static protocol is already near-optimal.

## Reproducing the paper

The shipped `results/raw/*.pkl` hold every run reported in the paper, so the tables and figures can be rebuilt without
retraining:

```bash
PYTHONPATH=. python analyze.py              # all tables, tests and Figs. 6-9 from results/raw (~2 min)
PYTHONPATH=. python estimation_error.py     # shield estimation-error table (~1 min)
python -m aurora_sim.calibration            # prints the calibration fit (calibration table)
```

To retrain from scratch, delete or move `results/` first, because finished runs are skipped:

```bash
python run_experiments.py --workers 4       # 123 training runs: ~2.5 h on 4 CPU cores (~2-3 min per run per core)
PYTHONPATH=. python fig6_w4_policy.py       # seed-0 policy weights + W4 timelines for Fig. 6b (~4 min)
PYTHONPATH=. python analyze.py
PYTHONPATH=. python estimation_error.py
```

| Paper item | Produced by | Output |
|---|---|---|
| Table 7 (main comparison, W3) and supplementary tables | `run_experiments.py` (main) → `analyze.py` | `results/table_main_<W>_<profile>.md/.csv` |
| Significance tests | `analyze.py` | `results/significance_cum_cost.md`, `oracle_gap_pct_balanced.csv` |
| Table 8 (ablations) | `run_experiments.py` (ablation) → `analyze.py` | `results/table8_ablation.md`, `ablation_significance.md` |
| Table 9 (overhead) | `analyze.py` | `results/table9_overhead.md`, `handover_matrix_s.md` |
| Calibration table | `aurora_sim/calibration.py` | `results/table_calibration.md`, `calibration.csv` |
| Estimation-error table | `estimation_error.py` | `results/estimation_error.md/.csv` |
| Hypotheses H1–H5 | `analyze.py` | `results/hypotheses.md` |
| Fig. 6 | main runs, seed 0 → `analyze.py` | `figures/fig6_protocol_timeline_W3.png` |
| Fig. 6b | `fig6_w4_policy.py` → `analyze.py` | `figures/fig6b_protocol_timeline_W4.png` |
| Fig. 7 | `run_experiments.py` (pareto) → `analyze.py` | `figures/fig7_pareto.png` |
| Fig. 8 | `run_experiments.py` (sensitivity) → `analyze.py` | `figures/fig8_sensitivity.png` |
| Fig. 9 | main + PPO ablation runs → `analyze.py` | `figures/fig9_learning_curves.png` |

A subset can be run with `--only main,ablation` (choices: main, ablation, pareto, sensitivity, catalog). The
`AURORA_RESULTS` and `AURORA_FIGURES` environment variables change the output folders.

Everything is seeded. Training seed `s` trains on traces from `np.random.default_rng(s)` and is evaluated on the test
suite `test_suite(s)` (seed `10000+s`). Every method sees that suite identically, so all comparisons are paired.
Torch runs single-threaded. Small floating-point differences across machines and torch builds can change individual
training runs slightly, but rebuilding the tables from the shipped raw results gives identical files.

## Layout

| Path | Contents |
|---|---|
| `aurora_sim/params.py` | **Every constant**, each tagged with its source: `[V]` VERAONET paper, `[M]` AURORA paper, `[L]` literature, `[A]` assumption to confirm |
| `aurora_sim/calibration.py` | VERAONET Fig. 5 (Geth) points and the fit of finality delay, capacity and fee curve per protocol |
| `aurora_sim/workloads.py` | W1–W4 generators (Eq. 3, Table 4), adversary scenarios, telemetry with median aggregation; W5 replay hook |
| `aurora_sim/env.py` | Simulator: Eqs. (4)–(10), switching cost Eq. (8), handover downtime, BFT liveness, constraint terms |
| `aurora_sim/agents.py` | Shield (Alg. 2), Lagrangian Double DQN (Alg. 1, Eqs. 15–17), masked PPO |
| `aurora_sim/baselines.py` | Static ×5, VERAONET-Rule (VERAONET Alg. 1), VERAONET-Hyst, Greedy, hindsight DP Oracle |
| `aurora_sim/forecaster.py` | GRU forecaster (h = 6, W = 24) and Holt fallback |
| `run_experiments.py` | All experiment jobs (main, ablation, Pareto, sensitivity, 4-protocol catalog) |
| `analyze.py` | Tables, Wilcoxon tests, hypotheses check, Figs. 6–9 |
| `results/raw/*.pkl` | One file per training run: per-trace metrics for every method, learning log, trajectories |
| `results/*.md, *.csv` | Tables (see below) |
| `results/policy_balanced_s0.pt` | Trained weights of the seed-0 balanced policy |
| `figures/` | Fig. 6, 6b, 7, 8, 9 (300 dpi PNG, same fonts and colours as Figs. 1–5) |

## Modelling assumptions and limitations

1. **Simulator granularity.** Sec. 6.2 calls it a discrete-event simulator in the style of SimBlock. What is implemented is an
   epoch-level simulator: Poisson arrivals per epoch and a fluid queue whose backlog carries across epochs (the "simulator
   tracks the backlog explicitly" case of Eq. 4). There is no per-message network layer.
2. **Chosen settings:** epoch length Δ = 300 s; dwell T_dw = 3 epochs; forecast horizon h = 6, window W = 24;
   dual step η_μ = 0.05; κ = (0.05, 0.5, 0.1); R_max = 0.10; τ = 0.02; committee n = 21. Table 6 learning settings were used
   as written (2×128 MLP, Adam 1e-4, buffer 1e5, batch 64, target every 1,000 steps, ε 1→0.05, γ = 0.99), with 150 training
   episodes of 576 epochs (2 days) each; sweeps use 100 episodes.
3. **Calibration (Table "calibration").** VERAONET's Geth latency rises roughly linearly with the number of users, which matches
   N users submitting concurrently and being drained at capacity μ: L = d + N/(2μ). Fitting this gives finality delay d and
   capacity μ per protocol (mean absolute percentage error 12–22%). The points were **read by eye from the published Fig. 5**;
   the raw Geth logs are no longer available (confirmed by the author, 2026-12-14), so the digitized points are final. This
   is a stated limitation: the fit error is 12–22% (MAPE, latency) and 2–8% (gas), on top of the digitization error of about
   ±10%; testbed measurements are the way to tighten it. Energy uses VERAONET's J/tx midpoints at a
   reference load of 1,000 users, which implies about 95 W per PoW node and 10 W per PoS node.
4. **PBFT is not calibrated.** VERAONET did not run PBFT, so its finality (3 s), capacity (250 tx/s), fee curve (= PoS) and
   power (1.1 × PoS) are assumptions. Under these assumptions PBFT is the best static protocol in benign conditions, and this
   shapes the results. A 4-protocol run (VERAONET's catalog, no PBFT) is included to show what happens without it.
   A Geth/Besu testbed should measure PBFT/QBFT.
5. **Users to arrival rate.** 0.01 tx/s per active user (one transaction per 100 s), so VERAONET's 10–10,000 users map to
   0.1–100 tx/s. With this rate PoW/APoW saturate near 3,800 users, consistent with VERAONET's rule moving to PoS/DPoS
   above 1,000–5,000 users.
6. **Normalization (Eq. 9).** Latency, gas and energy use log-scale min–max bounds (1–600 s, 10²–10⁶ gwei, 1–10⁵ J), because
   they span several orders of magnitude. Throughput enters as shortfall relative to offered demand (backlog + arrivals),
   so a quiet epoch is not penalised for low throughput.
7. **Risk and liveness.** Faulty share counts the adversary plus crashed honest nodes for BFT-style finality (PoS, DPoS, PBFT),
   and the adversary's share of *online* hash power for PoW/APoW. BFT-style protocols lose liveness at ≥ 1/3 faulty.
   All thresholds θ = 1/3 (PoW: selfish mining with γ = 0). DPoS delegate share = 1.2 × stake share. The reward uses the
   *estimated* risk; reported risk uses the true value.
8. **VERAONET-Rule** implements VERAONET's Algorithm 1 thresholds (200 / 1,000 / 5,000 users). "E is not critical" is always
   true (no energy budget is modelled) and "tp > 500" is read as tx per minute, which always holds above 1,000 users.
   It sees the same median-aggregated telemetry as AURORA. **VERAONET-Hyst** adds a relative band and a dwell time, tuned
   by grid search on 40 training traces (`results/hysteresis_grid.csv`).
9. **Oracle** is a hindsight dynamic program over (protocol, epochs since switch) with true arrivals and risk, assuming no
   backlog is carried in; its schedule is then replayed in the simulator. It is therefore a near-bound, and an online
   method can tie it or beat it slightly.
10. **W5 (trace replay) was not run**, because no real heritage or Layer-2 trace is available. `make_trace("W5", rng, rate=...)`
    accepts any per-epoch arrival series (tx/s) once one is chosen.
11. **Statistics.** Each training seed is one replicate (10 seeds for main and ablations, 3 for sweeps). Tables give the mean
    ± 95% t-interval over per-seed means. Tests are Wilcoxon signed-rank, AURORA vs each baseline, paired over
    (seed, test trace), Holm-corrected within each workload, with rank-biserial effect size; a seed-level test (n = 10) is
    also reported. Cumulative cost is the undiscounted sum of J_k over a 576-epoch episode (balanced weights unless stated).

## Result files

| File | Paper item |
|---|---|
| `results/table_main_W3_balanced.md` | Table 7 |
| `results/table_main_{W1,W2,W4}_balanced.md`, `table_main_*_{cost-saving,security-first,energy-saving}.md` | Supplementary tables |
| `results/table8_ablation.md`, `ablation_significance.md` | Table 8 |
| `results/table9_overhead.md`, `handover_matrix_s.md` | Table 9 (simulator column) |
| `results/table_calibration.md`, `calibration.csv` | Calibration table (Sec. 6.2) |
| `results/significance_cum_cost.md` | Statistical tests, all profiles |
| `results/oracle_gap_pct_balanced.csv` | Gap to Oracle per method and workload |
| `results/hypotheses.md` | H1–H5 check, generated |
| `results/sensitivity.csv`, `pareto_*_points.csv` | Data behind Figs. 7 and 8 |
| `results/main_per_trace.csv` | Every main-experiment metric per method, seed and test trace |
| `figures/fig6_protocol_timeline_W3.png` | Fig. 6 (W3, seed 0) |
| `figures/fig6b_protocol_timeline_W4.png` | Suggested extra panel: W4 stake, crash, combined |
| `figures/fig7_pareto.png` | Fig. 7 (8 preference vectors × 2 seeds, W2–W4 test traces) |
| `figures/fig8_sensitivity.png` | Fig. 8 |
| `figures/fig9_learning_curves.png` | Fig. 9 (validation return and violation rate; 1.8% violations are unavoidable on the validation crash trace) |

## Shield estimation-error analysis (paper Sec. 5.3 / 7.4)

`PYTHONPATH=. python estimation_error.py` (numpy/pandas only, ~1 min) replays the shield on the test traces of seeds 0–9
with the estimator noise scaled by 0–4× and R_max ∈ {0.05, 0.10, 0.20}, and writes `results/estimation_error.{csv,md}`.
It is policy-independent: an unsafe admission bounds the unsafe epochs of any shielded policy. Result: unsafe admissions
stay at 0.07% of W4 epochs for every noise level up to 2× (all at crash/stake-jump onsets, i.e. within-epoch drift),
while larger noise mainly costs availability (11.8% false exclusions at 4×).

## Citation

If you use this code, please cite the AURORA paper, or this software release via `CITATION.cff` or its Zenodo DOI, and
VERAONET (O. Aziz, M. S. Farooq, A. Khelifi, A. Omer, *npj Heritage Science* 14:290, 2026, doi:10.1038/s40494-026-02366-1),
whose measurements calibrate the simulator.
