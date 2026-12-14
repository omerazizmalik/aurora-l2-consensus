"""Runs every experiment in the AURORA evaluation design (manuscript Sec. 6) and writes
raw per-trace results to results/raw/. Usage:
    python run_experiments.py [--workers 4] [--episodes 150] [--only main,ablation,pareto,sensitivity,catalog]
    python run_experiments.py --quick      # smoke test: every code path, few seeds/episodes, writes results_quick/
Re-running skips jobs whose output file already exists. The output folder can be changed with the
AURORA_RESULTS environment variable.
"""
import argparse, json, os, pickle, time, itertools
from multiprocessing import Pool
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(os.environ.get("AURORA_RESULTS", os.path.join(HERE, "results")))
RAW = os.path.join(OUT, "raw")


def episode_metrics(policy, trace, cfg, forecaster, keep_traj=False):
    from aurora_sim.env import L2Env
    from aurora_sim import params as P
    env = L2Env(cfg, forecaster); env.reset(trace); policy.reset(env)
    rec = []
    while True:
        _, _, _, done, info = env.step(policy.act(env))
        rec.append(info)
        if done: break
    served = np.array([r["served"] for r in rec]); A = np.array([r["A"] for r in rec])
    L = np.array([r["L"] for r in rec]); G = np.array([r["G"] for r in rec]); E = np.array([r["E"] for r in rec])
    R = np.array([r["R"] for r in rec]); sw = np.array([r["switched"] for r in rec])
    w = served / max(served.sum(), 1)
    order = np.argsort(L); cw = np.cumsum(A[order]) / max(A.sum(), 1)
    out = dict(cum_cost=float(sum(r["J_eval"] for r in rec)),
               latency_s=float(np.sum(w * L)),
               p95_latency_s=float(L[order][np.searchsorted(cw, 0.95).clip(max=len(L) - 1)]),
               gas_gwei_per_tx=float(np.sum(G * served) / max(served.sum(), 1)),
               energy_J_per_tx=float(np.sum(E * served) / max(served.sum(), 1)),
               mean_risk=float(R.mean()), frac_risk_over_max=float(np.mean(R > cfg.r_max)),
               switches_per_1k=float(sw.sum() * 1000 / len(rec)), downtime_s=float(sum(r["D"] for r in rec)),
               violation_rate=float(np.mean([r["viol"] for r in rec])),
               throughput_tx_s=float(served.sum() / (len(rec) * P.EPOCH_S)),
               served_frac=float(served.sum() / max(A.sum(), 1)))
    if keep_traj:
        out["traj"] = dict(c=[int(r["c"]) for r in rec], A=A.tolist(), L=L.tolist(), R=R.tolist())
    return out


def trace_key(tr):
    i = tr["info"]
    return dict(family=i["family"], variant=str(i.get("users", i.get("a", i.get("attack", "")))))


def evaluate_all(policies, seed, cfg, forecaster, traj_family="W3"):
    from aurora_sim.workloads import test_suite
    rows, trajs = [], {}
    suite = test_suite(seed)
    for ti, tr in enumerate(suite):
        for pol in policies:
            fc = forecaster if getattr(pol, "uses_forecaster", False) else None
            keep = seed == 0 and tr["info"]["family"] == traj_family and ti == 11
            m = episode_metrics(pol, tr, cfg, fc, keep_traj=keep)
            if "traj" in m:
                trajs[pol.name] = m.pop("traj"); trajs["lam"] = tr["lam"].tolist(); trajs["info"] = tr["info"]
            rows.append(dict(method=pol.name, seed=seed, trace=ti, **trace_key(tr), **m))
    return rows, trajs


def baseline_policies(cfg, hyst):
    from aurora_sim import params as P
    from aurora_sim.baselines import Static, VeraonetRule, VeraonetHyst, Greedy, Oracle
    pols = [Static(c) for c in range(P.NP) if cfg.catalog[c]]
    pols += [VeraonetRule(), VeraonetHyst(**hyst), Greedy(cfg), Oracle(cfg)]
    return pols


def get_forecaster(seed):
    from aurora_sim.forecaster import GRUForecaster
    from aurora_sim.workloads import training_trace
    rng = np.random.default_rng(90_000 + seed)
    return GRUForecaster(seed).fit([training_trace(rng) for _ in range(200)])


def run_job(job):
    import torch
    torch.set_num_threads(1)
    from aurora_sim import params as P
    from aurora_sim.agents import train_dqn, train_ppo, AuroraPolicy, HP
    name = job["name"]; path = os.path.join(RAW, name + ".pkl")
    if os.path.exists(path):
        return name, "cached"
    t0 = time.time()
    seed = job["seed"]
    cfg = P.SimConfig(w=np.array(job.get("w", P.PROFILES["balanced"])), switch_scale=job.get("sigma", 1.0),
                      dwell=job.get("dwell", P.DWELL))
    if job.get("catalog") is not None:
        cfg.catalog = np.array(job["catalog"], bool)
    train_cfg = P.SimConfig(**{**cfg.__dict__})
    if job.get("no_switch_cost"):
        train_cfg.w_switch = 0.0
    fc = None if job.get("no_forecaster") else get_forecaster(seed)
    use_shield = not job.get("no_shield")
    trainer = train_ppo if job.get("ppo") else train_dqn
    net, log = trainer(train_cfg, seed, fc, use_shield, episodes=job["episodes"])
    pol = AuroraPolicy(net, cfg, use_shield, "ppo" if job.get("ppo") else "dqn")
    pol.name = job.get("label", "AURORA"); pol.uses_forecaster = True
    pols = [pol] + (baseline_policies(cfg, job["hyst"]) if job.get("with_baselines") else [])
    rows, trajs = evaluate_all(pols, seed, cfg, fc)
    for r in rows:
        r.update(experiment=job["exp"], profile=job.get("profile", ""), sigma=cfg.switch_scale, dwell=cfg.dwell,
                 w=list(np.round(cfg.w, 3)))
    res = dict(job={k: v for k, v in job.items()}, rows=rows, trajs=trajs, log=log,
               decision_ms=float(np.median(pol.decision_times) * 1e3), runtime_s=time.time() - t0)
    with open(path, "wb") as f:
        pickle.dump(res, f)
    return name, f"{time.time() - t0:.0f}s"


def tune_hysteresis():
    """Grid search of the VERAONET-Hyst band and dwell on training traces (Sec. 6.4)."""
    path = os.path.join(OUT, "hysteresis_grid.json")
    if os.path.exists(path):
        return json.load(open(path))["best"]
    from aurora_sim import params as P
    from aurora_sim.baselines import VeraonetHyst
    from aurora_sim.workloads import training_trace
    rng = np.random.default_rng(77_777)
    traces = [training_trace(rng) for _ in range(40)]
    cfg = P.SimConfig(); grid = []
    for h, d in itertools.product([0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0], [1, 3, 6, 12]):
        c = np.mean([episode_metrics(VeraonetHyst(h, d), tr, cfg, None)["cum_cost"] for tr in traces])
        grid.append(dict(h=h, dwell=d, mean_cum_cost=c))
    best = min(grid, key=lambda g: g["mean_cum_cost"])
    best = dict(h=best["h"], dwell=best["dwell"])
    json.dump(dict(grid=grid, best=best), open(path, "w"), indent=1)
    return best


def pareto_weights(n=8, seed=0):
    rng = np.random.default_rng(seed)
    W = [np.array([0.2] * 5)]
    while len(W) < n:
        w = rng.dirichlet(np.ones(5) * 0.7); w = 0.05 + 0.75 * w   # keep every weight >= 0.05
        W.append(w / w.sum())
    return [list(np.round(w, 4)) for w in W]


def build_jobs(episodes, only):
    """Main and ablation policies train for `episodes`; the sweeps (Pareto, sensitivity, catalog)
    use 2/3 of that to fit the compute budget (validation return plateaus by ~60 episodes, Fig. 9)."""
    from aurora_sim import params as P
    short = int(round(episodes * 2 / 3))
    hyst = tune_hysteresis()
    jobs = []
    if "main" in only:
        for prof, s in itertools.product(P.PROFILES, range(10)):
            jobs.append(dict(name=f"main_{prof}_s{s}", exp="main", profile=prof, w=list(P.PROFILES[prof]), seed=s,
                             episodes=episodes, with_baselines=True, hyst=hyst))
    if "ablation" in only:
        for ab, s in itertools.product(["no_forecaster", "no_switch_cost", "no_shield", "ppo"], range(10)):
            label = {"no_forecaster": "w/o forecaster", "no_switch_cost": "w/o switching cost",
                     "no_shield": "w/o shield", "ppo": "PPO learner"}[ab]
            jobs.append(dict(name=f"abl_{ab}_s{s}", exp="ablation", profile="balanced", seed=s, episodes=episodes,
                             label=label, hyst=hyst, **{ab: True}))
    if "pareto" in only:
        for i, w in enumerate(pareto_weights()):
            for s in range(2):
                jobs.append(dict(name=f"pareto_w{i}_s{s}", exp="pareto", profile=f"w{i}", w=w, seed=s,
                                 episodes=short, with_baselines=(s == 0), hyst=hyst))
    if "sensitivity" in only:
        for sig in [0.0, 0.25, 0.5, 2.0, 4.0]:
            for s in range(3):
                jobs.append(dict(name=f"sens_sigma{sig}_s{s}", exp="sens_sigma", profile="balanced", sigma=sig, seed=s,
                                 episodes=short, with_baselines=True, hyst=hyst))
        for d in [1, 6, 12]:
            for s in range(3):
                jobs.append(dict(name=f"sens_dwell{d}_s{s}", exp="sens_dwell", profile="balanced", dwell=d, seed=s,
                                 episodes=short, with_baselines=True, hyst=hyst))
    if "catalog" in only:
        for s in range(3):
            jobs.append(dict(name=f"cat4_s{s}", exp="catalog4", profile="balanced", seed=s, episodes=short,
                             catalog=[1, 1, 1, 1, 0], with_baselines=True, hyst=hyst))
    return jobs


def quick_jobs(episodes=5):
    """One or two jobs of every kind, short training: checks that the whole pipeline runs (minutes, not hours).
    Numbers from quick mode are NOT results."""
    from aurora_sim import params as P
    hyst = tune_hysteresis()
    b = dict(profile="balanced", episodes=episodes, hyst=hyst)
    J = [dict(name=f"main_balanced_s{s}", exp="main", w=list(P.PROFILES["balanced"]), seed=s, with_baselines=True, **b)
         for s in range(2)]
    for ab, label in [("no_forecaster", "w/o forecaster"), ("no_switch_cost", "w/o switching cost"),
                      ("no_shield", "w/o shield"), ("ppo", "PPO learner")]:
        J.append(dict(name=f"abl_{ab}_s0", exp="ablation", seed=0, label=label, **{ab: True}, **b))
    for i, w in enumerate(pareto_weights()[:2]):
        J.append(dict(name=f"pareto_w{i}_s0", exp="pareto", **{**b, "profile": f"w{i}"}, w=w, seed=0, with_baselines=True))
    J.append(dict(name="sens_sigma0.0_s0", exp="sens_sigma", sigma=0.0, seed=0, with_baselines=True, **b))
    J.append(dict(name="sens_dwell1_s0", exp="sens_dwell", dwell=1, seed=0, with_baselines=True, **b))
    J.append(dict(name="cat4_s0", exp="catalog4", seed=0, catalog=[1, 1, 1, 1, 0], with_baselines=True, **b))
    return J


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=150)
    ap.add_argument("--only", default="main,ablation,sensitivity,catalog,pareto")
    ap.add_argument("--quick", action="store_true", help="smoke test into results_quick/ (not for the paper)")
    a = ap.parse_args()
    if a.quick and "AURORA_RESULTS" not in os.environ:
        OUT = os.path.join(HERE, "results_quick"); RAW = os.path.join(OUT, "raw")
        os.environ["AURORA_RESULTS"] = OUT          # inherited by worker processes (fork or spawn)
    os.makedirs(RAW, exist_ok=True)
    jobs = quick_jobs() if a.quick else build_jobs(a.episodes, a.only.split(","))
    print(f"{len(jobs)} jobs", flush=True)
    with Pool(a.workers) as pool:
        for i, (name, status) in enumerate(pool.imap_unordered(run_job, jobs)):
            print(f"[{i + 1}/{len(jobs)}] {name}: {status}", flush=True)
