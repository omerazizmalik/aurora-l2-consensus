"""Trains the seed-0 balanced AURORA policy once more, saves its weights (results/policy_balanced_s0.pt)
and records protocol timelines on the W4 adversarial test traces (seed 0) for Fig. 6b.
The training call is identical to run_experiments.py's main job for seed 0."""
import os, sys, pickle, numpy as np, torch
QUICK = "--quick" in sys.argv          # 5 training episodes, writes results_quick/ (smoke test only)
if QUICK and "AURORA_RESULTS" not in os.environ:
    os.environ["AURORA_RESULTS"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_quick")
torch.set_num_threads(1)
from aurora_sim import params as P
from aurora_sim.agents import train_dqn, AuroraPolicy
from aurora_sim.workloads import test_suite
from aurora_sim.baselines import VeraonetRule, VeraonetHyst, Oracle, Static
import run_experiments as R
os.makedirs(R.OUT, exist_ok=True)

cfg = P.SimConfig()
fc = R.get_forecaster(0)
net, log = train_dqn(cfg, 0, fc, True, episodes=5 if QUICK else 150)
torch.save(net.state_dict(), os.path.join(R.OUT, "policy_balanced_s0.pt"))
hyst = R.tune_hysteresis()
pol = AuroraPolicy(net, cfg); pol.name = "AURORA"; pol.uses_forecaster = True
out = {}
for tr in test_suite(0):
    if tr["info"]["family"] != "W4": continue
    att = tr["info"]["attack"]; out[att] = dict(info=tr["info"], lam=tr["lam"].tolist(), rho=tr["rho"].tolist(),
                                                 online=tr["online"].tolist())
    for p in [pol, VeraonetRule(), VeraonetHyst(**hyst), Oracle(cfg), Static(P.PBFT)]:
        m = R.episode_metrics(p, tr, cfg, fc if p is pol else None, keep_traj=True)
        out[att][p.name] = dict(c=m["traj"]["c"], cum_cost=m["cum_cost"])
pickle.dump(out, open(os.path.join(R.OUT, "w4_timelines_s0.pkl"), "wb"))
print({a: {k: round(v["cum_cost"], 1) for k, v in d.items() if isinstance(v, dict) and "cum_cost" in v} for a, d in out.items()})
