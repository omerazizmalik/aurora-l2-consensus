"""Estimation-error analysis for the safety shield (manuscript Sec. 5.3, Theorem 1).

The shield admits protocol c in epoch k iff the logistic risk of the estimate from the
epoch just finished, R(rho_hat_{c,k-1}), is at most R_max, i.e. iff
    rho_hat_{c,k-1} <= theta_c - m,   m = tau * ln((1 - R_max) / R_max).
Theorem 1 says no admitted protocol can exceed its tolerance threshold in epoch k when
    |rho_hat_{c,k-1} - rho_{c,k-1}| + |rho_{c,k} - rho_{c,k-1}| < m.

This script measures, policy-independently, how often that condition fails and how often
the shield admits a protocol whose true adversarial share is at or above its threshold
("unsafe admission"). Because every policy behind the shield picks from the admitted set,
the unsafe-admission rate is an upper bound on the unsafe-epoch rate of ANY shielded policy,
including AURORA. It needs only the trace generator (numpy), not the trained agents.

Sweeps: estimator noise multiplier s (s * EST_NOISE, default s = 1) and R_max.
Traces: the W4 test traces of seeds 0-9 (5 attack scenarios x 576 epochs each), plus all
test traces for the benign reference. Writes results/estimation_error.csv and .md.
Usage:  PYTHONPATH=. python estimation_error.py
"""
import os
import numpy as np
import pandas as pd
from aurora_sim import params as P
from aurora_sim.workloads import test_suite

OUT = os.path.abspath(os.environ.get("AURORA_RESULTS", os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")))
NOISE_MULT = [0.0, 0.5, 1.0, 2.0, 4.0]
R_MAXES = [0.05, 0.10, 0.20]
SEEDS = range(10)


def margin(r_max, tau=P.TAU_RISK):
    return tau * np.log((1 - r_max) / r_max)


def analyse(traces, s, r_max, rng):
    m = margin(r_max)
    th = P.THETA
    n_ep = cond_fail = cond1 = cond1_adm = unsafe_adm = unsafe_any_true = false_excl = empty = 0
    unsafe_adm_by_c = np.zeros(P.NP); err_max = 0.0; drift_max = 0.0
    for tr in traces:
        rho = tr["rho"]                                   # (K, NP) true shares
        rho_hat = np.clip(rho + rng.normal(0, 1, rho.shape) * P.EST_NOISE * s, 0, 1)
        err = np.abs(rho_hat - rho)[:-1]                  # estimate used for epoch k comes from k-1
        drift = np.abs(rho[1:] - rho[:-1])
        admit = rho_hat[:-1] <= th - m                    # shield admission for epochs 1..K-1
        unsafe = rho[1:] >= th                            # protocol c actually unsafe in epoch k
        truly_safe = rho[1:] <= th - m
        n_ep += admit.shape[0]
        cond_fail += np.sum(np.any(err + drift >= m, axis=1))
        gap = rho[1:] - rho_hat[:-1]                      # underestimation e + upward drift beta (signed)
        cond1 += np.sum(np.any(gap >= m, axis=1))
        cond1_adm += np.sum(np.any((gap >= m) & admit, axis=1))
        ua = admit & unsafe
        unsafe_adm += np.sum(np.any(ua, axis=1))
        unsafe_adm_by_c += ua.sum(axis=0)
        unsafe_any_true += np.sum(np.any(unsafe, axis=1))
        false_excl += np.sum(np.any(~admit & truly_safe, axis=1))
        empty += np.sum(~admit.any(axis=1))
        err_max = max(err_max, float(err.max())); drift_max = max(drift_max, float(drift.max()))
    return dict(noise_mult=s, r_max=r_max, margin=round(m, 4), epochs=n_ep,
                cond_fail_pct=100 * cond_fail / n_ep, thm_cond_fail_pct=100 * cond1 / n_ep,
                thm_cond_fail_admitted_pct=100 * cond1_adm / n_ep, unsafe_admission_pct=100 * unsafe_adm / n_ep,
                epochs_with_unsafe_protocol_pct=100 * unsafe_any_true / n_ep,
                false_exclusion_pct=100 * false_excl / n_ep, empty_set_pct=100 * empty / n_ep,
                **{f"unsafe_adm_{c}": int(v) for c, v in zip(P.PROTOCOLS, unsafe_adm_by_c)},
                max_abs_err=round(err_max, 4), max_drift=round(drift_max, 4))


def main():
    suites = {s: test_suite(s) for s in SEEDS}
    w4 = [tr for s in SEEDS for tr in suites[s] if tr["info"]["family"] == "W4"]
    benign = [tr for s in SEEDS for tr in suites[s] if tr["info"]["family"] != "W4"]
    rows = []
    for name, traces in [("W4", w4), ("W1-W3", benign)]:
        for s in NOISE_MULT:
            for r in R_MAXES:
                rng = np.random.default_rng(777)
                rows.append(dict(workload=name, **analyse(traces, s, r, rng)))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "estimation_error.csv"), index=False)
    cols = ["workload", "noise_mult", "r_max", "margin", "cond_fail_pct", "thm_cond_fail_pct", "thm_cond_fail_admitted_pct", "unsafe_admission_pct",
            "epochs_with_unsafe_protocol_pct", "false_exclusion_pct", "empty_set_pct",
            "unsafe_adm_PoW", "unsafe_adm_APoW", "unsafe_adm_PoS", "unsafe_adm_DPoS", "unsafe_adm_PBFT",
            "max_abs_err", "max_drift"]
    with open(os.path.join(OUT, "estimation_error.md"), "w") as f:
        f.write("Shield estimation-error analysis (policy-independent). Percentages are of epochs. "
                "cond_fail_pct: two-sided |err|+|drift| >= m for some protocol; thm_cond_fail_pct: Theorem 1's one-sided "
                "condition (rho_k - rho_hat_{k-1} >= m) fails for some protocol; thm_cond_fail_admitted_pct: it fails for a protocol the shield admitted; "
                "unsafe_adm_<c> counts epochs in which protocol c was admitted while its true share was >= theta.\n\n")
        f.write(df[cols].round(3).to_markdown(index=False))
    print(df[cols].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
