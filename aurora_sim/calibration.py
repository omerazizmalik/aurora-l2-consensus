"""Calibration of protocol parameters against the VERAONET Geth measurements.

Source: O. Aziz et al., "VERAONET", npj Heritage Science 14:290 (2026),
doi:10.1038/s40494-026-02366-1, Fig. 5 (Geth network, 50-10,000 users) and
the accompanying text (p. 9-10).

Points marked TEXT are quoted numbers from the paper's text. All other points
were read by eye from the published Fig. 5 curves (digitized, approx. +/-10%).
The raw measurement logs are not available (author, 2026-12-14), so these points are final;
the resulting fit error (latency MAPE 12-22%) is reported as a limitation.

Latency model used for the fit (batch-drain interpretation of the benchmark,
in which N users each submit one transaction concurrently):
    L_c(N) = d_c + N / (2 mu_c)
which is Eq. (4) of the manuscript with the queue replaced by the fluid
backlog of N transactions served at capacity mu_c. d_c is the finality delay
and mu_c the service capacity (tx/s), both reused in the simulator.

Gas model for the fit: g_c(N) = a_c + b_c ln N (execution fee per tx rising
with demand, as in Fig. 5a).
"""
import numpy as np

USERS = np.array([100, 500, 1000, 5000, 10000], dtype=float)

# Fig. 5b, average transaction latency (s)
LATENCY_S = {
    "PoW":  [15.95, 32.0, 47.0, 94.0, 126.57],   # 100 and 10,000 users: TEXT
    "APoW": [7.0, 17.0, 34.0, 77.0, 110.0],
    "PoS":  [4.0, 6.5, 10.0, 15.0, 20.0],
    "DPoS": [2.0, 3.0, 4.0, 6.0, 11.0],
}
# Fig. 5a, average gas usage per transaction (gwei)
GAS_GWEI = {
    "PoW":  [30001.0, 35000.0, 40000.0, 45000.0, 50027.0],  # ends: TEXT
    "APoW": [26500.0, 29000.0, 34000.0, 40000.0, 47000.0],  # ends: TEXT
    "PoS":  [2000.0, 2500.0, 3000.0, 4000.0, 5000.0],       # ends: TEXT range
    "DPoS": [5000.0, 6000.0, 7500.0, 9500.0, 12000.0],      # ends: TEXT range
}
# Energy per transaction (J/tx), VERAONET p. 9 text: PoW approx. 180-220 J/tx,
# APoW 30% lower, PoS and DPoS 15-25 J/tx. Midpoints are used.
ENERGY_J_PER_TX = {"PoW": 200.0, "APoW": 140.0, "PoS": 20.0, "DPoS": 20.0}


def fit_latency(name):
    y = np.asarray(LATENCY_S[name])
    X = np.c_[np.ones_like(USERS), USERS]
    # relative-error (1/y weighted) least squares, so the low-load points,
    # where the finality delay dominates, are fitted as well as the high-load ones
    W = 1.0 / y
    (d, slope), *_ = np.linalg.lstsq(X * W[:, None], y * W, rcond=None)
    d = max(d, 0.5)
    mu = 1.0 / (2.0 * slope)
    pred = d + USERS / (2 * mu)
    return d, mu, pred


def fit_gas(name):
    y = np.asarray(GAS_GWEI[name])
    X = np.c_[np.ones_like(USERS), np.log(USERS)]
    (a, b), *_ = np.linalg.lstsq(X, y, rcond=None)
    return a, b, a + b * np.log(USERS)


def calibration_table():
    rows = []
    for c in LATENCY_S:
        d, mu, lp = fit_latency(c)
        a, b, gp = fit_gas(c)
        ly, gy = np.asarray(LATENCY_S[c]), np.asarray(GAS_GWEI[c])
        rows.append(dict(protocol=c, d_fin_s=d, mu_tx_per_s=mu,
                         latency_MAPE_pct=100 * np.mean(np.abs(lp - ly) / ly),
                         latency_R2=1 - np.sum((lp - ly) ** 2) / np.sum((ly - ly.mean()) ** 2),
                         gas_a=a, gas_b=b,
                         gas_MAPE_pct=100 * np.mean(np.abs(gp - gy) / gy),
                         gas_R2=1 - np.sum((gp - gy) ** 2) / np.sum((gy - gy.mean()) ** 2)))
    return rows


if __name__ == "__main__":
    import pandas as pd
    print(pd.DataFrame(calibration_table()).round(3).to_string())
