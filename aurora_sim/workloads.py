"""Workload and adversary traces (manuscript Sec. 3.3, Eq. (3), Table 4)."""
import numpy as np
from . import params as P


def _ar1_lognormal(rng, K, sigma, phi=0.7):
    z = np.zeros(K)
    e = rng.normal(0, sigma * np.sqrt(1 - phi ** 2), K)
    for k in range(1, K):
        z[k] = phi * z[k - 1] + e[k]
    return np.exp(z - sigma ** 2 / 2)


def _diurnal(rng, K, base_users, a):
    """Eq. (3) without the burst term: lambda_bar (1 + a sin(.)), peak at 15:00."""
    k = np.arange(K)
    return base_users * P.TX_PER_USER_S * (1 + a * np.cos(2 * np.pi * (k / P.EPOCHS_PER_DAY - 15 / 24)))


def _burst(rng, K, peak_users, start):
    """Exhibition flash crowd B_k: linear ramp, plateau, exponential decay."""
    ramp = rng.integers(6, 19)        # 30-90 min
    plateau = rng.integers(24, 49)    # 2-4 h
    tau = 12.0                        # 1 h decay constant
    B = np.zeros(K)
    peak = peak_users * P.TX_PER_USER_S
    for k in range(start, K):
        t = k - start
        if t < ramp:
            B[k] = peak * (t + 1) / ramp
        elif t < ramp + plateau:
            B[k] = peak
        else:
            B[k] = peak * np.exp(-(t - ramp - plateau) / tau)
    return B


def make_trace(family, rng, K=P.HORIZON, **kw):
    """Return a dict of exogenous per-epoch arrays for one episode.

    family: 'W1' steady (kw: users), 'W2' diurnal (kw: a), 'W3' exhibition burst,
            'W4' adversarial (kw: attack in {stake, crash, poison, oscillation, combined}),
            'W5' trace replay (kw: rate = array of tx/s)
    """
    info = {"family": family}
    if family == "W1":
        users = kw.get("users", rng.choice([10, 50, 100, 200, 500, 1000, 2000, 5000, 8000, 10000]))
        lam = np.full(K, users * P.TX_PER_USER_S); info["users"] = users
    elif family == "W2":
        a = kw.get("a", rng.choice([0.3, 0.6, 0.9]))
        lam = _diurnal(rng, K, rng.uniform(1000, 3000), a); info["a"] = a
    elif family == "W3":
        lam = _diurnal(rng, K, rng.uniform(1000, 2000), 0.6)
        n_b = kw.get("n_bursts", rng.integers(1, 3))
        starts = np.sort(rng.choice(np.arange(24, K - 96), size=n_b, replace=False))
        for s in starts:
            lam = lam + _burst(rng, K, rng.uniform(7000, 9000), int(s))
        info["burst_starts"] = starts.tolist()
    elif family == "W4":
        lam = _diurnal(rng, K, rng.uniform(1000, 3000), 0.6)
    elif family == "W5":
        lam = np.asarray(kw["rate"], dtype=float)[:K]
        K = len(lam)
    else:
        raise ValueError(family)

    lam = np.maximum(lam * _ar1_lognormal(rng, K, P.RATE_NOISE), 0.01)

    # adversary / validator state (benign defaults)
    a_pow = np.full(K, P.BASE_ADV_SHARE)
    a_stake = np.full(K, P.BASE_ADV_SHARE)
    a_seat = np.full(K, P.BASE_ADV_SHARE)
    online = np.ones(K)
    poison_q = np.zeros(K)
    if family == "W4":
        attack = kw.get("attack", rng.choice(["stake", "crash", "poison", "oscillation", "combined"]))
        info["attack"] = attack
        s = int(rng.integers(48, K // 2)); dur = int(rng.integers(72, 145))   # 6-12 h
        e = min(K, s + dur)
        if attack in ("stake", "combined"):
            peak = rng.uniform(0.30, 0.45)
            ramp = np.linspace(P.BASE_ADV_SHARE, peak, 48)
            seg = np.r_[ramp, np.full(max(0, e - s - 96), peak), ramp[::-1]][: e - s]
            a_stake[s:s + len(seg)] = seg
        if attack in ("crash", "combined"):
            cs = s + (dur // 3 if attack == "combined" else 0)
            ce = min(K, cs + int(rng.integers(36, 97)))        # 3-8 h
            online[cs:ce] = rng.uniform(0.55, 0.75)
        if attack == "poison":
            poison_q[s:e] = rng.uniform(0.25, 0.45)            # < 1/2 of reporters
        if attack == "oscillation":
            # adversary toggles load across VERAONET's 1,000-user threshold every 2 epochs
            hi, lo = 1300 * P.TX_PER_USER_S, 750 * P.TX_PER_USER_S
            sq = np.where((np.arange(e - s) // 2) % 2 == 0, hi, lo)
            lam[s:e] = sq * _ar1_lognormal(rng, e - s, 0.05)
        info["attack_window"] = (s, e)

    A = rng.poisson(lam * P.EPOCH_S).astype(float)

    # L1 gas price, lognormal AR(1)
    p1 = P.L1_GAS_PRICE_MEAN * _ar1_lognormal(rng, K, P.L1_GAS_PRICE_SIGMA, phi=0.9)

    # telemetry: each of n nodes reports the rate; poisoned reporters report x5; median aggregation
    n = P.N_VALIDATORS
    rep = (A / P.EPOCH_S)[:, None] * (1 + rng.normal(0, P.REPORT_NOISE, (K, n)))
    n_bad = np.floor(poison_q * n).astype(int)
    for k in np.nonzero(n_bad)[0]:
        rep[k, : n_bad[k]] *= 5.0
    lam_obs = np.maximum(np.median(rep, axis=1), 0.0)

    # adversarial share of each protocol's resource, including crashed honest nodes
    a_dpos = np.minimum(1.0, P.DPOS_CONCENTRATION * a_stake)
    off = 1.0 - online
    rho = np.empty((K, P.NP))
    eff_pow = a_pow / (a_pow + (1 - a_pow) * online)       # share of *online* hash power
    rho[:, P.POW] = eff_pow
    rho[:, P.APOW] = eff_pow
    rho[:, P.POS] = a_stake + (1 - a_stake) * off          # crashed honest stake cannot vote
    rho[:, P.DPOS] = a_dpos + (1 - a_dpos) * off
    rho[:, P.PBFT] = a_seat + (1 - a_seat) * off
    rho_hat = np.clip(rho + rng.normal(0, 1, (K, P.NP)) * P.EST_NOISE, 0, 1)

    return dict(lam=lam, A=A, p1=p1, online=online, rho=rho, rho_hat=rho_hat,
                lam_obs=lam_obs, K=K, info=info)


def test_suite(seed):
    """Fixed evaluation traces for one seed (identical for every method -> paired tests)."""
    rng = np.random.default_rng(10_000 + seed)
    suite = []
    for u in [10, 100, 500, 1000, 2000, 5000, 8000, 10000]:
        suite.append(make_trace("W1", rng, users=u))
    for a in [0.3, 0.6, 0.9]:
        suite.append(make_trace("W2", rng, a=a))
    for _ in range(5):
        suite.append(make_trace("W3", rng))
    for att in ["stake", "crash", "poison", "oscillation", "combined"]:
        suite.append(make_trace("W4", rng, attack=att))
    return suite


def training_trace(rng):
    fam = rng.choice(["W1", "W2", "W3", "W4"])
    return make_trace(fam, rng)
