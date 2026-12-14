"""Epoch-level Layer-2 committee simulator (manuscript Sec. 3.4-3.6, Eqs. (4)-(10)).

Arrivals are Poisson per epoch; service is a fluid queue whose backlog carries
across epochs (the explicit-backlog case of Eq. (4) when utilization >= 1).
All five protocols are evaluated with the same exogenous trace, so methods are
compared on identical conditions.
"""
import numpy as np
from . import params as P


def _lognorm(x, lo, hi):
    return np.clip((np.log(np.maximum(x, lo)) - np.log(lo)) / (np.log(hi) - np.log(lo)), 0.0, 1.0)


def risk(rho_eff, theta=P.THETA, tau=P.TAU_RISK):
    """Eq. (7): logistic security risk."""
    return 1.0 / (1.0 + np.exp(-(rho_eff - theta) / tau))


def downtime(c_old, c_new):
    """Handover downtime D_{c,c'}: drain + L1 checkpoint inclusion + start-up (Sec. 4.5)."""
    return np.where(c_old == c_new, 0.0, P.D_FIN[c_old] + P.L1_BLOCK_S + P.STARTUP_S[c_new])


def switch_cost(c_old, c_new, p1, scale=1.0):
    """Eq. (8)."""
    k0, k1, k2 = P.KAPPA
    D = downtime(c_old, c_new)
    return np.where(c_old == c_new, 0.0,
                    scale * (k0 + k1 * D / P.EPOCH_S + k2 * p1 * P.G_CKPT / P.CKPT_REF_GWEI))


def epoch_metrics(c, A, b_prev, online, rho_true, rho_hat, p1, D):
    """Metrics of running protocol(s) c for one epoch. c may be an int array (vectorized)."""
    c = np.asarray(c)
    dt = P.EPOCH_S
    eff_t = dt - D
    rho_c = rho_true[c]
    live = ~(P.BFT_STYLE[c] & (rho_c >= P.THETA[c]))          # BFT liveness needs < 1/3 faulty
    mu = P.MU[c] * online * live
    cap = mu * eff_t
    demand = b_prev + A
    served = np.minimum(demand, cap)
    b = demand - served
    with np.errstate(divide="ignore", invalid="ignore"):
        util = np.where(mu > 0, np.minimum(A / np.maximum(cap, 1e-9), 0.98), 0.98)
        q = np.where(mu > 0, util / (2 * mu * (1 - util)), 0.0)                      # Eq. (4) queue term
        bw = np.where(mu > 0, 0.5 * (b_prev + b) / mu, 0.0)                           # backlog wait
        bmax = np.where(mu > 0, np.maximum(b_prev, b) / mu, 0.0)
    dtw = D * D / (2 * dt)                                                            # handover wait
    L = np.where(mu > 0, P.D_FIN[c] + q + bw + dtw, P.LAT_CAP)
    L95 = np.where(mu > 0, P.D_FIN[c] + 3 * q + bmax + D, P.LAT_CAP)
    L, L95 = np.minimum(L, P.LAT_CAP), np.minimum(L95, P.LAT_CAP)
    TP = served / dt
    users = np.maximum(A / dt / P.TX_PER_USER_S, 10.0)
    g_exec = np.maximum(P.GAS_A[c] + P.GAS_B[c] * np.log(users), P.GAS_MIN)
    G = g_exec + p1 * P.G_ANCHOR / np.maximum(1.0, served)                          # Eq. (5)
    E = P.P_TOTAL_W[c] * online * dt / np.maximum(1.0, served)                       # Eq. (6)
    R_true = risk(rho_c, P.THETA[c])
    R_hat = risk(rho_hat[c], P.THETA[c])
    short = np.where(demand > 0, 1.0 - served / np.maximum(demand, 1e-9), 0.0)
    return dict(L=L, L95=L95, TP=TP, G=G, E=E, R=R_true, R_hat=R_hat, short=short,
                served=served, b=b, live=live)


def cost_vector(m, use_hat=True):
    """Eq. (9): normalized cost vector f = (L, G, E, R, 1-TP)."""
    return np.stack([_lognorm(m["L"], *P.L_BOUNDS), _lognorm(m["G"], *P.G_BOUNDS),
                     _lognorm(m["E"], *P.E_BOUNDS), m["R_hat"] if use_hat else m["R"],
                     m["short"]], axis=-1)


SLO_L_HAT = float(_lognorm(P.SLO_LATENCY_S, *P.L_BOUNDS))


def constraint_terms(m):
    """g_{i,k} in Eq. (15): latency SLO and throughput SLO (normalized)."""
    return np.stack([_lognorm(m["L"], *P.L_BOUNDS) - SLO_L_HAT, m["short"] - P.SLO_SHORTFALL], axis=-1)


class L2Env:
    """One episode over a pre-generated trace. step(c) runs protocol c for one epoch."""
    OBS_DIM = 24
    H = 6

    def __init__(self, cfg, forecaster=None):
        self.cfg = cfg
        self.forecaster = forecaster

    def reset(self, trace, c0=P.POS):
        self.t = trace
        self.K = trace["K"]
        self.k = 0
        self.c = c0
        self.k_last = -10 ** 6
        self.b = 0.0
        self.lastL, self.lastL95 = P.D_FIN[c0], P.D_FIN[c0]
        if self.forecaster is not None:
            self.fc = self.forecaster.forecast_trace(trace["lam_obs"])   # (K, H), causal
        else:
            self.fc = np.repeat(trace["lam_obs"][:, None], self.H, axis=1)
        return self.obs()

    def obs(self):
        t, k = self.t, max(self.k - 1, 0)        # telemetry of the epoch just finished
        lam = t["lam_obs"][k] if self.k > 0 else t["lam_obs"][0]
        f = self.fc[k]
        nl = np.log1p(200.0)
        onehot = np.zeros(P.NP); onehot[self.c] = 1
        return np.concatenate([
            [np.log1p(lam) / nl], np.log1p(f) / nl,
            [np.log1p(self.b) / np.log1p(1e6), _lognorm(self.lastL, *P.L_BOUNDS),
             _lognorm(self.lastL95, *P.L_BOUNDS), t["p1"][k] / 50.0, 1.0, t["online"][k]],
            t["rho_hat"][k], onehot, [min(self.k - self.k_last, 24) / 24.0]]).astype(np.float32)

    def shield_state(self):
        k = max(self.k - 1, 0)
        return dict(rho_hat=self.t["rho_hat"][k], c=self.c, since=self.k - self.k_last)

    def step(self, c_new):
        t, k, cfg = self.t, self.k, self.cfg
        if k == 0:
            self.c = c_new          # the initial protocol is a deployment choice, not a switch
        D = float(downtime(self.c, c_new))
        m = epoch_metrics(c_new, t["A"][k], self.b, t["online"][k], t["rho"][k], t["rho_hat"][k], t["p1"][k], D)
        m = {key: float(v) for key, v in m.items()}
        f = cost_vector(m)
        csw = float(switch_cost(self.c, c_new, t["p1"][k], cfg.switch_scale))
        J = float(cfg.w @ f) + cfg.w_switch * csw
        f_true = cost_vector(m, use_hat=False)
        J_true = float(cfg.w @ f_true) + P.W_SWITCH * float(switch_cost(self.c, c_new, t["p1"][k], cfg.switch_scale))
        g = constraint_terms(m)
        switched = c_new != self.c
        if switched:
            self.k_last = k
        self.c = c_new
        self.b = m["b"]
        self.lastL, self.lastL95 = m["L"], m["L95"]
        self.k += 1
        info = dict(m, J=J, J_eval=J_true, csw=csw, D=D, switched=switched, g=g, A=t["A"][k],
                    viol=(m["L"] > P.SLO_LATENCY_S) or (m["short"] > P.SLO_SHORTFALL), c=c_new)
        return self.obs(), J, g, self.k >= self.K, info
