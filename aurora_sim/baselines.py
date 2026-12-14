"""Baselines (manuscript Sec. 6.4): static, VERAONET-Rule, VERAONET-Hyst, Greedy, hindsight Oracle."""
import numpy as np
from . import params as P
from .env import epoch_metrics, cost_vector, switch_cost, downtime, L2Env, risk

VERAONET_THRESHOLDS = (200, 1000, 5000)   # users; [V] Algorithm 1, p.9


def veraonet_choice(users):
    """[V] Algorithm 1: L<200 (and E not critical) -> PoW; 200<=L<1000 -> APoW;
    1000<=L<5000 and tp>500 -> PoS; else DPoS. 'E is not critical' is always true here
    (no energy budget is modelled) and the 'tp>500' clause is read as tx per minute,
    which holds whenever L>=1000 users at 0.01 tx/s/user (600 tx/min)."""
    t1, t2, t3 = VERAONET_THRESHOLDS
    if users < t1: return P.POW
    if users < t2: return P.APOW
    if users < t3: return P.POS
    return P.DPOS


class Static:
    def __init__(self, c): self.c, self.name = c, P.PROTOCOLS[c]
    def reset(self, env): pass
    def act(self, env): return self.c


class VeraonetRule:
    name = "VERAONET-Rule"
    def reset(self, env): pass
    def act(self, env):
        k = max(env.k - 1, 0)
        return veraonet_choice(env.t["lam_obs"][k] / P.TX_PER_USER_S)


class VeraonetHyst:
    """VERAONET thresholds with a relative hysteresis band h and a minimum dwell T."""
    name = "VERAONET-Hyst"
    def __init__(self, h=0.2, dwell=3): self.h, self.dwell = h, dwell
    def reset(self, env): self.level = None; self.since = 10 ** 6
    def act(self, env):
        k = max(env.k - 1, 0)
        u = env.t["lam_obs"][k] / P.TX_PER_USER_S
        thr = VERAONET_THRESHOLDS
        if self.level is None:
            self.level = int(np.searchsorted(thr, u, side="right"))
        self.since += 1
        if self.since >= self.dwell:
            new = self.level
            while new < 3 and u >= thr[new] * (1 + self.h): new += 1
            while new > 0 and u < thr[new - 1] * (1 - self.h): new -= 1
            if new != self.level:
                self.level, self.since = new, 0
        return [P.POW, P.APOW, P.POS, P.DPOS][self.level]


class Greedy:
    """Myopic: minimizes the model-predicted current-epoch cost, ignoring switching cost.
    Uses only observable telemetry; protocols above R_max (estimated) are excluded."""
    name = "Greedy"
    def __init__(self, cfg): self.cfg = cfg
    def reset(self, env): pass
    def act(self, env):
        t, k = env.t, max(env.k - 1, 0)
        cs = np.arange(P.NP)
        A_hat = t["lam_obs"][k] * P.EPOCH_S
        # observable proxy of the true state: estimates for rho, measured online fraction
        m = epoch_metrics(cs, A_hat, env.b, t["online"][k], t["rho_hat"][k], t["rho_hat"][k], t["p1"][k], np.zeros(P.NP))
        J = cost_vector(m) @ self.cfg.w
        J = np.where(self.cfg.catalog, J, np.inf)
        safe = (risk(t["rho_hat"][k], P.THETA) <= self.cfg.r_max) & self.cfg.catalog
        if safe.any(): J = np.where(safe, J, np.inf)
        return int(np.argmin(J))


def oracle_schedule(trace, cfg, c0=P.POS):
    """Hindsight DP over (protocol, epochs-since-switch) with the true arrivals, true risk and
    the switching cost, respecting the dwell time and the risk bound (Sec. 6.4).
    Per-epoch costs assume no backlog carried in; the schedule is then replayed in the
    simulator, so the reported oracle numbers include the real backlog dynamics."""
    K, T = trace["K"], cfg.dwell
    cs = np.arange(P.NP)
    C_old, C_new = np.meshgrid(cs, cs, indexing="ij")
    INF = 1e18
    # cost[k, c_old, c_new]
    cost = np.empty((K, P.NP, P.NP))
    unsafe = np.empty((K, P.NP), bool)
    for k in range(K):
        D = downtime(C_old, C_new)
        m = epoch_metrics(C_new, trace["A"][k], 0.0, trace["online"][k], trace["rho"][k], trace["rho"][k], trace["p1"][k], D)
        f = cost_vector(m, use_hat=False)
        cost[k] = f @ cfg.w + cfg.w_switch * switch_cost(C_old, C_new, trace["p1"][k], cfg.switch_scale)
        unsafe[k] = (risk(trace["rho"][k], P.THETA) > cfg.r_max) | ~cfg.catalog
    nd = T + 1
    V = np.full((K + 1, P.NP, nd), 0.0)
    choice = np.zeros((K, P.NP, nd), int)
    for k in range(K - 1, -1, -1):
        all_unsafe = unsafe[k].all()
        for c in cs:
            for d in range(nd):
                best, arg = INF, c
                for c2 in cs:
                    if c2 != c and d < T and not unsafe[k, c]:
                        continue          # dwell, unless the current protocol is unsafe
                    if not cfg.catalog[c2]:
                        continue
                    if unsafe[k, c2] and not (all_unsafe and c2 == P.FALLBACK):
                        continue
                    d2 = 1 if c2 != c else min(d + 1, T)
                    v = cost[k, c, c2] + V[k + 1, c2, d2]
                    if v < best: best, arg = v, c2
                V[k, c, d], choice[k, c, d] = best, arg
    sched, c, d = [], c0, T
    for k in range(K):
        c2 = choice[k, c, d]
        d = 1 if c2 != c else min(d + 1, T)
        sched.append(c2); c = c2
    return np.array(sched)


class Oracle:
    name = "Oracle"
    def __init__(self, cfg): self.cfg = cfg
    def reset(self, env): self.s = oracle_schedule(env.t, self.cfg)
    def act(self, env): return int(self.s[env.k])
