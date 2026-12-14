"""AURORA agents: shield (Algorithm 2), Lagrangian Double DQN (Algorithm 1, Eqs. (15)-(17)),
and a masked PPO learner for the ablation (Sec. 4.3, 6.4)."""
import time
import numpy as np
import torch
import torch.nn as nn
from . import params as P
from .env import L2Env, risk


def shield(rho_hat, c, since, cfg, enabled=True):
    """Algorithm 2. Returns a boolean mask over protocols."""
    if not enabled:
        return cfg.catalog.copy()
    safe = (risk(rho_hat, P.THETA) <= cfg.r_max) & cfg.catalog
    if safe[c] and since < cfg.dwell:
        m = np.zeros(P.NP, bool); m[c] = True; return m          # dwell
    if not safe.any():
        m = np.zeros(P.NP, bool); m[P.FALLBACK] = True; return m  # emergency fallback
    return safe


def mlp(i, o, h=128):
    return nn.Sequential(nn.Linear(i, h), nn.ReLU(), nn.Linear(h, h), nn.ReLU(), nn.Linear(h, o))


HP = dict(                      # manuscript Table 6 (values used here)
    gamma=0.99, lr=1e-4, buffer=100_000, batch=64, target_every=1000,
    eps_start=1.0, eps_end=0.05, eps_frac=0.5, warmup=2000, episodes=250,
    eta_mu=0.05, ppo_lr=3e-4, ppo_epochs=4, ppo_clip=0.2, gae=0.95, ent=0.01)


class AuroraPolicy:
    """Deployed (frozen) policy: Q-network or PPO actor + shield."""
    name = "AURORA"
    def __init__(self, net, cfg, use_shield=True, kind="dqn"):
        self.net, self.cfg, self.use_shield, self.kind = net, cfg, use_shield, kind
        self.decision_times = []
    def reset(self, env): pass
    @torch.no_grad()
    def act(self, env):
        t0 = time.perf_counter()
        s = env.shield_state()
        mask = shield(s["rho_hat"], s["c"], s["since"], self.cfg, self.use_shield)
        q = self.net(torch.from_numpy(env.obs())).numpy()
        a = int(np.argmax(np.where(mask, q, -np.inf)))
        self.decision_times.append(time.perf_counter() - t0)
        return a


def _validation_traces(seed):
    from .workloads import make_trace
    rng = np.random.default_rng(50_000 + seed)
    return [make_trace("W2", rng, a=0.6), make_trace("W3", rng),
            make_trace("W4", rng, attack="stake"), make_trace("W4", rng, attack="crash")]


def _evaluate(policy, cfg, forecaster, traces):
    rets, viols = [], []
    for tr in traces:
        env = L2Env(cfg, forecaster); env.reset(tr); policy.reset(env)
        R = V = 0.0
        while True:
            _, _, _, done, info = env.step(policy.act(env))
            R -= info["J_eval"]; V += info["viol"]
            if done: break
        rets.append(R); viols.append(V / env.K)
    return float(np.mean(rets)), float(np.mean(viols))


def train_dqn(cfg, seed, forecaster=None, use_shield=True, episodes=None, log_every=10):
    """Algorithm 1: Lagrangian Double DQN with shielded action masking."""
    from .workloads import training_trace
    hp = HP; episodes = episodes or hp["episodes"]
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    q, qt = mlp(L2Env.OBS_DIM, P.NP), mlp(L2Env.OBS_DIM, P.NP)
    qt.load_state_dict(q.state_dict())
    opt = torch.optim.Adam(q.parameters(), lr=hp["lr"])
    N = hp["buffer"]; D = L2Env.OBS_DIM
    S = np.zeros((N, D), np.float32); S2 = np.zeros((N, D), np.float32)
    Aa = np.zeros(N, np.int64); Rr = np.zeros(N, np.float32); M2 = np.zeros((N, P.NP), bool)
    ptr = size = 0
    mu = np.zeros(2)
    total = episodes * P.HORIZON; step = 0
    env = L2Env(cfg, forecaster)
    val = _validation_traces(seed)
    log = []
    for ep in range(episodes):
        tr = training_trace(rng)
        o = env.reset(tr, c0=int(rng.integers(P.NP)))
        sst = env.shield_state(); mask = shield(sst["rho_hat"], sst["c"], sst["since"], cfg, use_shield)
        gsum = np.zeros(2); Jsum = 0.0
        while True:
            eps = max(hp["eps_end"], hp["eps_start"] - (hp["eps_start"] - hp["eps_end"]) * step / (hp["eps_frac"] * total))
            if rng.random() < eps:
                a = int(rng.choice(np.flatnonzero(mask)))
            else:
                with torch.no_grad():
                    qa = q(torch.from_numpy(o)).numpy()
                a = int(np.argmax(np.where(mask, qa, -np.inf)))
            o2, J, g, done, info = env.step(a)
            r = -J - float(mu @ g)                                  # Eq. (15)
            sst = env.shield_state(); mask2 = shield(sst["rho_hat"], sst["c"], sst["since"], cfg, use_shield)
            S[ptr], Aa[ptr], Rr[ptr], S2[ptr], M2[ptr] = o, a, r, o2, mask2
            ptr = (ptr + 1) % N; size = min(size + 1, N)
            gsum += g; Jsum += J; step += 1
            if size >= hp["warmup"]:
                idx = rng.integers(0, size, hp["batch"])
                s_b, a_b, r_b = torch.from_numpy(S[idx]), torch.from_numpy(Aa[idx]), torch.from_numpy(Rr[idx])
                s2_b, m2_b = torch.from_numpy(S2[idx]), torch.from_numpy(M2[idx])
                with torch.no_grad():                               # Eq. (17), masked Double DQN target
                    a2 = q(s2_b).masked_fill(~m2_b, -1e9).argmax(1, keepdim=True)
                    y = r_b + hp["gamma"] * qt(s2_b).gather(1, a2).squeeze(1)   # time-limit truncation: bootstrap
                qa_b = q(s_b).gather(1, a_b[:, None]).squeeze(1)
                loss = nn.functional.smooth_l1_loss(qa_b, y)
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(q.parameters(), 10.0); opt.step()
                if step % hp["target_every"] == 0:
                    qt.load_state_dict(q.state_dict())
            o, mask = o2, mask2
            if done: break
        mu = np.maximum(0.0, mu + hp["eta_mu"] * gsum / env.K)       # Eq. (16)
        if (ep + 1) % log_every == 0 or ep == 0:
            ret, viol = _evaluate(AuroraPolicy(q, cfg, use_shield), cfg, forecaster, val)
            log.append(dict(episode=ep + 1, steps=step, val_return=ret, val_viol=viol,
                            train_J=Jsum, mu_L=mu[0], mu_TP=mu[1], eps=eps))
    return q, log


class _AC(nn.Module):
    def __init__(self):
        super().__init__()
        self.pi = mlp(L2Env.OBS_DIM, P.NP); self.v = mlp(L2Env.OBS_DIM, 1)
    def forward(self, x):            # used by AuroraPolicy for greedy action
        return self.pi(x)


def train_ppo(cfg, seed, forecaster=None, use_shield=True, episodes=None, log_every=10):
    """PPO (clipped) with shield-masked logits and the same Lagrangian reward."""
    from .workloads import training_trace
    hp = HP; episodes = episodes or hp["episodes"]
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    ac = _AC(); opt = torch.optim.Adam(ac.parameters(), lr=hp["ppo_lr"])
    mu = np.zeros(2); env = L2Env(cfg, forecaster); val = _validation_traces(seed); log = []
    step = 0
    for ep in range(episodes):
        tr = training_trace(rng)
        o = env.reset(tr, c0=int(rng.integers(P.NP)))
        obs, acts, logps, rews, vals, masks = [], [], [], [], [], []
        gsum = np.zeros(2); Jsum = 0.0
        while True:
            sst = env.shield_state(); mask = shield(sst["rho_hat"], sst["c"], sst["since"], cfg, use_shield)
            with torch.no_grad():
                x = torch.from_numpy(o)
                logits = ac.pi(x).masked_fill(~torch.from_numpy(mask), -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample(); v = ac.v(x).item()
            o2, J, g, done, info = env.step(int(a))
            obs.append(o); acts.append(int(a)); logps.append(float(dist.log_prob(a))); masks.append(mask)
            rews.append(-J - float(mu @ g)); vals.append(v)
            gsum += g; Jsum += J; step += 1; o = o2
            if done: break
        with torch.no_grad():
            last_v = ac.v(torch.from_numpy(o)).item()
        adv = np.zeros(len(rews)); gae = 0.0
        for t in range(len(rews) - 1, -1, -1):
            nv = vals[t + 1] if t + 1 < len(rews) else last_v
            delta = rews[t] + hp["gamma"] * nv - vals[t]
            gae = delta + hp["gamma"] * hp["gae"] * gae; adv[t] = gae
        ret = adv + np.array(vals)
        O = torch.tensor(np.array(obs)); Acts = torch.tensor(acts); LP = torch.tensor(logps, dtype=torch.float32)
        Adv = torch.tensor((adv - adv.mean()) / (adv.std() + 1e-8), dtype=torch.float32)
        Ret = torch.tensor(ret, dtype=torch.float32); Mk = torch.tensor(np.array(masks))
        n = len(O)
        for _ in range(hp["ppo_epochs"]):
            perm = torch.randperm(n)
            for i in range(0, n, 64):
                b = perm[i:i + 64]
                logits = ac.pi(O[b]).masked_fill(~Mk[b], -1e9)
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(Acts[b]) - LP[b])
                pl = -torch.min(ratio * Adv[b], torch.clamp(ratio, 1 - hp["ppo_clip"], 1 + hp["ppo_clip"]) * Adv[b]).mean()
                vl = nn.functional.mse_loss(ac.v(O[b]).squeeze(1), Ret[b])
                loss = pl + 0.5 * vl - hp["ent"] * dist.entropy().mean()
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(ac.parameters(), 0.5); opt.step()
        mu = np.maximum(0.0, mu + hp["eta_mu"] * gsum / env.K)
        if (ep + 1) % log_every == 0 or ep == 0:
            r_, v_ = _evaluate(AuroraPolicy(ac, cfg, use_shield, "ppo"), cfg, forecaster, val)
            log.append(dict(episode=ep + 1, steps=step, val_return=r_, val_viol=v_, train_J=Jsum, mu_L=mu[0], mu_TP=mu[1], eps=0))
    return ac, log
