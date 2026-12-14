"""Workload forecaster (manuscript Sec. 4.1): GRU over a window of W epochs predicting
the next h arrival rates. Holt's linear exponential smoothing is the fallback."""
import numpy as np
import torch
import torch.nn as nn

W, H = 24, 6
NORM = np.log1p(200.0)


class _GRU(nn.Module):
    def __init__(self, hidden=32):
        super().__init__()
        self.gru = nn.GRU(1, hidden, batch_first=True)
        self.out = nn.Linear(hidden, H)
    def forward(self, x):
        _, h = self.gru(x)
        return x[:, -1, :] + self.out(h[-1])       # residual over persistence


def _windows(lam_obs):
    z = np.log1p(lam_obs) / NORM
    zp = np.r_[np.full(W - 1, z[0]), z]
    idx = np.arange(len(z))[:, None] + np.arange(W)[None, :]
    return zp[idx].astype(np.float32), z


class GRUForecaster:
    def __init__(self, seed=0, hidden=32):
        torch.manual_seed(seed)
        self.net = _GRU(hidden)

    def fit(self, traces, epochs=4, lr=3e-3):
        X, Y = [], []
        for tr in traces:
            x, z = _windows(tr["lam_obs"])
            K = len(z)
            zt = np.r_[z, np.full(H, z[-1])]
            y = np.stack([zt[k + 1:k + 1 + H] for k in range(K)])
            X.append(x[: K - H]); Y.append(y[: K - H])
        X = torch.tensor(np.concatenate(X))[..., None]; Y = torch.tensor(np.concatenate(Y), dtype=torch.float32)
        opt = torch.optim.Adam(self.net.parameters(), lr=lr)
        n = len(X)
        for _ in range(epochs):
            perm = torch.randperm(n)
            for i in range(0, n, 512):
                b = perm[i:i + 512]
                loss = nn.functional.mse_loss(self.net(X[b]), Y[b])
                opt.zero_grad(); loss.backward(); opt.step()
        self.train_mse = float(loss.detach())
        return self

    @torch.no_grad()
    def forecast_trace(self, lam_obs):
        x, _ = _windows(lam_obs)
        z = self.net(torch.tensor(x)[..., None]).numpy()
        return np.expm1(np.clip(z, 0, 2) * NORM)


class HoltForecaster:
    """Holt's linear exponential smoothing (fallback)."""
    def __init__(self, alpha=0.5, beta=0.2): self.a, self.b = alpha, beta
    def forecast_trace(self, lam_obs):
        z = np.log1p(lam_obs); l, t = z[0], 0.0; out = np.empty((len(z), H))
        for k, v in enumerate(z):
            l_new = self.a * v + (1 - self.a) * (l + t); t = self.b * (l_new - l) + (1 - self.b) * t; l = l_new
            out[k] = np.expm1(l + t * np.arange(1, H + 1))
        return np.maximum(out, 0)
