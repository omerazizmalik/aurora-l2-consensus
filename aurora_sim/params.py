"""All simulator constants, each with its source.

Tags used in comments:
  [V]  VERAONET paper (Aziz et al., npj Heritage Science 14:290, 2026), page/figure given
  [M]  AURORA paper (equation, table or section given)
  [L]  external literature (reference given)
  [A]  modelling assumption made for this simulator; flagged for the author to
       confirm or replace with testbed measurements (part 2, Geth/Ganache)
"""
from dataclasses import dataclass, field
import numpy as np
from .calibration import fit_latency, fit_gas, ENERGY_J_PER_TX

PROTOCOLS = ["PoW", "APoW", "PoS", "DPoS", "PBFT"]          # [M] Eq. (1)
NP = len(PROTOCOLS)
POW, APOW, POS, DPOS, PBFT = range(NP)
BFT_STYLE = np.array([False, False, True, True, True])      # finality needs >2/3 honest-online
                                                            # [L] Casper FFG (Buterin & Griffith 2017), PBFT (Castro & Liskov 1999)

# ---------------------------------------------------------------- time
EPOCH_S = 300.0          # [A] epoch length Delta (manuscript Table 6 lists "[TBD, e.g. 60 s]");
                         #     300 s chosen so a handover (tens of s) is a fraction of an epoch
EPOCHS_PER_DAY = int(24 * 3600 / EPOCH_S)   # K_d in Eq. (3)
EPISODE_DAYS = 2
HORIZON = EPOCHS_PER_DAY * EPISODE_DAYS     # 576 epochs per episode

# ---------------------------------------------------------------- workload
TX_PER_USER_S = 0.01     # [A] one transaction per 100 s per active user; maps VERAONET's
                         #     user counts (10-10,000, [V] p.9) to arrival rates (0.1-100 tx/s)
EXHIBITION_USERS = 8000  # [V] p.6: "virtual exhibition event involving over 8000 participants"
REPORT_NOISE = 0.05      # [A] relative noise of each node's arrival-rate report
RATE_NOISE = 0.15        # [A] lognormal epoch-to-epoch fluctuation of the arrival rate

# ---------------------------------------------------------------- committee
N_VALIDATORS = 21        # [A] committee size n (21 = common DPoS delegate count, e.g. EOS);
                         #     VERAONET does not report its validator count
THETA = np.full(NP, 1 / 3)   # tolerance thresholds theta_c
# PoW/APoW: 1/3 = selfish-mining threshold for gamma=0 [L] Eyal & Sirer FC 2014 (nominal 1/2 [L] Nakamoto)
# PoS: 1/3 of stake for Casper FFG safety [L] Buterin & Griffith 2017; DPoS: 1/3 of delegates [M] Sec 3.2 [CHECK]
# PBFT: f < n/3 [L] Castro & Liskov 1999
TAU_RISK = 0.02          # [A] sharpness tau of the logistic risk, Eq. (7)
R_MAX = 0.10             # [A] hard risk bound R^max, Eq. (13)
BASE_ADV_SHARE = 0.10    # [A] adversary's share of hash power, stake and seats in benign runs
DPOS_CONCENTRATION = 1.2 # [A] delegate share = 1.2 x stake share (stake-weighted voting amplifies
                         #     concentration; [V] p.11 notes DPoS voting power may concentrate)
EST_NOISE = np.array([0.03, 0.03, 0.005, 0.005, 0.005])  # [A] std of adversarial-share estimate;
                         # hash power is inferred from blocks (noisy), stake/seats are on-chain ([M] Sec 5.3)

# ---------------------------------------------------------------- performance (calibrated)
_lat = {c: fit_latency(c)[:2] for c in ["PoW", "APoW", "PoS", "DPoS"]}
_gas = {c: fit_gas(c)[:2] for c in ["PoW", "APoW", "PoS", "DPoS"]}
D_FIN = np.array([_lat["PoW"][0], _lat["APoW"][0], _lat["PoS"][0], _lat["DPoS"][0],
                  3.0])  # PBFT: [A] 2 s block period + 3 message phases ([L] Castro & Liskov 1999);
                         # 2 s is the default QBFT/IBFT block period in Hyperledger Besu [CHECK]
MU = np.array([_lat["PoW"][1], _lat["APoW"][1], _lat["PoS"][1], _lat["DPoS"][1],
               250.0])   # PBFT capacity [A]: EVM execution bound similar to PoS/DPoS, reduced
                         # by O(n^2) messaging; to be measured on the testbed [CHECK]
GAS_A = np.array([_gas[c][0] for c in ["PoW", "APoW", "PoS", "DPoS"]] + [_gas["PoS"][0]])
GAS_B = np.array([_gas[c][1] for c in ["PoW", "APoW", "PoS", "DPoS"]] + [_gas["PoS"][1]])
# PBFT fee curve = PoS curve [A] (no mining premium; same fee market)
GAS_MIN = 100.0          # [A] floor on the fitted execution fee (gwei/tx)

TP_REF = 1000 * TX_PER_USER_S  # [A] reference throughput (1,000 users) at which VERAONET's J/tx hold
P_TOTAL_W = np.array([ENERGY_J_PER_TX[c] * TP_REF for c in ["PoW", "APoW", "PoS", "DPoS"]]
                     + [ENERGY_J_PER_TX["PoS"] * TP_REF * 1.1])
# committee power P_c * n in Eq. (6), calibrated so that E_c(TP_REF) equals the [V] p.9 J/tx;
# gives ~95 W/node for PoW and ~10 W/node for PoS with n=21. PBFT = 1.1 x PoS [A] (message overhead)

# ---------------------------------------------------------------- Layer-1 anchoring
L1_GAS_PRICE_MEAN = 10.0 # [A] gwei; Ethereum mainnet base fee level, to be replaced by a trace [CHECK]
L1_GAS_PRICE_SIGMA = 0.3 # [A] lognormal AR(1) volatility
G_ANCHOR = 250_000       # [A] L1 gas of one state-root anchoring transaction per epoch [CHECK]
G_CKPT = 250_000         # [A] L1 gas of the switch checkpoint, Eq. (8)
L1_BLOCK_S = 12.0        # [L] Ethereum post-Merge slot time (12 s)

# ---------------------------------------------------------------- switching
STARTUP_S = np.array([10.0, 10.0, 5.0, 5.0, 5.0])  # [A] start-up of the new protocol (key/committee setup)
# handover downtime D_{c,c'} = drain (d_fin of old) + one L1 slot for checkpoint inclusion + start-up of new,
# following the procedure in [M] Sec 4.5 / Algorithm 3
KAPPA = (0.05, 0.5, 0.1) # [A] kappa_0 (fixed), kappa_1 (per unit downtime/Delta), kappa_2 (per checkpoint
                         #     cost / 1e7 gwei), in normalized cost units of J_k, Eq. (8)
CKPT_REF_GWEI = 1e7
DWELL = 3                # [A] minimum dwell time T_dw (epochs) = 15 min; Table 6 "[TBD, e.g. 5]"
FALLBACK = POW           # [M] Sec 4.4 designated conservative protocol c_safe

# ---------------------------------------------------------------- normalization (Eq. 9)
# log-scale min-max; bounds cover the full range seen in calibration/benign runs [A]
L_BOUNDS = (1.0, 600.0)        # s
G_BOUNDS = (1e2, 1e6)          # gwei/tx
E_BOUNDS = (1.0, 1e5)          # J/tx
LAT_CAP = 3600.0               # s, latency assigned to an epoch with no confirmations

# ---------------------------------------------------------------- SLOs, Eq. (12)
SLO_LATENCY_S = 30.0     # [A] mean confirmation latency target for interactive museum use
SLO_SHORTFALL = 0.05     # [A] at most 5% of offered load left unserved in an epoch

PROFILES = {             # [M] Table 5 (w_L, w_G, w_E, w_R, w_TP)
    "balanced":       np.array([0.20, 0.20, 0.20, 0.20, 0.20]),
    "cost-saving":    np.array([0.15, 0.45, 0.10, 0.15, 0.15]),
    "security-first": np.array([0.15, 0.10, 0.10, 0.50, 0.15]),
    "energy-saving":  np.array([0.15, 0.10, 0.45, 0.15, 0.15]),
}
W_SWITCH = 1.0           # switching weight w_S, Eq. (10); scaled by sigma in the sensitivity study


@dataclass
class SimConfig:
    w: np.ndarray = field(default_factory=lambda: PROFILES["balanced"].copy())
    w_switch: float = W_SWITCH
    switch_scale: float = 1.0   # sigma: multiplies kappa (Fig. 8)
    dwell: int = DWELL
    r_max: float = R_MAX
    catalog: np.ndarray = field(default_factory=lambda: np.ones(NP, bool))  # protocols available
