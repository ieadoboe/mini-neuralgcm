"""Models: hybrid (physics + learned), physics-only, pure-ML (MLP, LSTM),
and persistence baseline. All operate on the same batch format from
`src.data.ColumnPairDataset`.
"""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from . import config as C
from . import physics as P
from .data import _TorchStats


def _mlp(in_dim: int, hidden: int, out_dim: int, layers: int) -> nn.Sequential:
    mods = []
    d = in_dim
    for _ in range(layers - 1):
        mods.append(nn.Linear(d, hidden))
        mods.append(nn.SiLU())
        d = hidden
    mods.append(nn.Linear(d, out_dim))
    return nn.Sequential(*mods)


def normalize_state(T: torch.Tensor, q: torch.Tensor, stats: _TorchStats):
    Tn = (T - stats.T_mean) / stats.T_std
    qn = (q - stats.q_mean) / stats.q_std
    return Tn, qn


def normalize_scalar(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    return (x - mean) / std


# --------------------------- learned parameterization -------------------------

class LearnedParam(nn.Module):
    """MLP predicting subgrid tendencies and surface fluxes.

    Inputs (normalized):
        [T(L), q(L), sp, t2m, d2m, solar, tf(4), loc_onehot(K)]
    Outputs (physical):
        conv_heating (L) : dT/dt from convection [K/s], bounded via tanh*MAX
        conv_moist   (L) : dq/dt from convection [(kg/kg)/s], bounded
        SHF          (1) : sensible heat flux [W/m^2], softplus -> ≥0
        LHF          (1) : latent heat flux [W/m^2], softplus -> ≥0
    """

    MAX_T_RATE = 1e-3   # K/s, ~ 86 K/day cap (safety)
    MAX_Q_RATE = 1e-6   # (kg/kg)/s

    def __init__(self, n_levels: int, n_locations: int, hidden: int, layers: int):
        super().__init__()
        self.n_levels = n_levels
        self.n_locations = n_locations
        # Inputs: T(L) + q(L) + 4 scalars (sp, t2m, d2m, solar) + 4 time feats + K locations
        in_dim = 2 * n_levels + 4 + 4 + n_locations
        out_dim = 2 * n_levels + 2  # conv_T(L), conv_q(L), SHF, LHF
        self.net = _mlp(in_dim, hidden, out_dim, layers)
        # Zero-init final layer so an untrained hybrid model collapses to
        # physics-only. This stops the random MLP from polluting the first
        # few epochs of training, which was making hybrid worse than MLP.
        last = self.net[-1]
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def forward(self, Tn, qn, spn, t2mn, d2mn, solarn, tf, loc_onehot):
        x = torch.cat([Tn, qn, spn[..., None], t2mn[..., None], d2mn[..., None],
                       solarn[..., None], tf, loc_onehot], dim=-1)
        y = self.net(x)
        L = self.n_levels
        conv_T = self.MAX_T_RATE * torch.tanh(y[..., :L])
        conv_q = self.MAX_Q_RATE * torch.tanh(y[..., L:2 * L])
        shf = F.softplus(y[..., 2 * L])
        lhf = F.softplus(y[..., 2 * L + 1])
        return conv_T, conv_q, shf, lhf


# --------------------------- shared helpers -----------------------------------

def _loc_onehot(loc: torch.Tensor, K: int) -> torch.Tensor:
    return F.one_hot(loc, num_classes=K).float()


# --------------------------- hybrid model -------------------------------------

class HybridModel(nn.Module):
    """dx/dt = F_physics(x) + F_learned(x; θ); advanced via RK4 over dt."""

    def __init__(self, stats: _TorchStats, T_ref: torch.Tensor, n_locations: int,
                 hidden: int, layers: int, dt: float = C.DT_SECONDS):
        super().__init__()
        self.dt = dt
        self.phys = P.PhysicsTendency(T_ref)
        self.learned = LearnedParam(C.N_LEVELS, n_locations, hidden, layers)
        self.stats = stats
        self.n_locations = n_locations

    def _tendency(self, T, q, *, solar, cached_learned):
        dT_p, dq_p = self.phys(T, q, solar)
        conv_T, conv_q, shf, lhf = cached_learned
        surf_T, surf_q = P.surface_flux_tendency(shf, lhf)
        dTdt = dT_p + conv_T + surf_T
        dqdt = dq_p + conv_q + surf_q
        return dTdt, dqdt

    def forward(self, batch: Dict[str, torch.Tensor]):
        T0, q0 = batch["T0"], batch["q0"]
        solar = batch["solar0"]
        s = self.stats
        Tn, qn = normalize_state(T0, q0, s)
        spn = normalize_scalar(batch["sp0"], s.sp_mean, s.sp_std)
        t2mn = normalize_scalar(batch["t2m0"], s.t2m_mean, s.t2m_std)
        d2mn = normalize_scalar(batch["d2m0"], s.d2m_mean, s.d2m_std)
        solarn = normalize_scalar(batch["solar0"], s.solar_mean, s.solar_std)
        loc_oh = _loc_onehot(batch["loc"], self.n_locations)

        # Learned tendencies are evaluated ONCE per forward step on the initial
        # state — this keeps training cost low and mirrors how NeuralGCM holds
        # subgrid inputs fixed across the inner RK stages.
        cached = self.learned(Tn, qn, spn, t2mn, d2mn, solarn, batch["tf0"], loc_oh)

        def fun(T, q):
            return self._tendency(T, q, solar=solar, cached_learned=cached)

        T1, q1 = P.rk4_step(lambda T, q: fun(T, q), T0, q0, self.dt)
        # Enforce non-negative q (hard constraint at inference; soft in training)
        q1 = torch.clamp(q1, min=0.0)
        return {"T_pred": T1, "q_pred": q1}


# --------------------------- physics-only baseline ----------------------------

class PhysicsOnly(nn.Module):
    """Physics module time-stepped with RK4. No learned tendencies."""

    def __init__(self, T_ref: torch.Tensor, dt: float = C.DT_SECONDS):
        super().__init__()
        self.dt = dt
        self.phys = P.PhysicsTendency(T_ref)

    def forward(self, batch):
        T0, q0 = batch["T0"], batch["q0"]
        solar = batch["solar0"]
        def fun(T, q):
            dTdt, dqdt = self.phys(T, q, solar)
            return dTdt, dqdt
        T1, q1 = P.rk4_step(fun, T0, q0, self.dt)
        q1 = torch.clamp(q1, min=0.0)
        return {"T_pred": T1, "q_pred": q1}


# --------------------------- persistence --------------------------------------

class Persistence(nn.Module):
    """x(t+dt) = x(t)."""

    def forward(self, batch):
        return {"T_pred": batch["T0"].clone(), "q_pred": batch["q0"].clone()}


# --------------------------- ML-only MLP --------------------------------------

class MLPBaseline(nn.Module):
    """Pure MLP mapping (normalized state + forcings) -> normalized next state."""

    def __init__(self, stats: _TorchStats, n_locations: int, hidden: int, layers: int):
        super().__init__()
        in_dim = 2 * C.N_LEVELS + 4 + 4 + n_locations
        out_dim = 2 * C.N_LEVELS
        self.net = _mlp(in_dim, hidden, out_dim, layers)
        self.stats = stats
        self.n_locations = n_locations

    def forward(self, batch):
        s = self.stats
        T0, q0 = batch["T0"], batch["q0"]
        Tn, qn = normalize_state(T0, q0, s)
        spn = normalize_scalar(batch["sp0"], s.sp_mean, s.sp_std)
        t2mn = normalize_scalar(batch["t2m0"], s.t2m_mean, s.t2m_std)
        d2mn = normalize_scalar(batch["d2m0"], s.d2m_mean, s.d2m_std)
        solarn = normalize_scalar(batch["solar0"], s.solar_mean, s.solar_std)
        loc_oh = _loc_onehot(batch["loc"], self.n_locations)
        x = torch.cat([Tn, qn, spn[..., None], t2mn[..., None], d2mn[..., None],
                       solarn[..., None], batch["tf0"], loc_oh], dim=-1)
        # Predict residual in normalized space -> add to input for stability
        delta = self.net(x)
        L = C.N_LEVELS
        Tn1 = Tn + delta[..., :L]
        qn1 = qn + delta[..., L:]
        # De-normalize
        T1 = Tn1 * s.T_std + s.T_mean
        q1 = qn1 * s.q_std + s.q_mean
        q1 = torch.clamp(q1, min=0.0)
        return {"T_pred": T1, "q_pred": q1}


# --------------------------- ML-only LSTM (kept simple) -----------------------

class LSTMBaseline(nn.Module):
    """LSTM over the (T,q) time series, one-step prediction.

    For the prototype we still use the pair dataset: the LSTM receives a
    single-step window via unsqueeze. A windowed dataset can be added later.
    """

    def __init__(self, stats: _TorchStats, n_locations: int, hidden: int, layers: int = 1):
        super().__init__()
        self.stats = stats
        self.n_locations = n_locations
        in_dim = 2 * C.N_LEVELS + 4 + 4 + n_locations
        self.lstm = nn.LSTM(input_size=in_dim, hidden_size=hidden, num_layers=layers, batch_first=True)
        self.head = nn.Linear(hidden, 2 * C.N_LEVELS)

    def forward(self, batch):
        s = self.stats
        T0, q0 = batch["T0"], batch["q0"]
        Tn, qn = normalize_state(T0, q0, s)
        spn = normalize_scalar(batch["sp0"], s.sp_mean, s.sp_std)
        t2mn = normalize_scalar(batch["t2m0"], s.t2m_mean, s.t2m_std)
        d2mn = normalize_scalar(batch["d2m0"], s.d2m_mean, s.d2m_std)
        solarn = normalize_scalar(batch["solar0"], s.solar_mean, s.solar_std)
        loc_oh = _loc_onehot(batch["loc"], self.n_locations)
        x = torch.cat([Tn, qn, spn[..., None], t2mn[..., None], d2mn[..., None],
                       solarn[..., None], batch["tf0"], loc_oh], dim=-1).unsqueeze(1)
        h, _ = self.lstm(x)
        delta = self.head(h[:, -1])
        L = C.N_LEVELS
        T1 = (Tn + delta[..., :L]) * s.T_std + s.T_mean
        q1 = (qn + delta[..., L:]) * s.q_std + s.q_mean
        q1 = torch.clamp(q1, min=0.0)
        return {"T_pred": T1, "q_pred": q1}
