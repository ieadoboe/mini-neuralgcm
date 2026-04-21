"""Physics tendencies for a 1D atmospheric column on fixed pressure levels.

State at each time:
    T: (B, L)     temperature (K) on pressure levels p (surface -> top)
    q: (B, L)     specific humidity (kg/kg) on same levels

All tendencies are in SI per second: dT/dt [K/s], dq/dt [(kg/kg)/s].
Finite-difference operators use non-uniform pressure spacing.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from . import config as C


# Level spacing in Pa (surface -> top). dp[i] = p[i+1] - p[i] (negative, since p decreases upward).
# We construct staggered differences; store as constants.
_P = torch.tensor(C.PRESSURE_LEVELS_PA, dtype=torch.float32)   # (L,)
_DP = _P[1:] - _P[:-1]                                         # (L-1,), negative
# Half-level pressures (between full levels), used to interpolate fluxes
_P_HALF = 0.5 * (_P[1:] + _P[:-1])                             # (L-1,)


def second_derivative_p(f: torch.Tensor, diffusivity: float) -> torch.Tensor:
    """Approximate ∂/∂p (K ∂f/∂p) on non-uniform pressure grid.

    K has units of Pa^2/s so that the output is in units of f per second.
    Boundary condition: zero flux at top and surface (no-flux BC).
    f: (B, L), surface -> top. Returns (B, L).
    """
    dp = _DP.to(f.device)              # (L-1,)
    # First derivative at half levels:  (f[i+1] - f[i]) / dp[i]   shape (B, L-1)
    df = (f[..., 1:] - f[..., :-1]) / dp
    # Flux at half levels
    F = diffusivity * df               # (B, L-1)
    # Divergence: (F[i] - F[i-1]) / dp_center at interior levels; zero flux at ends.
    out = torch.zeros_like(f)
    dp_center = 0.5 * (dp[:-1] + dp[1:])                  # (L-2,)
    out[..., 1:-1] = (F[..., 1:] - F[..., :-1]) / dp_center
    # Zero-flux boundaries already implied by not adding contributions at 0 and -1.
    return out


def newtonian_cooling(T: torch.Tensor, T_ref: torch.Tensor, tau_seconds: float) -> torch.Tensor:
    """Relax T toward a reference profile with timescale tau. Returns dT/dt."""
    return -(T - T_ref) / tau_seconds


def solar_heating_profile(solar_toa: torch.Tensor) -> torch.Tensor:
    """Distribute TOA insolation as a simple vertical heating profile.

    Very crude absorption profile: a fraction is absorbed in the atmosphere
    proportional to pressure thickness, remainder reaches the surface. Here we
    just spread absorbed heating linearly with pressure. Units: K/s.
    Returns (B, L) tendency.
    """
    # Fraction absorbed by the atmospheric column (clear-sky-ish): 20%
    absorb_frac = 0.20
    # Mass per level (proxy): normalized pressure thickness
    # Use cell mass dm = dp/g (kg/m^2). For a 1D column treat each level as midpoint.
    p = _P.to(solar_toa.device)  # (L,)
    # Pressure thickness per level (approximate cell): use |central diff|
    dp_cell = torch.zeros_like(p)
    dp_cell[1:-1] = 0.5 * torch.abs(p[2:] - p[:-2])
    dp_cell[0]    = torch.abs(p[1] - p[0])
    dp_cell[-1]   = torch.abs(p[-1] - p[-2])
    mass = dp_cell / C.G                                           # (L,) kg/m^2
    # Heating rate per unit mass: F_abs / c_p per level, weighted by mass fraction
    weights = dp_cell / dp_cell.sum()                              # (L,), sum to 1
    # solar_toa: (B,); heating_flux: (B, L)
    flux_absorbed = absorb_frac * solar_toa.unsqueeze(-1) * weights  # W/m^2 per level
    # dT/dt = flux / (c_p * mass_per_level)
    dTdt = flux_absorbed / (C.C_P * mass + 1e-6)                    # K/s
    return dTdt


def surface_flux_tendency(shf: torch.Tensor, lhf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert surface sensible (SHF, W/m^2) and latent (LHF, W/m^2) fluxes
    into tendencies concentrated in the lowest model layer.

    Returns (dT/dt, dq/dt) each of shape (B, L).
    """
    p = _P.to(shf.device)
    # Lowest-layer thickness
    dp_bot = torch.abs(p[1] - p[0])
    mass_bot = dp_bot / C.G                                       # kg/m^2

    dTdt = torch.zeros(shf.shape[0], C.N_LEVELS, device=shf.device, dtype=shf.dtype)
    dqdt = torch.zeros_like(dTdt)
    dTdt[:, 0] = shf / (C.C_P * mass_bot)
    dqdt[:, 0] = lhf / (C.L_V * mass_bot)
    return dTdt, dqdt


class PhysicsTendency(nn.Module):
    """Compute dT/dt, dq/dt from physics-only processes.

    Processes:
      1) Vertical diffusion of T and q (constant diffusivity in Pa^2/s).
      2) Newtonian cooling of T toward a climatological profile T_ref.
      3) Solar shortwave heating, distributed vertically.
    """

    def __init__(self, T_ref: torch.Tensor,
                 diffusivity_T: float = 50.0,
                 diffusivity_q: float = 50.0,
                 tau_cooling_days: float = 5.0):
        # Diffusivities chosen so the explicit step is stable over a 6-hour
        # dt on a ~2500 Pa grid: stability needs dt·K/dp² << 1.
        super().__init__()
        # T_ref: (L,) reference profile — set from training-set mean
        self.register_buffer("T_ref", T_ref.float())
        self.diffusivity_T = diffusivity_T
        self.diffusivity_q = diffusivity_q
        self.tau = tau_cooling_days * 86400.0

    def forward(self, T: torch.Tensor, q: torch.Tensor, solar: torch.Tensor):
        dT_diff = second_derivative_p(T, self.diffusivity_T)
        dq_diff = second_derivative_p(q, self.diffusivity_q)
        dT_cool = newtonian_cooling(T, self.T_ref, self.tau)
        dT_solar = solar_heating_profile(solar)

        dTdt = dT_diff + dT_cool + dT_solar
        dqdt = dq_diff
        return dTdt, dqdt


# ---------------------------- integrators -------------------------------------

def rk4_step(fun, T: torch.Tensor, q: torch.Tensor, dt: float, **kwargs):
    """Integrate dT/dt, dq/dt for one step of size dt using classical RK4.

    `fun(T, q)` must return (dT/dt, dq/dt) and be autograd-friendly.
    """
    k1_T, k1_q = fun(T, q, **kwargs)
    k2_T, k2_q = fun(T + 0.5 * dt * k1_T, q + 0.5 * dt * k1_q, **kwargs)
    k3_T, k3_q = fun(T + 0.5 * dt * k2_T, q + 0.5 * dt * k2_q, **kwargs)
    k4_T, k4_q = fun(T + dt * k3_T,       q + dt * k3_q,       **kwargs)
    T_new = T + (dt / 6.0) * (k1_T + 2 * k2_T + 2 * k3_T + k4_T)
    q_new = q + (dt / 6.0) * (k1_q + 2 * k2_q + 2 * k3_q + k4_q)
    return T_new, q_new


def euler_step(fun, T: torch.Tensor, q: torch.Tensor, dt: float, **kwargs):
    dTdt, dqdt = fun(T, q, **kwargs)
    return T + dt * dTdt, q + dt * dqdt


# ---------------------------- diagnostics -------------------------------------

def column_energy(T: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Vertically integrated moist static enthalpy per unit area [J/m^2].

    H = ∫ (c_p T + L_v q) dp/g
    """
    p = _P.to(T.device)
    dp_cell = torch.zeros_like(p)
    dp_cell[1:-1] = 0.5 * torch.abs(p[2:] - p[:-2])
    dp_cell[0]    = torch.abs(p[1] - p[0])
    dp_cell[-1]   = torch.abs(p[-1] - p[-2])
    mass = dp_cell / C.G                                   # (L,)
    integrand = C.C_P * T + C.L_V * q                      # (B, L)
    return (integrand * mass).sum(dim=-1)                  # (B,)
