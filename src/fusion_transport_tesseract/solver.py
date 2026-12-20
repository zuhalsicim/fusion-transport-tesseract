# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Conservative 1D spherical radial electron thermal transport solver in float64 JAX.

Solves radial nonlinear electron heat conduction in spherical coordinates with
driver pulse energy deposition, optically thin bremsstrahlung radiation loss,
and flux-limited Spitzer-Harm thermal conductivity:

    dE(T)/dt + (1 / r^2) d/dr (r^2 q_eff(T, dT/dr; f_lim)) = S(r, t; theta) - Q_rad(T)

where E(r, T) = c_v(r) T with c_v(r) = (3/2) n_e(r), outward classical heat flux
is q_SH = -kappa_0 T^(5/2) dT/dr, and the kinetic free-streaming ceiling is
q_FS = f_lim alpha_FS n_e T^(3/2).

Discretization uses exact spherical shell control volumes
V_i = (4*pi/3) * (r_{i+1/2}^3 - r_{i-1/2}^3) and exact spherical face areas
A_{i+1/2} = 4*pi * r_{i+1/2}^2 with a two-stage predictor-corrector symmetric
Crank-Nicolson tridiagonal integrator. With zero-flux symmetry at r = 0 and an
insulated outer boundary at r = R, interior conductive fluxes telescope to zero
and discrete spherical energy balance holds to machine precision in float64.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

LimiterKind = Literal["larsen", "hard"]


@dataclass(frozen=True, slots=True)
class TransportConfig:
    """Physical and numerical parameters for 1D spherical electron transport.

    Spatial coordinates are scaled to capsule radius R (100 um reference),
    time to pulse duration (1 ns reference), temperature to keV, and electron
    number density to 10^24 cm^-3.
    """

    n_cells: int = 48
    n_steps: int = 96
    r_max: float = 1.0
    t_final: float = 1.0
    t_init: float = 0.12
    t_min: float = 0.02
    floor_delta: float = 1e-4
    e_budget: float = 10.0
    kappa0: float = 0.95
    alpha_fs: float = 22.0
    f_lim: float = 0.06
    c_brem: float = 0.65
    larsen_p: float = 2.0
    hotspot_radius: float = 0.26
    hotspot_transition_width: float = 0.025
    burn_window_start: float = 0.78
    burn_window_width: float = 0.035

    def __post_init__(self) -> None:
        if self.n_cells < 8:
            raise ValueError(f"n_cells must be at least 8, got {self.n_cells}.")
        if self.n_steps < 4:
            raise ValueError(f"n_steps must be at least 4, got {self.n_steps}.")
        if self.r_max <= 0.0 or self.t_final <= 0.0:
            raise ValueError("r_max and t_final must be strictly positive.")
        if self.t_min <= 0.0 or self.floor_delta <= 0.0:
            raise ValueError("t_min and floor_delta must be strictly positive.")
        if self.f_lim <= 0.0 or self.larsen_p <= 0.0:
            raise ValueError("f_lim and larsen_p must be strictly positive.")
        if self.e_budget < 0.0 or self.c_brem < 0.0:
            raise ValueError("e_budget and c_brem must be non-negative.")


class SphericalGrid(NamedTuple):
    """Conservative 1D spherical finite-volume mesh and background plasma profile."""

    r_faces: jax.Array
    r_centers: jax.Array
    dr: jax.Array
    face_areas: jax.Array
    cell_volumes: jax.Array
    ne_profile: jax.Array
    cv_profile: jax.Array


def make_spherical_grid(
    config: TransportConfig,
    *,
    dtype: jax.typing.DTypeLike = jnp.float64,
) -> SphericalGrid:
    """Build uniform radial spherical shells with exact face areas and shell volumes."""
    r_faces = jnp.linspace(0.0, config.r_max, config.n_cells + 1, dtype=dtype)
    dr = r_faces[1] - r_faces[0]
    r_centers = 0.5 * (r_faces[:-1] + r_faces[1:])
    face_areas = 4.0 * jnp.pi * (r_faces**2)
    cell_volumes = (4.0 * jnp.pi / 3.0) * (r_faces[1:] ** 3 - r_faces[:-1] ** 3)

    # Compressed core/shell density transitioning smoothly into lower-density outer corona.
    transition = jax.nn.sigmoid((r_centers - 0.45 * config.r_max) / (0.07 * config.r_max))
    ne_profile = jnp.asarray(2.2, dtype=dtype) - jnp.asarray(1.2, dtype=dtype) * transition
    cv_profile = jnp.asarray(1.5, dtype=dtype) * ne_profile
    return SphericalGrid(
        r_faces=r_faces,
        r_centers=r_centers,
        dr=dr,
        face_areas=face_areas,
        cell_volumes=cell_volumes,
        ne_profile=ne_profile,
        cv_profile=cv_profile,
    )


def smooth_temperature_floor(
    temperature: jax.Array,
    t_min: float = 0.02,
    delta: float = 1e-4,
) -> jax.Array:
    """Smoothly regularize temperature strictly above t_min for fractional powers."""
    dtype = temperature.dtype
    t_floor = jnp.asarray(t_min, dtype=dtype)
    d_val = jnp.asarray(delta, dtype=dtype)
    diff = temperature - t_floor
    return t_floor + 0.5 * (diff + jnp.sqrt(diff * diff + d_val * d_val))


def solve_tridiagonal(
    lower: jax.Array,
    diag: jax.Array,
    upper: jax.Array,
    rhs: jax.Array,
) -> jax.Array:
    """Solve a strictly diagonally dominant tridiagonal system via pure-JAX Thomas scan.

    Using jax.lax.scan rather than external LAPACK FFI primitives ensures exact
    forward-mode (jax.jvp) and reverse-mode (jax.vjp) automatic differentiation
    across CPU and accelerator backends.
    """
    dtype = diag.dtype
    c0 = upper[0] / diag[0]
    d0 = rhs[0] / diag[0]

    def forward_step(
        carry: tuple[jax.Array, jax.Array],
        inputs: tuple[jax.Array, jax.Array, jax.Array, jax.Array],
    ) -> tuple[tuple[jax.Array, jax.Array], tuple[jax.Array, jax.Array]]:
        c_prev, d_prev = carry
        a_i, b_i, c_i, r_i = inputs
        denom = b_i - a_i * c_prev
        c_next = c_i / denom
        d_next = (r_i - a_i * d_prev) / denom
        return (c_next, d_next), (c_next, d_next)

    upper_padded = jnp.concatenate([upper[1:], jnp.zeros((1,), dtype=dtype)])
    _, fwd_history = jax.lax.scan(
        forward_step,
        (c0, d0),
        (lower, diag[1:], upper_padded, rhs[1:]),
    )
    c_tail, d_tail = fwd_history
    c_star = jnp.concatenate([c0[None], c_tail])
    d_star = jnp.concatenate([d0[None], d_tail])

    def backward_step(
        x_next: jax.Array,
        inputs: tuple[jax.Array, jax.Array],
    ) -> tuple[jax.Array, jax.Array]:
        c_i, d_i = inputs
        x_i = d_i - c_i * x_next
        return x_i, x_i

    x_last = d_star[-1]
    _, x_rev = jax.lax.scan(
        backward_step,
        x_last,
        (c_star[:-1][::-1], d_star[:-1][::-1]),
    )
    return jnp.concatenate([x_rev[::-1], x_last[None]])


def compute_effective_conductivity(
    t_cell: jax.Array,
    ne_cell: jax.Array,
    dr: jax.Array,
    *,
    kappa0: float | jax.Array,
    alpha_fs: float | jax.Array,
    f_lim: float | jax.Array,
    limiter: LimiterKind = "larsen",
    larsen_p: float = 2.0,
    t_min: float = 0.02,
    floor_delta: float = 1e-4,
) -> tuple[jax.Array, jax.Array]:
    """Compute interior face thermal conductivities and classical-to-kinetic flux ratios.

    In factored form, the smooth L_p / Larsen flux limiter
        |q_eff| = (|q_SH|^(-p) + q_FS^(-p))^(-1/p)
    equals q_eff = -kappa_eff * dT/dr with
        kappa_eff = kappa_SH / (1 + (kappa_SH * |dT/dr| / q_FS)^p)^(1/p),
    which avoids negative powers of zero when dT/dr = 0 and remains smooth everywhere.
    """
    dtype = t_cell.dtype
    t_reg = smooth_temperature_floor(t_cell, t_min=t_min, delta=floor_delta)
    t_face = 0.5 * (t_reg[:-1] + t_reg[1:])
    ne_face = 0.5 * (ne_cell[:-1] + ne_cell[1:])
    grad_t = (t_cell[1:] - t_cell[:-1]) / dr

    kappa0_arr = jnp.asarray(kappa0, dtype=dtype)
    alpha_arr = jnp.asarray(alpha_fs, dtype=dtype)
    flim_arr = jnp.asarray(f_lim, dtype=dtype)

    kappa_sh = kappa0_arr * (t_face**2.5)
    q_fs = flim_arr * alpha_arr * ne_face * (t_face**1.5)
    flux_ratio = (kappa_sh * jnp.abs(grad_t)) / q_fs

    if limiter == "larsen":
        if larsen_p == 2.0:
            ratio_sq = (kappa_sh * grad_t / q_fs) ** 2
            kappa_eff = kappa_sh / jnp.sqrt(jnp.asarray(1.0, dtype=dtype) + ratio_sq)
        else:
            eps_g = jnp.asarray(1e-14 if dtype == jnp.float64 else 1e-6, dtype=dtype)
            abs_grad_reg = jnp.sqrt(grad_t * grad_t + eps_g * eps_g)
            p_arr = jnp.asarray(larsen_p, dtype=dtype)
            ratio_p = ((kappa_sh * abs_grad_reg) / q_fs) ** p_arr
            kappa_eff = kappa_sh / ((jnp.asarray(1.0, dtype=dtype) + ratio_p) ** (1.0 / p_arr))
    elif limiter == "hard":
        q_sh_abs = kappa_sh * jnp.abs(grad_t)
        floor_q = jnp.asarray(1e-30 if dtype == jnp.float64 else 1e-12, dtype=dtype)
        scale = jnp.minimum(
            jnp.asarray(1.0, dtype=dtype),
            q_fs / jnp.maximum(q_sh_abs, floor_q),
        )
        kappa_eff = kappa_sh * scale
    else:
        raise ValueError(f"Unsupported limiter '{limiter}'. Expected 'larsen' or 'hard'.")

    return kappa_eff, flux_ratio


def build_pulse_source(
    pulse_params: jax.Array,
    grid: SphericalGrid,
    t_mid: jax.Array,
    dt: float | jax.Array,
    e_budget: float | jax.Array,
    r_max: float = 1.0,
) -> jax.Array:
    """Construct spacetime driver deposition S(t_{n+1/2}, r_i) with exact energy budget.

    Parameters
    ----------
    pulse_params:
        1D array of length K + 2 (with K >= 1). The first K entries are temporal
        Gaussian basis logits spanning [0.08 * t_final, 0.88 * t_final]. The final
        two entries parameterize the outer-corona radial absorption center
        r_dep in [0.64 * R, 0.84 * R] and shell width sigma_r in [0.05 * R, 0.11 * R].
    """
    dtype = pulse_params.dtype
    if pulse_params.ndim != 1 or pulse_params.shape[0] < 3:
        raise ValueError("pulse_params must be a 1D array with at least 3 elements.")

    k_basis = pulse_params.shape[0] - 2
    temp_weights = jax.nn.softmax(pulse_params[:k_basis])

    dt_arr = jnp.asarray(dt, dtype=dtype)
    t_final = t_mid[-1] + 0.5 * dt_arr
    if k_basis == 1:
        centers_t = jnp.asarray([0.5 * t_final], dtype=dtype)
    else:
        centers_t = jnp.linspace(0.08 * t_final, 0.88 * t_final, k_basis, dtype=dtype)
    sigma_t = jnp.asarray(0.09, dtype=dtype) * t_final
    psi_t = jnp.exp(-0.5 * ((t_mid[:, None] - centers_t[None, :]) / sigma_t) ** 2)
    temporal_profile = psi_t @ temp_weights

    r_max_arr = jnp.asarray(r_max, dtype=dtype)
    r_dep = (
        jnp.asarray(0.64, dtype=dtype) + jnp.asarray(0.20, dtype=dtype) * jax.nn.sigmoid(pulse_params[-2])
    ) * r_max_arr
    sigma_r = (
        jnp.asarray(0.05, dtype=dtype) + jnp.asarray(0.06, dtype=dtype) * jax.nn.sigmoid(pulse_params[-1])
    ) * r_max_arr
    radial_profile = jnp.exp(-0.5 * ((grid.r_centers - r_dep) / sigma_r) ** 2)

    raw_source = temporal_profile[:, None] * radial_profile[None, :]
    spacetime_integral = jnp.sum(raw_source * grid.cell_volumes[None, :]) * dt_arr
    budget_arr = jnp.asarray(e_budget, dtype=dtype)
    return jnp.where(
        budget_arr > jnp.asarray(0.0, dtype=dtype),
        budget_arr * raw_source / spacetime_integral,
        jnp.zeros_like(raw_source),
    )


def _crank_nicolson_linear_step(
    t_n: jax.Array,
    kappa_face: jax.Array,
    sigma_rad: jax.Array,
    source_mid: jax.Array,
    grid: SphericalGrid,
    dt: jax.Array,
) -> tuple[jax.Array, jax.Array]:
    """Execute one conservative symmetric Crank-Nicolson spherical shell solve."""
    dtype = t_n.dtype
    half_dt = jnp.asarray(0.5, dtype=dtype) * dt
    interior_areas = grid.face_areas[1:-1]
    conductance = interior_areas * kappa_face / grid.dr

    c_left = jnp.concatenate([jnp.zeros((1,), dtype=dtype), conductance])
    c_right = jnp.concatenate([conductance, jnp.zeros((1,), dtype=dtype)])

    heat_cap = grid.cell_volumes * grid.cv_profile
    rad_half = half_dt * grid.cell_volumes * sigma_rad

    diag = heat_cap + rad_half + half_dt * (c_left + c_right)
    lower = -half_dt * conductance
    upper = -half_dt * conductance

    # Explicit half-step conductive divergence using identical telescoping face fluxes:
    # -V_i * div(q^n) = A_{i+1/2} kappa_{i+1/2} (T_{i+1}^n - T_i^n)/dr
    #                 - A_{i-1/2} kappa_{i-1/2} (T_i^n - T_{i-1}^n)/dr.
    face_heat_inflow = conductance * (t_n[1:] - t_n[:-1])
    explicit_conduction = jnp.zeros_like(t_n)
    explicit_conduction = explicit_conduction.at[:-1].add(face_heat_inflow)
    explicit_conduction = explicit_conduction.at[1:].add(-face_heat_inflow)

    rhs = (heat_cap - rad_half) * t_n + half_dt * explicit_conduction + dt * grid.cell_volumes * source_mid
    t_next = solve_tridiagonal(lower, diag, upper, rhs)
    t_mid = jnp.asarray(0.5, dtype=dtype) * (t_n + t_next)
    q_rad_mid = sigma_rad * t_mid
    return t_next, q_rad_mid


def simulate_transport(
    pulse_params: jax.Array,
    config: TransportConfig | None = None,
    *,
    limiter: LimiterKind = "larsen",
    initial_temperature: jax.Array | None = None,
    e_budget: float | jax.Array | None = None,
    f_lim: float | jax.Array | None = None,
    dtype: jax.typing.DTypeLike = jnp.float64,
) -> dict[str, jax.Array]:
    """Run conservative 1D spherical radial transport and return profiles and invariants."""
    cfg = TransportConfig() if config is None else config
    params = jnp.asarray(pulse_params, dtype=dtype)
    grid = make_spherical_grid(cfg, dtype=dtype)

    if initial_temperature is None:
        t0 = jnp.full((cfg.n_cells,), cfg.t_init, dtype=dtype)
    else:
        t0 = jnp.asarray(initial_temperature, dtype=dtype)
        if t0.shape != (cfg.n_cells,):
            raise ValueError(f"initial_temperature shape {t0.shape} does not match ({cfg.n_cells},).")

    budget_val = jnp.asarray(cfg.e_budget if e_budget is None else e_budget, dtype=dtype)
    flim_val = jnp.asarray(cfg.f_lim if f_lim is None else f_lim, dtype=dtype)
    c_brem_val = jnp.asarray(cfg.c_brem, dtype=dtype)

    dt = jnp.asarray(cfg.t_final / cfg.n_steps, dtype=dtype)
    t_mid = (jnp.arange(cfg.n_steps, dtype=dtype) + jnp.asarray(0.5, dtype=dtype)) * dt
    sources = build_pulse_source(params, grid, t_mid, dt, budget_val, r_max=cfg.r_max)

    def radiation_coeff(temp: jax.Array) -> jax.Array:
        t_reg = smooth_temperature_floor(temp, t_min=cfg.t_min, delta=cfg.floor_delta)
        return c_brem_val * (grid.ne_profile**2) / jnp.sqrt(t_reg)

    def time_step(
        t_curr: jax.Array,
        source_step: jax.Array,
    ) -> tuple[jax.Array, tuple[jax.Array, jax.Array, jax.Array]]:
        kappa_0, _ = compute_effective_conductivity(
            t_curr,
            grid.ne_profile,
            grid.dr,
            kappa0=cfg.kappa0,
            alpha_fs=cfg.alpha_fs,
            f_lim=flim_val,
            limiter=limiter,
            larsen_p=cfg.larsen_p,
            t_min=cfg.t_min,
            floor_delta=cfg.floor_delta,
        )
        sigma_0 = radiation_coeff(t_curr)
        t_pred, _ = _crank_nicolson_linear_step(t_curr, kappa_0, sigma_0, source_step, grid, dt)
        t_half = jnp.asarray(0.5, dtype=dtype) * (t_curr + t_pred)

        kappa_half, ratio_half = compute_effective_conductivity(
            t_half,
            grid.ne_profile,
            grid.dr,
            kappa0=cfg.kappa0,
            alpha_fs=cfg.alpha_fs,
            f_lim=flim_val,
            limiter=limiter,
            larsen_p=cfg.larsen_p,
            t_min=cfg.t_min,
            floor_delta=cfg.floor_delta,
        )
        sigma_half = radiation_coeff(t_half)
        t_next, q_rad_mid = _crank_nicolson_linear_step(
            t_curr, kappa_half, sigma_half, source_step, grid, dt
        )
        return t_next, (t_next, q_rad_mid, ratio_half)

    t_final_prof, step_history = jax.lax.scan(time_step, t0, sources)
    t_history, q_rad_history, flux_ratios = step_history

    initial_energy = jnp.sum(grid.cell_volumes * grid.cv_profile * t0)
    final_energy = jnp.sum(grid.cell_volumes * grid.cv_profile * t_final_prof)
    deposited_energy = jnp.sum(sources * grid.cell_volumes[None, :]) * dt
    radiated_energy = jnp.sum(q_rad_history * grid.cell_volumes[None, :]) * dt

    energy_scale = jnp.maximum(
        initial_energy + deposited_energy,
        jnp.asarray(1e-30 if dtype == jnp.float64 else 1e-12, dtype=dtype),
    )
    energy_residual = (final_energy - initial_energy) - (deposited_energy - radiated_energy)
    relative_energy_error = jnp.abs(energy_residual) / energy_scale

    hotspot_mask = jax.nn.sigmoid(
        (jnp.asarray(cfg.hotspot_radius * cfg.r_max, dtype=dtype) - grid.r_centers)
        / jnp.asarray(cfg.hotspot_transition_width * cfg.r_max, dtype=dtype)
    )
    hotspot_weights = hotspot_mask * grid.cell_volumes
    hotspot_volume = jnp.sum(hotspot_weights)
    core_temperature = jnp.sum(hotspot_weights * t_final_prof) / hotspot_volume

    step_times = (jnp.arange(cfg.n_steps, dtype=dtype) + jnp.asarray(1.0, dtype=dtype)) * dt
    window_weights = jax.nn.sigmoid(
        (step_times - jnp.asarray(cfg.burn_window_start * cfg.t_final, dtype=dtype))
        / jnp.asarray(cfg.burn_window_width * cfg.t_final, dtype=dtype)
    )
    window_duration = jnp.sum(window_weights) * dt
    pressure_sq = (grid.ne_profile[None, :] * t_history) ** 2
    lawson_integral = (
        jnp.sum(window_weights[:, None] * (pressure_sq * hotspot_weights[None, :]))
        * dt
        / (hotspot_volume * window_duration)
    )

    max_flux_ratio = jnp.max(flux_ratios)
    saturated_fraction = jnp.mean((flux_ratios > jnp.asarray(1.0, dtype=dtype)).astype(dtype))

    return {
        "final_temperature": t_final_prof,
        "temperature_history": t_history,
        "core_temperature": core_temperature,
        "lawson_integral": lawson_integral,
        "initial_energy": initial_energy,
        "final_energy": final_energy,
        "deposited_energy": deposited_energy,
        "radiated_energy": radiated_energy,
        "relative_energy_error": relative_energy_error,
        "max_flux_ratio": max_flux_ratio,
        "saturated_fraction": saturated_fraction,
    }
