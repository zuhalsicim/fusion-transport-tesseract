# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for conservative 1D spherical finite-volume transport in float64 JAX."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from fusion_transport_tesseract.solver import (
    TransportConfig,
    build_pulse_source,
    compute_effective_conductivity,
    make_spherical_grid,
    simulate_transport,
    solve_tridiagonal,
)

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]


def test_spherical_shell_geometry_and_midpoint_core_error() -> None:
    cfg = TransportConfig(n_cells=48, r_max=1.25)
    grid = make_spherical_grid(cfg, dtype=jnp.float64)

    exact_sphere_volume = (4.0 * np.pi / 3.0) * (cfg.r_max**3)
    assert float(grid.face_areas[0]) == 0.0
    assert np.isclose(float(grid.face_areas[-1]), 4.0 * np.pi * (cfg.r_max**2), rtol=1e-15)
    assert np.isclose(float(jnp.sum(grid.cell_volumes)), exact_sphere_volume, rtol=1e-15)

    # Naive midpoint spherical quadrature 4*pi*r_0^2*dr underestimates the central core cell by 25%.
    naive_core_volume = float(4.0 * jnp.pi * (grid.r_centers[0] ** 2) * grid.dr)
    exact_core_volume = float(grid.cell_volumes[0])
    assert np.isclose(naive_core_volume / exact_core_volume, 0.75, rtol=1e-15)


def test_thomas_tridiagonal_matches_dense_values_and_adjoints() -> None:
    rng = np.random.default_rng(42)
    n = 24
    lower = jnp.asarray(-0.4 * rng.uniform(0.2, 1.0, size=(n - 1,)), dtype=jnp.float64)
    upper = jnp.asarray(-0.4 * rng.uniform(0.2, 1.0, size=(n - 1,)), dtype=jnp.float64)
    diag = jnp.asarray(2.5 + rng.uniform(0.1, 1.0, size=(n,)), dtype=jnp.float64)
    rhs = jnp.asarray(rng.normal(size=(n,)), dtype=jnp.float64)

    def dense_solve(lo: jax.Array, d: jax.Array, up: jax.Array, b: jax.Array) -> jax.Array:
        mat = jnp.diag(d) + jnp.diag(lo, k=-1) + jnp.diag(up, k=1)
        solved: jax.Array = jnp.linalg.solve(mat, b)
        return solved

    x_thomas = solve_tridiagonal(lower, diag, upper, rhs)
    x_dense = dense_solve(lower, diag, upper, rhs)
    assert float(jnp.max(jnp.abs(x_thomas - x_dense))) < 1e-14

    weights = jnp.linspace(0.5, 1.5, n, dtype=jnp.float64)
    grad_thomas = jax.grad(
        lambda lo, d, up, b: jnp.dot(weights, solve_tridiagonal(lo, d, up, b)), argnums=(0, 1, 2, 3)
    )(lower, diag, upper, rhs)
    grad_dense = jax.grad(
        lambda lo, d, up, b: jnp.dot(weights, dense_solve(lo, d, up, b)), argnums=(0, 1, 2, 3)
    )(lower, diag, upper, rhs)
    for g_t, g_d in zip(grad_thomas, grad_dense, strict=True):
        assert float(jnp.max(jnp.abs(g_t - g_d))) < 1e-13


@pytest.mark.parametrize("larsen_p", [1.0, 2.0, 4.0])
def test_flux_limiter_asymptotics_and_zero_gradient_smoothness(larsen_p: float) -> None:
    dr = jnp.asarray(0.02, dtype=jnp.float64)
    ne = jnp.ones((8,), dtype=jnp.float64)

    # Zero-gradient uniform profile: no 0/0 NaNs in forward, JVP, or VJP.
    t_uniform = jnp.full((8,), 1.2, dtype=jnp.float64)

    def sum_kappa(temp: jax.Array) -> jax.Array:
        k_eff, _ = compute_effective_conductivity(
            temp,
            ne,
            dr,
            kappa0=0.95,
            alpha_fs=22.0,
            f_lim=0.06,
            limiter="larsen",
            larsen_p=larsen_p,
        )
        return jnp.sum(k_eff)

    val = sum_kappa(t_uniform)
    grad = jax.grad(sum_kappa)(t_uniform)
    _, jvp_val = jax.jvp(sum_kappa, (t_uniform,), (jnp.ones_like(t_uniform),))
    assert jnp.isfinite(val)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert jnp.isfinite(jvp_val)

    # Steep gradient saturates heat flux magnitude |q_eff| -> q_FS.
    t_steep = jnp.array([5.0, 0.2], dtype=jnp.float64)
    ne_two = jnp.array([1.5, 1.5], dtype=jnp.float64)
    dr_tiny = jnp.asarray(1e-5, dtype=jnp.float64)
    k_larsen, ratio = compute_effective_conductivity(
        t_steep,
        ne_two,
        dr_tiny,
        kappa0=0.95,
        alpha_fs=22.0,
        f_lim=0.06,
        limiter="larsen",
        larsen_p=larsen_p,
    )
    k_hard, _ = compute_effective_conductivity(
        t_steep,
        ne_two,
        dr_tiny,
        kappa0=0.95,
        alpha_fs=22.0,
        f_lim=0.06,
        limiter="hard",
        larsen_p=larsen_p,
    )
    assert float(ratio[0]) > 1e4
    grad_mag = float(jnp.abs(t_steep[1] - t_steep[0]) / dr_tiny)
    t_face = 0.5 * float(jnp.sum(t_steep))
    q_fs_expected = 0.06 * 22.0 * 1.5 * (t_face**1.5)
    assert np.isclose(float(k_hard[0]) * grad_mag, q_fs_expected, rtol=1e-6)
    assert np.isclose(float(k_larsen[0]) * grad_mag, q_fs_expected, rtol=1e-3)


def test_pulse_source_conserves_budget_for_any_parameter_vector() -> None:
    cfg = TransportConfig()
    grid = make_spherical_grid(cfg, dtype=jnp.float64)
    dt = cfg.t_final / cfg.n_steps
    t_mid = (jnp.arange(cfg.n_steps, dtype=jnp.float64) + 0.5) * dt

    for seed in (0, 7, 19):
        rng = np.random.default_rng(seed)
        theta = jnp.asarray(rng.normal(scale=2.0, size=(8,)), dtype=jnp.float64)
        src = build_pulse_source(theta, grid, t_mid, dt, e_budget=13.5, r_max=cfg.r_max)
        integrated = float(jnp.sum(src * grid.cell_volumes[None, :]) * dt)
        assert abs(integrated - 13.5) / 13.5 < 1e-15

    zero_src = build_pulse_source(jnp.zeros((5,), dtype=jnp.float64), grid, t_mid, dt, e_budget=0.0)
    assert float(jnp.max(jnp.abs(zero_src))) == 0.0


def test_nonconservative_midpoint_discretization_breaks_spherical_energy_balance() -> None:
    """Contrast exact shell volumes against naive midpoint Jacobian 4*pi*r_i^2*dr."""
    cfg = TransportConfig(n_cells=20, n_steps=64, e_budget=0.0, c_brem=0.0)
    grid = make_spherical_grid(cfg, dtype=jnp.float64)
    t0 = jnp.asarray(0.12, dtype=jnp.float64) + jnp.asarray(2.5, dtype=jnp.float64) * jnp.exp(
        -((grid.r_centers / 0.14) ** 2)
    )

    conservative = simulate_transport(
        jnp.zeros((8,), dtype=jnp.float64),
        cfg,
        initial_temperature=t0,
        dtype=jnp.float64,
    )
    assert float(conservative["relative_energy_error"]) < 1e-14

    # Naive finite-difference scheme weighting cells by 4*pi*r_i^2*dr instead of (4*pi/3)*d(r^3).
    dt = cfg.t_final / cfg.n_steps
    naive_vol = 4.0 * jnp.pi * (grid.r_centers**2) * grid.dr
    t_naive = t0
    for _ in range(cfg.n_steps):
        k_face, _ = compute_effective_conductivity(
            t_naive,
            grid.ne_profile,
            grid.dr,
            kappa0=cfg.kappa0,
            alpha_fs=cfg.alpha_fs,
            f_lim=cfg.f_lim,
            limiter="larsen",
        )
        cond = grid.face_areas[1:-1] * k_face / grid.dr
        c_left = jnp.concatenate([jnp.zeros((1,)), cond])
        c_right = jnp.concatenate([cond, jnp.zeros((1,))])
        cap_naive = naive_vol * grid.cv_profile
        diag = cap_naive + dt * (c_left + c_right)
        t_naive = solve_tridiagonal(-dt * cond, diag, -dt * cond, cap_naive * t_naive)

    true_e0 = float(jnp.sum(grid.cell_volumes * grid.cv_profile * t0))
    true_e1 = float(jnp.sum(grid.cell_volumes * grid.cv_profile * t_naive))
    naive_drift = abs(true_e1 - true_e0) / true_e0
    assert naive_drift > 2e-3


def test_config_and_input_validation_errors() -> None:
    with pytest.raises(ValueError, match="n_cells"):
        TransportConfig(n_cells=4)
    with pytest.raises(ValueError, match="n_steps"):
        TransportConfig(n_steps=2)
    with pytest.raises(ValueError, match="f_lim"):
        TransportConfig(f_lim=0.0)
    with pytest.raises(ValueError, match="e_budget"):
        TransportConfig(e_budget=-1.0)
    with pytest.raises(ValueError, match="initial_temperature shape"):
        simulate_transport(
            jnp.zeros((8,), dtype=jnp.float64),
            TransportConfig(n_cells=16),
            initial_temperature=jnp.ones((12,), dtype=jnp.float64),
        )
