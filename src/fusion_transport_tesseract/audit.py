# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Quantitative verification gates and inverse pulse-shaping benchmark.

Gate 1: Discrete spherical finite-volume energy conservation (< 1e-13 in float64).
Gate 2: Forward-mode (jax.jvp) and reverse-mode (jax.vjp) adjoint verification
        against 4th-order central finite differences (< 1e-9 in float64).
Gate 3: Non-smooth hard-min kink and float32 reverse-mode VJP corruption analysis,
        paired with L-BFGS-B inverse pulse-shaping under a fixed energy budget.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass

import jax
import jax.numpy as jnp
import numpy as np
from scipy.optimize import minimize

from fusion_transport_tesseract.solver import (
    TransportConfig,
    make_spherical_grid,
    simulate_transport,
)
from fusion_transport_tesseract.tesseract_api import (
    InputSchema,
    apply,
    jvp,
    vjp,
)

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

CONSERVATION_THRESHOLD: float = 1e-13
ADJOINT_FD4_THRESHOLD: float = 1e-9


@dataclass(frozen=True, slots=True)
class EnergyConservationReport:
    """Gate 1 metrics across isolated relaxation and driven Marshak pulse regimes."""

    isolated_relaxation_rel_error: float
    driven_larsen_rel_error: float
    driven_saturated_rel_error: float
    driven_hard_rel_error: float
    max_relative_error: float
    threshold: float
    passed: bool


@dataclass(frozen=True, slots=True)
class AdjointVerificationReport:
    """Gate 2 forward-mode JVP and reverse-mode VJP accuracy against 4th-order FD."""

    jvp_core_temp_rel_error: float
    vjp_core_temp_rel_error: float
    jvp_lawson_rel_error: float
    vjp_lawson_rel_error: float
    jvp_vjp_duality_rel_error: float
    max_fd4_relative_error: float
    threshold: float
    passed: bool


@dataclass(frozen=True, slots=True)
class FailureAndOptimizationReport:
    """Gate 3 kink/float32 failure diagnostics and L-BFGS-B pulse-shaping results."""

    kink_alpha: float
    hard_limiter_kink_rel_error: float
    smooth_larsen_at_kink_rel_error: float
    float32_forward_profile_rel_l2_diff: float
    float32_energy_rel_error: float
    float64_energy_rel_error: float
    float32_foot_vjp_rel_error: float
    float32_fd_check_rel_error: float
    baseline_core_temperature_kev: float
    optimized_core_temperature_kev: float
    baseline_lawson_integral: float
    optimized_lawson_integral: float
    lawson_gain_ratio: float
    deposited_energy_baseline: float
    deposited_energy_optimized: float
    optimized_energy_rel_error: float
    optimized_max_flux_ratio: float
    optimizer_iterations: int
    optimizer_converged: bool
    optimized_temporal_weights: list[float]
    passed: bool


@dataclass(frozen=True, slots=True)
class AuditReport:
    """Complete three-gate verification report."""

    gate1_conservation: EnergyConservationReport
    gate2_adjoints: AdjointVerificationReport
    gate3_benchmark: FailureAndOptimizationReport
    all_passed: bool


def verify_energy_conservation_gate(
    config: TransportConfig | None = None,
) -> EnergyConservationReport:
    """Run Gate 1 discrete spherical energy balance checks in float64."""
    cfg = TransportConfig() if config is None else config
    grid = make_spherical_grid(cfg, dtype=jnp.float64)
    zero_params = jnp.zeros((8,), dtype=jnp.float64)

    # 1. Isolated steep Gaussian hotspot relaxing with zero external source and zero radiation.
    isolated_cfg = TransportConfig(
        n_cells=cfg.n_cells,
        n_steps=cfg.n_steps,
        r_max=cfg.r_max,
        t_final=cfg.t_final,
        e_budget=0.0,
        c_brem=0.0,
        kappa0=cfg.kappa0,
        alpha_fs=cfg.alpha_fs,
        f_lim=cfg.f_lim,
    )
    t0_hotspot = jnp.asarray(0.12, dtype=jnp.float64) + jnp.asarray(2.4, dtype=jnp.float64) * jnp.exp(
        -((grid.r_centers / (0.18 * cfg.r_max)) ** 2)
    )
    res_iso = simulate_transport(
        zero_params,
        isolated_cfg,
        limiter="larsen",
        initial_temperature=t0_hotspot,
        dtype=jnp.float64,
    )
    err_iso = float(res_iso["relative_energy_error"])

    # 2. Driven outer-corona Marshak wave with bremsstrahlung cooling (smooth Larsen).
    res_larsen = simulate_transport(zero_params, cfg, limiter="larsen", dtype=jnp.float64)
    err_larsen = float(res_larsen["relative_energy_error"])

    # 3. High-intensity flux-saturated shaped pulse under both smooth and hard limiters.
    shaped_params = jnp.array([-2.0, 2.2, 1.9, -2.0, -2.0, -2.0, -1.2, 1.0], dtype=jnp.float64)
    res_sat = simulate_transport(shaped_params, cfg, limiter="larsen", dtype=jnp.float64)
    err_sat = float(res_sat["relative_energy_error"])

    res_hard = simulate_transport(shaped_params, cfg, limiter="hard", dtype=jnp.float64)
    err_hard = float(res_hard["relative_energy_error"])

    max_err = max(err_iso, err_larsen, err_sat, err_hard)
    return EnergyConservationReport(
        isolated_relaxation_rel_error=err_iso,
        driven_larsen_rel_error=err_larsen,
        driven_saturated_rel_error=err_sat,
        driven_hard_rel_error=err_hard,
        max_relative_error=max_err,
        threshold=CONSERVATION_THRESHOLD,
        passed=max_err < CONSERVATION_THRESHOLD,
    )


def verify_adjoint_accuracy_gate(
    config: TransportConfig | None = None,
    *,
    fd_step: float = 5e-5,
) -> AdjointVerificationReport:
    """Run Gate 2 exact JVP and VJP verification against 4th-order central differences."""
    cfg = TransportConfig() if config is None else config
    base_pulse = np.array([-0.6, 0.9, 0.7, -0.4, -0.8, -0.5, -0.3, 0.4], dtype=np.float64)
    base_t0 = np.full((cfg.n_cells,), cfg.t_init, dtype=np.float64)

    base_inputs = InputSchema(
        pulse_params=base_pulse,
        initial_temperature=base_t0,
        e_budget=np.asarray(cfg.e_budget, dtype=np.float64),
        f_lim=np.asarray(cfg.f_lim, dtype=np.float64),
        n_steps=cfg.n_steps,
        r_max=cfg.r_max,
        t_final=cfg.t_final,
        kappa0=cfg.kappa0,
        alpha_fs=cfg.alpha_fs,
        c_brem=cfg.c_brem,
        larsen_p=cfg.larsen_p,
        limiter="larsen",
    )

    dir_pulse = np.array([-0.30, 0.55, 0.45, -0.25, -0.25, -0.20, -0.35, 0.35], dtype=np.float64)
    dir_pulse = dir_pulse / float(np.linalg.norm(dir_pulse))
    dir_ebudget = np.asarray(0.25, dtype=np.float64)
    dir_flim = np.asarray(0.003, dtype=np.float64)

    in_keys = {"pulse_params", "e_budget", "f_lim"}
    out_keys = {"core_temperature", "lawson_integral"}
    tangents = {
        "pulse_params": dir_pulse,
        "e_budget": dir_ebudget,
        "f_lim": dir_flim,
    }

    jvp_out = jvp(base_inputs, in_keys, out_keys, tangents)
    vjp_core = vjp(
        base_inputs,
        in_keys,
        {"core_temperature"},
        {"core_temperature": np.asarray(1.0, dtype=np.float64)},
    )
    vjp_lawson = vjp(
        base_inputs,
        in_keys,
        {"lawson_integral"},
        {"lawson_integral": np.asarray(1.0, dtype=np.float64)},
    )

    def eval_perturbed(scale: float) -> tuple[float, float]:
        perturbed = InputSchema(
            pulse_params=base_pulse + scale * dir_pulse,
            initial_temperature=base_t0,
            e_budget=np.asarray(cfg.e_budget + scale * float(dir_ebudget), dtype=np.float64),
            f_lim=np.asarray(cfg.f_lim + scale * float(dir_flim), dtype=np.float64),
            n_steps=cfg.n_steps,
            r_max=cfg.r_max,
            t_final=cfg.t_final,
            kappa0=cfg.kappa0,
            alpha_fs=cfg.alpha_fs,
            c_brem=cfg.c_brem,
            larsen_p=cfg.larsen_p,
            limiter="larsen",
        )
        out = apply(perturbed)
        return float(out.core_temperature), float(out.lawson_integral)

    fm2 = eval_perturbed(-2.0 * fd_step)
    fm1 = eval_perturbed(-1.0 * fd_step)
    fp1 = eval_perturbed(1.0 * fd_step)
    fp2 = eval_perturbed(2.0 * fd_step)

    fd4_core = (fm2[0] - 8.0 * fm1[0] + 8.0 * fp1[0] - fp2[0]) / (12.0 * fd_step)
    fd4_lawson = (fm2[1] - 8.0 * fm1[1] + 8.0 * fp1[1] - fp2[1]) / (12.0 * fd_step)

    vjp_dir_core = float(
        np.dot(vjp_core["pulse_params"], dir_pulse)
        + vjp_core["e_budget"] * dir_ebudget
        + vjp_core["f_lim"] * dir_flim
    )
    vjp_dir_lawson = float(
        np.dot(vjp_lawson["pulse_params"], dir_pulse)
        + vjp_lawson["e_budget"] * dir_ebudget
        + vjp_lawson["f_lim"] * dir_flim
    )

    jvp_core_val = float(jvp_out["core_temperature"])
    jvp_lawson_val = float(jvp_out["lawson_integral"])

    jvp_core_err = abs(jvp_core_val - fd4_core) / abs(fd4_core)
    vjp_core_err = abs(vjp_dir_core - fd4_core) / abs(fd4_core)
    jvp_lawson_err = abs(jvp_lawson_val - fd4_lawson) / abs(fd4_lawson)
    vjp_lawson_err = abs(vjp_dir_lawson - fd4_lawson) / abs(fd4_lawson)

    cotangent_pair = {
        "core_temperature": np.asarray(0.7, dtype=np.float64),
        "lawson_integral": np.asarray(-0.35, dtype=np.float64),
    }
    vjp_pair = vjp(base_inputs, in_keys, out_keys, cotangent_pair)
    lhs_duality = float(
        jvp_core_val * cotangent_pair["core_temperature"]
        + jvp_lawson_val * cotangent_pair["lawson_integral"]
    )
    rhs_duality = float(
        np.dot(vjp_pair["pulse_params"], dir_pulse)
        + vjp_pair["e_budget"] * dir_ebudget
        + vjp_pair["f_lim"] * dir_flim
    )
    duality_err = abs(lhs_duality - rhs_duality) / max(abs(lhs_duality), 1e-30)

    max_fd4_err = max(jvp_core_err, vjp_core_err, jvp_lawson_err, vjp_lawson_err)
    return AdjointVerificationReport(
        jvp_core_temp_rel_error=jvp_core_err,
        vjp_core_temp_rel_error=vjp_core_err,
        jvp_lawson_rel_error=jvp_lawson_err,
        vjp_lawson_rel_error=vjp_lawson_err,
        jvp_vjp_duality_rel_error=duality_err,
        max_fd4_relative_error=max_fd4_err,
        threshold=ADJOINT_FD4_THRESHOLD,
        passed=(max_fd4_err < ADJOINT_FD4_THRESHOLD) and (duality_err < 1e-13),
    )


def _locate_hard_limiter_kink(
    cfg: TransportConfig,
    theta_origin: jax.Array,
    ray_dir: jax.Array,
) -> tuple[float, float, float]:
    """Vectorized scan along a pulse perturbation ray to quantify hard-min kink AD vs FD mismatch."""
    eps_kink = 2e-4
    alphas = jnp.linspace(-1.5, 1.5, 121, dtype=jnp.float64)

    def val_hard(th: jax.Array) -> jax.Array:
        return simulate_transport(th, cfg, limiter="hard", dtype=jnp.float64)["lawson_integral"]

    grad_hard = jax.grad(val_hard)

    def single_alpha_err(alpha: jax.Array) -> jax.Array:
        th_a = theta_origin + alpha * ray_dir
        ad_slope = jnp.dot(grad_hard(th_a), ray_dir)
        fd_slope = (val_hard(th_a + eps_kink * ray_dir) - val_hard(th_a - eps_kink * ray_dir)) / (
            2.0 * eps_kink
        )
        return jnp.abs(ad_slope - fd_slope) / jnp.maximum(jnp.abs(fd_slope), 1e-12)

    errs = np.asarray(jax.jit(jax.vmap(single_alpha_err))(alphas), dtype=np.float64)
    best_idx = int(np.argmax(errs))
    best_alpha = float(alphas[best_idx])
    max_hard_err = float(errs[best_idx])

    val_larsen = jax.jit(
        lambda th: simulate_transport(th, cfg, limiter="larsen", dtype=jnp.float64)["lawson_integral"]
    )
    grad_larsen = jax.jit(jax.grad(val_larsen))

    th_best = theta_origin + jnp.asarray(best_alpha, dtype=jnp.float64) * ray_dir
    ad_larsen = float(jnp.dot(grad_larsen(th_best), ray_dir))
    eps_fd4 = 5e-5
    fd4_larsen = float(
        (
            val_larsen(th_best - 2.0 * eps_fd4 * ray_dir)
            - 8.0 * val_larsen(th_best - eps_fd4 * ray_dir)
            + 8.0 * val_larsen(th_best + eps_fd4 * ray_dir)
            - val_larsen(th_best + 2.0 * eps_fd4 * ray_dir)
        )
        / (12.0 * eps_fd4)
    )
    larsen_err = abs(ad_larsen - fd4_larsen) / max(abs(fd4_larsen), 1e-12)
    return best_alpha, max_hard_err, larsen_err


def run_failure_mode_and_pulse_shaping_benchmark(
    config: TransportConfig | None = None,
) -> FailureAndOptimizationReport:
    """Run Gate 3 kink/float32 failure analysis and L-BFGS-B inverse pulse-shaping."""
    cfg = TransportConfig() if config is None else config
    theta0 = jnp.zeros((8,), dtype=jnp.float64)
    ray_dir = jnp.array([-0.30, 0.55, 0.45, -0.25, -0.25, -0.20, -0.35, 0.35], dtype=jnp.float64)
    ray_dir = ray_dir / jnp.linalg.norm(ray_dir)

    # 3A. Hard-min flux limiter kink corruption vs smooth Larsen.
    kink_alpha, hard_kink_err, larsen_kink_err = _locate_hard_limiter_kink(cfg, theta0, ray_dir)

    # 3B. Single-precision float32 forward illusion vs VJP & energy conservation corruption
    # on a high-contrast ICF pre-heat foot + main drive pulse configuration.
    theta_contrast64 = jnp.array(
        [-6.5, -1.0, 2.5, -1.5, -2.5, -3.0, -0.5, 0.5],
        dtype=jnp.float64,
    )
    theta_contrast32 = theta_contrast64.astype(jnp.float32)

    res64_contrast = simulate_transport(theta_contrast64, cfg, limiter="larsen", dtype=jnp.float64)
    res32_contrast = simulate_transport(theta_contrast32, cfg, limiter="larsen", dtype=jnp.float32)

    fwd_l2_diff = float(
        jnp.linalg.norm(
            res32_contrast["final_temperature"].astype(jnp.float64) - res64_contrast["final_temperature"]
        )
        / jnp.linalg.norm(res64_contrast["final_temperature"])
    )
    f32_energy_err = float(res32_contrast["relative_energy_error"])
    f64_energy_err = float(res64_contrast["relative_energy_error"])

    grad64_fn = jax.jit(
        jax.grad(
            lambda th: simulate_transport(th, cfg, limiter="larsen", dtype=jnp.float64)["lawson_integral"]
        )
    )
    grad32_fn = jax.jit(
        jax.grad(
            lambda th: simulate_transport(th, cfg, limiter="larsen", dtype=jnp.float32)["lawson_integral"]
        )
    )
    g64 = grad64_fn(theta_contrast64)
    g32 = grad32_fn(theta_contrast32).astype(jnp.float64)
    foot_vjp_rel_err = float(jnp.abs(g32[0] - g64[0]) / jnp.maximum(jnp.abs(g64[0]), 1e-30))

    h32 = 1e-4
    val32_fn = jax.jit(
        lambda th: simulate_transport(th, cfg, limiter="larsen", dtype=jnp.float32)["lawson_integral"]
    )
    ray32 = ray_dir.astype(jnp.float32)
    fd32_slope = (
        float(val32_fn(theta_contrast32 + jnp.float32(h32) * ray32))
        - float(val32_fn(theta_contrast32 - jnp.float32(h32) * ray32))
    ) / (2.0 * h32)
    exact_slope64 = float(jnp.dot(g64, ray_dir))
    f32_fd_rel_err = abs(fd32_slope - exact_slope64) / abs(exact_slope64)

    # 3C. Inverse pulse-shaping optimization with L-BFGS-B and exact float64 jax.value_and_grad.
    base_res = simulate_transport(theta0, cfg, limiter="larsen", dtype=jnp.float64)

    loss_and_grad = jax.jit(
        jax.value_and_grad(
            lambda th: -simulate_transport(th, cfg, limiter="larsen", dtype=jnp.float64)["lawson_integral"]
        )
    )

    def scipy_objective(x_np: np.ndarray) -> tuple[float, np.ndarray]:
        val, grad = loss_and_grad(jnp.asarray(x_np, dtype=jnp.float64))
        return float(val), np.asarray(grad, dtype=np.float64)

    k_temporal = theta0.shape[0] - 2
    bounds = [(-3.0, 3.0)] * k_temporal + [(-2.5, 2.5), (-2.5, 2.5)]
    opt_result = minimize(
        scipy_objective,
        np.zeros((theta0.shape[0],), dtype=np.float64),
        method="L-BFGS-B",
        jac=True,
        bounds=bounds,
        options={"gtol": 1e-9, "ftol": 1e-12, "maxiter": 100},
    )

    theta_opt = jnp.asarray(opt_result.x, dtype=jnp.float64)
    opt_res = simulate_transport(theta_opt, cfg, limiter="larsen", dtype=jnp.float64)

    base_lawson = float(base_res["lawson_integral"])
    opt_lawson = float(opt_res["lawson_integral"])
    gain_ratio = opt_lawson / base_lawson
    opt_energy_err = float(opt_res["relative_energy_error"])
    dep_base = float(base_res["deposited_energy"])
    dep_opt = float(opt_res["deposited_energy"])
    budget_drift = abs(dep_opt - cfg.e_budget) / cfg.e_budget

    opt_weights = [float(w) for w in np.asarray(jax.nn.softmax(theta_opt[:k_temporal]), dtype=np.float64)]

    passed = (
        hard_kink_err > 1e-4
        and larsen_kink_err < ADJOINT_FD4_THRESHOLD
        and f32_energy_err > 1e5 * f64_energy_err
        and bool(opt_result.success)
        and gain_ratio > 5.0
        and opt_energy_err < CONSERVATION_THRESHOLD
        and budget_drift < CONSERVATION_THRESHOLD
    )

    return FailureAndOptimizationReport(
        kink_alpha=kink_alpha,
        hard_limiter_kink_rel_error=hard_kink_err,
        smooth_larsen_at_kink_rel_error=larsen_kink_err,
        float32_forward_profile_rel_l2_diff=fwd_l2_diff,
        float32_energy_rel_error=f32_energy_err,
        float64_energy_rel_error=f64_energy_err,
        float32_foot_vjp_rel_error=foot_vjp_rel_err,
        float32_fd_check_rel_error=f32_fd_rel_err,
        baseline_core_temperature_kev=float(base_res["core_temperature"]),
        optimized_core_temperature_kev=float(opt_res["core_temperature"]),
        baseline_lawson_integral=base_lawson,
        optimized_lawson_integral=opt_lawson,
        lawson_gain_ratio=gain_ratio,
        deposited_energy_baseline=dep_base,
        deposited_energy_optimized=dep_opt,
        optimized_energy_rel_error=opt_energy_err,
        optimized_max_flux_ratio=float(opt_res["max_flux_ratio"]),
        optimizer_iterations=int(opt_result.nit),
        optimizer_converged=bool(opt_result.success),
        optimized_temporal_weights=opt_weights,
        passed=passed,
    )


def run_full_audit(config: TransportConfig | None = None) -> AuditReport:
    """Execute all three quantitative verification gates and return a structured report."""
    g1 = verify_energy_conservation_gate(config)
    g2 = verify_adjoint_accuracy_gate(config)
    g3 = run_failure_mode_and_pulse_shaping_benchmark(config)
    return AuditReport(
        gate1_conservation=g1,
        gate2_adjoints=g2,
        gate3_benchmark=g3,
        all_passed=(g1.passed and g2.passed and g3.passed),
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint running all three quantitative verification gates."""
    parser = argparse.ArgumentParser(
        description=(
            "Run conservative 1D spherical fusion transport verification gates "
            "and inverse pulse-shaping benchmark."
        )
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit the complete audit report as formatted JSON.",
    )
    args = parser.parse_args(argv)

    report = run_full_audit()
    if args.json:
        print(json.dumps(asdict(report), indent=2))
    else:
        g1 = report.gate1_conservation
        g2 = report.gate2_adjoints
        g3 = report.gate3_benchmark
        g1_tag = "PASS" if g1.passed else "FAIL"
        g2_tag = "PASS" if g2.passed else "FAIL"
        g3_tag = "PASS" if g3.passed else "FAIL"
        print("=== Gate 1: Discrete Spherical Energy Conservation (float64) ===")
        print(f"  Isolated hotspot relaxation rel error : {g1.isolated_relaxation_rel_error:.3e}")
        print(f"  Driven Marshak Larsen rel error       : {g1.driven_larsen_rel_error:.3e}")
        print(f"  Driven saturated pulse rel error      : {g1.driven_saturated_rel_error:.3e}")
        print(f"  Driven hard-min pulse rel error       : {g1.driven_hard_rel_error:.3e}")
        print(
            f"  Max relative error (< {g1.threshold:.0e})          : {g1.max_relative_error:.3e} [{g1_tag}]"
        )
        print()
        print("=== Gate 2: Exact JVP & VJP vs 4th-Order Central Differences ===")
        print(f"  JVP core_temperature rel error        : {g2.jvp_core_temp_rel_error:.3e}")
        print(f"  VJP core_temperature rel error        : {g2.vjp_core_temp_rel_error:.3e}")
        print(f"  JVP lawson_integral rel error         : {g2.jvp_lawson_rel_error:.3e}")
        print(f"  VJP lawson_integral rel error         : {g2.vjp_lawson_rel_error:.3e}")
        print(f"  <JVP(v), u> vs <v, VJP(u)> duality    : {g2.jvp_vjp_duality_rel_error:.3e}")
        print(
            f"  Max FD4 rel error (< {g2.threshold:.0e})           : "
            f"{g2.max_fd4_relative_error:.3e} [{g2_tag}]"
        )
        print()
        print("=== Gate 3: Adjoint Failure Modes & L-BFGS-B Pulse Shaping ===")
        print(
            f"  Hard-min kink VJP vs FD rel error     : "
            f"{g3.hard_limiter_kink_rel_error:.3e} (alpha = {g3.kink_alpha:.4f})"
        )
        print(f"  Smooth Larsen VJP vs FD at same point : {g3.smooth_larsen_at_kink_rel_error:.3e}")
        print(f"  float32 forward T(r) rel L2 diff      : {g3.float32_forward_profile_rel_l2_diff:.3e}")
        print(
            f"  float32 spherical energy rel error    : "
            f"{g3.float32_energy_rel_error:.3e} (vs float64 {g3.float64_energy_rel_error:.3e})"
        )
        print(f"  float32 foot-channel VJP rel error    : {g3.float32_foot_vjp_rel_error:.3e}")
        print(f"  float32 FD gradient check rel error   : {g3.float32_fd_check_rel_error:.3e}")
        print(
            f"  L-BFGS-B hotspot core T (keV)         : "
            f"{g3.baseline_core_temperature_kev:.4f} -> {g3.optimized_core_temperature_kev:.4f}"
        )
        print(
            f"  L-BFGS-B Lawson confinement integral  : "
            f"{g3.baseline_lawson_integral:.4f} -> {g3.optimized_lawson_integral:.4f} "
            f"({g3.lawson_gain_ratio:.2f}x)"
        )
        print(
            f"  Fixed driver energy budget (dep)      : "
            f"{g3.deposited_energy_baseline:.12f} -> {g3.deposited_energy_optimized:.12f}"
        )
        print(f"  Optimized pulse energy rel error      : {g3.optimized_energy_rel_error:.3e}")
        print(f"  Optimized peak |q_SH| / q_FS          : {g3.optimized_max_flux_ratio:.2f}")
        weights_str = ", ".join(f"{w:.4f}" for w in g3.optimized_temporal_weights)
        print(f"  Optimized temporal basis weights      : [{weights_str}]")
        print(f"  Gate 3 status                         : [{g3_tag}]")

    return 0 if report.all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
