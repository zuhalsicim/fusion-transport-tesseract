# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Differentiable 1D spherical flux-limited electron thermal transport in float64 JAX."""

import jax

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

from fusion_transport_tesseract.audit import (  # noqa: E402
    ADJOINT_FD4_THRESHOLD,
    CONSERVATION_THRESHOLD,
    AdjointVerificationReport,
    AuditReport,
    EnergyConservationReport,
    FailureAndOptimizationReport,
    run_failure_mode_and_pulse_shaping_benchmark,
    run_full_audit,
    verify_adjoint_accuracy_gate,
    verify_energy_conservation_gate,
)
from fusion_transport_tesseract.solver import (  # noqa: E402
    LimiterKind,
    SphericalGrid,
    TransportConfig,
    build_pulse_source,
    compute_effective_conductivity,
    make_spherical_grid,
    simulate_transport,
    smooth_temperature_floor,
    solve_tridiagonal,
)
from fusion_transport_tesseract.tesseract_api import (  # noqa: E402
    DIFFERENTIABLE_INPUTS,
    DIFFERENTIABLE_OUTPUTS,
    HAS_TESSERACT_CORE,
    InputSchema,
    OutputSchema,
    abstract_eval,
    apply,
    jacobian,
    jacobian_vector_product,
    jvp,
    vector_jacobian_product,
    vjp,
)

__all__ = [
    "ADJOINT_FD4_THRESHOLD",
    "CONSERVATION_THRESHOLD",
    "DIFFERENTIABLE_INPUTS",
    "DIFFERENTIABLE_OUTPUTS",
    "HAS_TESSERACT_CORE",
    "AdjointVerificationReport",
    "AuditReport",
    "EnergyConservationReport",
    "FailureAndOptimizationReport",
    "InputSchema",
    "LimiterKind",
    "OutputSchema",
    "SphericalGrid",
    "TransportConfig",
    "abstract_eval",
    "apply",
    "build_pulse_source",
    "compute_effective_conductivity",
    "jacobian",
    "jacobian_vector_product",
    "jvp",
    "make_spherical_grid",
    "run_failure_mode_and_pulse_shaping_benchmark",
    "run_full_audit",
    "simulate_transport",
    "smooth_temperature_floor",
    "solve_tridiagonal",
    "vector_jacobian_product",
    "verify_adjoint_accuracy_gate",
    "verify_energy_conservation_gate",
    "vjp",
]
