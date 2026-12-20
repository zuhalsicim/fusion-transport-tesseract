# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Verification gate tests covering conservation, JVP/VJP accuracy, and pulse shaping."""

from __future__ import annotations

import json

import pytest

from fusion_transport_tesseract.audit import (
    ADJOINT_FD4_THRESHOLD,
    CONSERVATION_THRESHOLD,
    main,
    run_full_audit,
)


def test_three_quantitative_verification_gates_and_cli(
    capsys: pytest.CaptureFixture[str],
) -> None:
    report = run_full_audit()
    assert report.all_passed

    g1 = report.gate1_conservation
    assert g1.passed
    assert g1.max_relative_error < CONSERVATION_THRESHOLD
    assert g1.isolated_relaxation_rel_error < CONSERVATION_THRESHOLD
    assert g1.driven_larsen_rel_error < CONSERVATION_THRESHOLD
    assert g1.driven_saturated_rel_error < CONSERVATION_THRESHOLD

    g2 = report.gate2_adjoints
    assert g2.passed
    assert g2.jvp_core_temp_rel_error < ADJOINT_FD4_THRESHOLD
    assert g2.vjp_core_temp_rel_error < ADJOINT_FD4_THRESHOLD
    assert g2.jvp_lawson_rel_error < ADJOINT_FD4_THRESHOLD
    assert g2.vjp_lawson_rel_error < ADJOINT_FD4_THRESHOLD
    assert g2.jvp_vjp_duality_rel_error < 1e-13

    g3 = report.gate3_benchmark
    assert g3.passed
    assert g3.hard_limiter_kink_rel_error > 1e-4
    assert g3.smooth_larsen_at_kink_rel_error < ADJOINT_FD4_THRESHOLD
    assert g3.float32_forward_profile_rel_l2_diff < 1e-4
    assert g3.float32_energy_rel_error > 1e5 * g3.float64_energy_rel_error
    assert g3.optimizer_converged
    assert g3.lawson_gain_ratio > 5.0
    assert g3.optimized_core_temperature_kev > 1.8 * g3.baseline_core_temperature_kev
    assert abs(g3.deposited_energy_optimized - g3.deposited_energy_baseline) < 1e-12
    assert g3.optimized_energy_rel_error < CONSERVATION_THRESHOLD

    rc = main(["--json"])
    assert rc == 0
    captured = capsys.readouterr().out
    parsed = json.loads(captured)
    assert parsed["all_passed"] is True
