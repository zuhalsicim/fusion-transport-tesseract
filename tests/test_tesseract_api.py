# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Pasteur Labs Tesseract-compatible schema and AD endpoints."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from fusion_transport_tesseract.tesseract_api import (
    DIFFERENTIABLE_INPUTS,
    DIFFERENTIABLE_OUTPUTS,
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


def test_pydantic_schema_validation_and_json_roundtrip() -> None:
    inp = InputSchema(
        pulse_params=np.linspace(-0.5, 0.5, 8, dtype=np.float64),
        initial_temperature=np.full((32,), 0.15, dtype=np.float64),
        e_budget=8.5,
        f_lim=0.07,
        n_steps=48,
    )
    dumped = inp.model_dump_json()
    restored = InputSchema.model_validate_json(dumped)
    assert np.allclose(restored.pulse_params, inp.pulse_params)
    assert np.allclose(restored.initial_temperature, inp.initial_temperature)
    assert float(restored.e_budget) == pytest.approx(8.5)

    out = apply(restored)
    assert isinstance(out, OutputSchema)
    assert out.final_temperature.shape == (32,)
    assert out.final_temperature.dtype == np.float64
    assert float(out.relative_energy_error) < 1e-13

    out_restored = OutputSchema.model_validate_json(out.model_dump_json())
    assert np.allclose(out_restored.final_temperature, out.final_temperature)

    with pytest.raises(ValidationError):
        InputSchema(pulse_params=np.zeros((2,), dtype=np.float64))
    with pytest.raises(ValidationError):
        InputSchema(initial_temperature=np.full((16,), -0.1, dtype=np.float64))
    with pytest.raises(ValidationError):
        InputSchema(f_lim=0.0)


def test_jacobian_jvp_and_vjp_consistency_across_all_ports() -> None:
    rng = np.random.default_rng(123)
    n_cells = 20
    inp = InputSchema(
        pulse_params=np.array([-0.4, 0.8, 0.5, -0.3, -0.6, 0.2], dtype=np.float64),
        initial_temperature=np.linspace(0.12, 0.20, n_cells, dtype=np.float64),
        e_budget=6.0,
        f_lim=0.06,
        n_steps=32,
    )

    in_keys = set(DIFFERENTIABLE_INPUTS)
    out_keys = set(DIFFERENTIABLE_OUTPUTS)
    jac = jacobian(inp, in_keys, out_keys)

    assert set(jac.keys()) == out_keys
    for out_k in out_keys:
        assert set(jac[out_k].keys()) == in_keys
    assert jac["final_temperature"]["pulse_params"].shape == (n_cells, 6)
    assert jac["final_temperature"]["initial_temperature"].shape == (n_cells, n_cells)
    assert jac["final_temperature"]["e_budget"].shape == (n_cells,)
    assert jac["lawson_integral"]["pulse_params"].shape == (6,)
    assert jac["lawson_integral"]["f_lim"].shape == ()

    tangents = {
        "pulse_params": rng.normal(size=(6,)).astype(np.float64),
        "initial_temperature": 0.01 * rng.normal(size=(n_cells,)).astype(np.float64),
        "e_budget": np.asarray(0.25, dtype=np.float64),
        "f_lim": np.asarray(-0.003, dtype=np.float64),
    }
    cotangents = {
        "final_temperature": rng.normal(size=(n_cells,)).astype(np.float64),
        "core_temperature": np.asarray(0.8, dtype=np.float64),
        "lawson_integral": np.asarray(-0.5, dtype=np.float64),
        "radiated_energy": np.asarray(0.3, dtype=np.float64),
    }

    jvp_res = jacobian_vector_product(inp, in_keys, out_keys, tangents)
    vjp_res = vector_jacobian_product(inp, in_keys, out_keys, cotangents)

    # Verify JVP matches dense Jacobian contraction J @ v for every output port.
    for out_k in out_keys:
        contracted = np.zeros_like(jvp_res[out_k])
        for in_k in in_keys:
            j_block = jac[out_k][in_k]
            t_vec = tangents[in_k]
            if t_vec.ndim == 0:
                contracted = contracted + j_block * t_vec
            else:
                contracted = contracted + np.tensordot(j_block, t_vec, axes=([-1], [0]))
        assert np.allclose(jvp_res[out_k], contracted, rtol=1e-12, atol=1e-13)

    # Verify VJP matches dense Jacobian transpose contraction u^T @ J for every input port.
    for in_k in in_keys:
        contracted_in = np.zeros_like(vjp_res[in_k])
        for out_k in out_keys:
            j_block = jac[out_k][in_k]
            c_vec = cotangents[out_k]
            if c_vec.ndim == 0:
                contracted_in = contracted_in + c_vec * j_block
            else:
                contracted_in = contracted_in + np.tensordot(c_vec, j_block, axes=([0], [0]))
        assert np.allclose(vjp_res[in_k], contracted_in, rtol=1e-12, atol=1e-13)


def test_ad_endpoint_error_handling_and_abstract_eval() -> None:
    inp = InputSchema(n_steps=16)
    with pytest.raises(ValueError, match="non-empty"):
        jacobian(inp, set(), {"lawson_integral"})
    with pytest.raises(ValueError, match="Unsupported differentiable input"):
        jacobian(inp, {"n_steps"}, {"lawson_integral"})
    with pytest.raises(ValueError, match="Unsupported differentiable output"):
        jacobian(inp, {"pulse_params"}, {"max_flux_ratio"})
    with pytest.raises(ValueError, match="must match jvp_inputs"):
        jvp(inp, {"pulse_params"}, {"lawson_integral"}, {})
    with pytest.raises(ValueError, match="has shape"):
        vjp(
            inp,
            {"pulse_params"},
            {"final_temperature"},
            {"final_temperature": np.ones((5,), dtype=np.float64)},
        )

    shapes = abstract_eval({"initial_temperature": {"shape": (48,), "dtype": "float64"}})
    assert shapes["final_temperature"] == {"shape": (48,), "dtype": "float64"}
    assert shapes["lawson_integral"] == {"shape": (), "dtype": "float64"}


def test_root_tesseract_api_entrypoint_module() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    entrypoint = repo_root / "tesseract_api.py"
    assert entrypoint.is_file()

    spec = importlib.util.spec_from_file_location("root_tesseract_api", entrypoint)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    for required_attr in (
        "InputSchema",
        "OutputSchema",
        "apply",
        "jacobian",
        "jvp",
        "vjp",
        "jacobian_vector_product",
        "vector_jacobian_product",
        "abstract_eval",
    ):
        assert hasattr(module, required_attr)
