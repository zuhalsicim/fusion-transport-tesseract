# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Pasteur Labs Tesseract-compatible differentiable interface for 1D spherical fusion transport.

Exposes Pydantic v2 schemas (`InputSchema`, `OutputSchema`) and autodiff endpoints
(`apply`, `jacobian`, `jvp`, `vjp`, `jacobian_vector_product`, `vector_jacobian_product`,
and `abstract_eval`) following `pasteurlabs/tesseract-core` conventions.

Works both standalone in pure Python + JAX + Pydantic and as a drop-in
`tesseract_api.py` module when `tesseract-core` is installed.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from functools import lru_cache
from typing import TYPE_CHECKING, Annotated, Any, Literal, Self

import jax
import jax.numpy as jnp
import numpy as np
import numpy.typing as npt
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    model_validator,
)

from fusion_transport_tesseract.solver import (
    LimiterKind,
    TransportConfig,
    simulate_transport,
)

jax.config.update("jax_enable_x64", True)  # type: ignore[no-untyped-call]

FloatArray = npt.NDArray[np.float64]


def _coerce_float64_scalar(value: Any) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 0:
        raise ValueError(f"Expected a 0D scalar value, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Scalar value must be finite.")
    return arr


def _coerce_float64_vector(value: Any) -> FloatArray:
    arr = np.asarray(value, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"Expected a 1D vector array, got shape {arr.shape}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Vector entries must be finite.")
    return arr


def _serialize_scalar(value: FloatArray) -> float:
    return float(np.asarray(value, dtype=np.float64).item())


def _serialize_vector(value: FloatArray) -> list[float]:
    return [float(x) for x in np.asarray(value, dtype=np.float64).tolist()]


if TYPE_CHECKING:
    type DiffFloat64Scalar = FloatArray | float
    type DiffFloat64Vector = FloatArray
    type PlainFloat64Scalar = FloatArray | float
    HAS_TESSERACT_CORE: bool = False
else:
    try:
        from tesseract_core.runtime import (
            Array as _TesseractArray,
        )
        from tesseract_core.runtime import (
            Differentiable as _TesseractDifferentiable,
        )
        from tesseract_core.runtime import (
            Float64 as _TesseractFloat64,
        )

        DiffFloat64Scalar = _TesseractDifferentiable[_TesseractFloat64]
        DiffFloat64Vector = _TesseractDifferentiable[_TesseractArray[(None,), _TesseractFloat64]]
        PlainFloat64Scalar = _TesseractFloat64
        HAS_TESSERACT_CORE = True
    except ImportError:
        DiffFloat64Scalar = Annotated[
            FloatArray,
            BeforeValidator(_coerce_float64_scalar),
            PlainSerializer(_serialize_scalar, return_type=float, when_used="json"),
        ]
        DiffFloat64Vector = Annotated[
            FloatArray,
            BeforeValidator(_coerce_float64_vector),
            PlainSerializer(_serialize_vector, return_type=list[float], when_used="json"),
        ]
        PlainFloat64Scalar = Annotated[
            FloatArray,
            BeforeValidator(_coerce_float64_scalar),
            PlainSerializer(_serialize_scalar, return_type=float, when_used="json"),
        ]
        HAS_TESSERACT_CORE = False

DIFFERENTIABLE_INPUTS: frozenset[str] = frozenset(
    {"pulse_params", "initial_temperature", "e_budget", "f_lim"}
)
DIFFERENTIABLE_OUTPUTS: frozenset[str] = frozenset(
    {"final_temperature", "core_temperature", "lawson_integral", "radiated_energy"}
)


class InputSchema(BaseModel):
    """Typed inputs for the 1D spherical electron thermal transport Tesseract."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    pulse_params: DiffFloat64Vector = Field(
        default_factory=lambda: np.zeros((8,), dtype=np.float64),
        description=(
            "1D vector of length K + 2 containing K temporal Gaussian basis logits "
            "followed by 2 outer-corona radial absorption logits (center and width)."
        ),
    )
    initial_temperature: DiffFloat64Vector = Field(
        default_factory=lambda: np.full((48,), 0.12, dtype=np.float64),
        description="Initial radial electron temperature profile T(r, 0) in keV across spherical shells.",
    )
    e_budget: DiffFloat64Scalar = Field(
        default_factory=lambda: np.asarray(10.0, dtype=np.float64),
        description="Total injected driver pulse energy budget across the spherical domain.",
    )
    f_lim: DiffFloat64Scalar = Field(
        default_factory=lambda: np.asarray(0.06, dtype=np.float64),
        description="Dimensionless free-streaming electron flux-limiter multiplier.",
    )
    n_steps: int = Field(
        default=96,
        ge=4,
        description="Number of Crank-Nicolson time steps over [0, t_final].",
    )
    r_max: float = Field(
        default=1.0,
        gt=0.0,
        description="Outer spherical capsule radius R (in 100 um reference units).",
    )
    t_final: float = Field(
        default=1.0,
        gt=0.0,
        description="Pulse integration horizon (in 1 ns reference units).",
    )
    kappa0: float = Field(
        default=0.95,
        gt=0.0,
        description="Spitzer-Harm thermal conductivity prefactor.",
    )
    alpha_fs: float = Field(
        default=22.0,
        gt=0.0,
        description="Free-streaming thermal velocity prefactor.",
    )
    c_brem: float = Field(
        default=0.65,
        ge=0.0,
        description="Optically thin bremsstrahlung volumetric loss prefactor.",
    )
    larsen_p: float = Field(
        default=2.0,
        gt=0.0,
        description="Smooth L_p / Larsen flux-limiter exponent p.",
    )
    limiter: Literal["larsen", "hard"] = Field(
        default="larsen",
        description="Flux-limiting law: smooth 'larsen' L_p limiter or non-smooth 'hard' min limiter.",
    )

    @model_validator(mode="after")
    def _validate_physical_inputs(self) -> Self:
        if self.pulse_params.shape[0] < 3:
            raise ValueError(
                f"pulse_params must contain at least 3 entries (K >= 1 temporal + 2 radial), "
                f"got {self.pulse_params.shape[0]}."
            )
        if self.initial_temperature.shape[0] < 8:
            raise ValueError(
                f"initial_temperature must contain at least 8 radial shells, "
                f"got {self.initial_temperature.shape[0]}."
            )
        if np.any(self.initial_temperature <= 0.0):
            raise ValueError("initial_temperature must be strictly positive in every radial shell.")
        if float(self.e_budget) < 0.0:
            raise ValueError("e_budget must be non-negative.")
        if float(self.f_lim) <= 0.0:
            raise ValueError("f_lim must be strictly positive.")
        return self


class OutputSchema(BaseModel):
    """Typed differentiable outputs and conservation diagnostics."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    final_temperature: DiffFloat64Vector = Field(
        description="Final radial electron temperature profile T(r, t_final) in keV."
    )
    core_temperature: DiffFloat64Scalar = Field(
        description="Volume-weighted hotspot core electron temperature at t_final in keV."
    )
    lawson_integral: DiffFloat64Scalar = Field(
        description="Stagnation-window volume-averaged (n_e * T)^2 hotspot confinement integral."
    )
    radiated_energy: DiffFloat64Scalar = Field(
        description="Total bremsstrahlung energy radiated over [0, t_final]."
    )
    relative_energy_error: PlainFloat64Scalar = Field(
        description="Discrete spherical energy conservation residual normalized by total energy."
    )
    max_flux_ratio: PlainFloat64Scalar = Field(
        description="Peak classical-to-free-streaming flux ratio max(|q_SH| / q_FS)."
    )


def _static_config_and_limiter(inputs: InputSchema) -> tuple[TransportConfig, LimiterKind]:
    """Extract hashable non-differentiable static configuration for JAX JIT caching."""
    cfg = TransportConfig(
        n_cells=int(inputs.initial_temperature.shape[0]),
        n_steps=int(inputs.n_steps),
        r_max=float(inputs.r_max),
        t_final=float(inputs.t_final),
        kappa0=float(inputs.kappa0),
        alpha_fs=float(inputs.alpha_fs),
        c_brem=float(inputs.c_brem),
        larsen_p=float(inputs.larsen_p),
    )
    return cfg, inputs.limiter


def _dynamic_jax_inputs(inputs: InputSchema) -> dict[str, jax.Array]:
    return {
        "pulse_params": jnp.asarray(inputs.pulse_params, dtype=jnp.float64),
        "initial_temperature": jnp.asarray(inputs.initial_temperature, dtype=jnp.float64),
        "e_budget": jnp.asarray(inputs.e_budget, dtype=jnp.float64),
        "f_lim": jnp.asarray(inputs.f_lim, dtype=jnp.float64),
    }


@lru_cache(maxsize=32)
def _compiled_forward(
    cfg: TransportConfig,
    limiter: LimiterKind,
) -> Callable[[dict[str, jax.Array]], dict[str, jax.Array]]:
    def forward_fn(dyn: dict[str, jax.Array]) -> dict[str, jax.Array]:
        res = simulate_transport(
            dyn["pulse_params"],
            cfg,
            limiter=limiter,
            initial_temperature=dyn["initial_temperature"],
            e_budget=dyn["e_budget"],
            f_lim=dyn["f_lim"],
            dtype=jnp.float64,
        )
        return {
            "final_temperature": res["final_temperature"],
            "core_temperature": res["core_temperature"],
            "lawson_integral": res["lawson_integral"],
            "radiated_energy": res["radiated_energy"],
            "relative_energy_error": res["relative_energy_error"],
            "max_flux_ratio": res["max_flux_ratio"],
        }

    return jax.jit(forward_fn)


def _validate_ad_keys(in_keys: set[str], out_keys: set[str]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    if not in_keys:
        raise ValueError("Differentiation input set must be non-empty.")
    if not out_keys:
        raise ValueError("Differentiation output set must be non-empty.")
    unknown_in = in_keys - DIFFERENTIABLE_INPUTS
    if unknown_in:
        raise ValueError(
            f"Unsupported differentiable input keys {sorted(unknown_in)}. "
            f"Allowed: {sorted(DIFFERENTIABLE_INPUTS)}."
        )
    unknown_out = out_keys - DIFFERENTIABLE_OUTPUTS
    if unknown_out:
        raise ValueError(
            f"Unsupported differentiable output keys {sorted(unknown_out)}. "
            f"Allowed: {sorted(DIFFERENTIABLE_OUTPUTS)}."
        )
    return tuple(sorted(in_keys)), tuple(sorted(out_keys))


@lru_cache(maxsize=64)
def _compiled_jacobian(
    cfg: TransportConfig,
    limiter: LimiterKind,
    in_keys: tuple[str, ...],
    out_keys: tuple[str, ...],
) -> Callable[[dict[str, jax.Array], dict[str, jax.Array]], dict[str, dict[str, jax.Array]]]:
    forward_fn = _compiled_forward(cfg, limiter)

    def jac_fn(
        active_in: dict[str, jax.Array],
        frozen_in: dict[str, jax.Array],
    ) -> dict[str, dict[str, jax.Array]]:
        def sub_fn(act: dict[str, jax.Array]) -> dict[str, jax.Array]:
            merged = {**frozen_in, **act}
            out = forward_fn(merged)
            return {k: out[k] for k in out_keys}

        result: dict[str, dict[str, jax.Array]] = jax.jacrev(sub_fn)(active_in)
        return result

    return jax.jit(jac_fn)


@lru_cache(maxsize=64)
def _compiled_jvp(
    cfg: TransportConfig,
    limiter: LimiterKind,
    in_keys: tuple[str, ...],
    out_keys: tuple[str, ...],
) -> Callable[
    [dict[str, jax.Array], dict[str, jax.Array], dict[str, jax.Array]],
    dict[str, jax.Array],
]:
    forward_fn = _compiled_forward(cfg, limiter)

    def jvp_fn(
        active_in: dict[str, jax.Array],
        frozen_in: dict[str, jax.Array],
        tangents: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        def sub_fn(act: dict[str, jax.Array]) -> dict[str, jax.Array]:
            merged = {**frozen_in, **act}
            out = forward_fn(merged)
            return {k: out[k] for k in out_keys}

        _, tangent_out = jax.jvp(sub_fn, (active_in,), (tangents,))
        result: dict[str, jax.Array] = tangent_out
        return result

    return jax.jit(jvp_fn)


@lru_cache(maxsize=64)
def _compiled_vjp(
    cfg: TransportConfig,
    limiter: LimiterKind,
    in_keys: tuple[str, ...],
    out_keys: tuple[str, ...],
) -> Callable[
    [dict[str, jax.Array], dict[str, jax.Array], dict[str, jax.Array]],
    dict[str, jax.Array],
]:
    forward_fn = _compiled_forward(cfg, limiter)

    def vjp_fn(
        active_in: dict[str, jax.Array],
        frozen_in: dict[str, jax.Array],
        cotangents: dict[str, jax.Array],
    ) -> dict[str, jax.Array]:
        def sub_fn(act: dict[str, jax.Array]) -> dict[str, jax.Array]:
            merged = {**frozen_in, **act}
            out = forward_fn(merged)
            return {k: out[k] for k in out_keys}

        _, pullback = jax.vjp(sub_fn, active_in)
        cotangent_in: dict[str, jax.Array] = pullback(cotangents)[0]
        return cotangent_in

    return jax.jit(vjp_fn)


def apply(inputs: InputSchema) -> OutputSchema:
    """Run forward conservative spherical electron thermal transport."""
    cfg, limiter = _static_config_and_limiter(inputs)
    dyn = _dynamic_jax_inputs(inputs)
    out = _compiled_forward(cfg, limiter)(dyn)
    return OutputSchema(
        final_temperature=np.asarray(out["final_temperature"], dtype=np.float64),
        core_temperature=np.asarray(out["core_temperature"], dtype=np.float64),
        lawson_integral=np.asarray(out["lawson_integral"], dtype=np.float64),
        radiated_energy=np.asarray(out["radiated_energy"], dtype=np.float64),
        relative_energy_error=np.asarray(out["relative_energy_error"], dtype=np.float64),
        max_flux_ratio=np.asarray(out["max_flux_ratio"], dtype=np.float64),
    )


def jacobian(
    inputs: InputSchema,
    jac_inputs: set[str],
    jac_outputs: set[str],
) -> dict[str, dict[str, FloatArray]]:
    """Compute nested Jacobian mapping `{output_name: {input_name: array}}` in float64."""
    in_keys, out_keys = _validate_ad_keys(jac_inputs, jac_outputs)
    cfg, limiter = _static_config_and_limiter(inputs)
    dyn = _dynamic_jax_inputs(inputs)
    active_in = {k: dyn[k] for k in in_keys}
    frozen_in = {k: v for k, v in dyn.items() if k not in active_in}
    raw = _compiled_jacobian(cfg, limiter, in_keys, out_keys)(active_in, frozen_in)
    return {
        out_k: {in_k: np.asarray(raw[out_k][in_k], dtype=np.float64) for in_k in in_keys}
        for out_k in out_keys
    }


def jvp(
    inputs: InputSchema,
    jvp_inputs: set[str],
    jvp_outputs: set[str],
    tangent_vector: Mapping[str, Any],
) -> dict[str, FloatArray]:
    """Compute forward-mode Jacobian-vector product for the requested outputs."""
    in_keys, out_keys = _validate_ad_keys(jvp_inputs, jvp_outputs)
    if set(tangent_vector.keys()) != set(in_keys):
        raise ValueError(
            f"tangent_vector keys {sorted(tangent_vector.keys())} must match jvp_inputs {list(in_keys)}."
        )
    cfg, limiter = _static_config_and_limiter(inputs)
    dyn = _dynamic_jax_inputs(inputs)
    active_in = {k: dyn[k] for k in in_keys}
    frozen_in = {k: v for k, v in dyn.items() if k not in active_in}

    tangents: dict[str, jax.Array] = {}
    for k in in_keys:
        t_arr = jnp.asarray(tangent_vector[k], dtype=jnp.float64)
        if t_arr.shape != active_in[k].shape:
            raise ValueError(f"Tangent for '{k}' has shape {t_arr.shape}, expected {active_in[k].shape}.")
        tangents[k] = t_arr

    raw = _compiled_jvp(cfg, limiter, in_keys, out_keys)(active_in, frozen_in, tangents)
    return {k: np.asarray(raw[k], dtype=np.float64) for k in out_keys}


def vjp(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: Mapping[str, Any],
) -> dict[str, FloatArray]:
    """Compute reverse-mode vector-Jacobian product for the requested inputs."""
    in_keys, out_keys = _validate_ad_keys(vjp_inputs, vjp_outputs)
    if set(cotangent_vector.keys()) != set(out_keys):
        raise ValueError(
            f"cotangent_vector keys {sorted(cotangent_vector.keys())} must match "
            f"vjp_outputs {list(out_keys)}."
        )
    cfg, limiter = _static_config_and_limiter(inputs)
    dyn = _dynamic_jax_inputs(inputs)
    active_in = {k: dyn[k] for k in in_keys}
    frozen_in = {k: v for k, v in dyn.items() if k not in active_in}

    expected_out_shapes: dict[str, tuple[int, ...]] = {
        "final_temperature": (cfg.n_cells,),
        "core_temperature": (),
        "lawson_integral": (),
        "radiated_energy": (),
    }
    cotangents: dict[str, jax.Array] = {}
    for k in out_keys:
        c_arr = jnp.asarray(cotangent_vector[k], dtype=jnp.float64)
        if c_arr.shape != expected_out_shapes[k]:
            raise ValueError(
                f"Cotangent for '{k}' has shape {c_arr.shape}, expected {expected_out_shapes[k]}."
            )
        cotangents[k] = c_arr

    raw = _compiled_vjp(cfg, limiter, in_keys, out_keys)(active_in, frozen_in, cotangents)
    return {k: np.asarray(raw[k], dtype=np.float64) for k in in_keys}


def jacobian_vector_product(
    inputs: InputSchema,
    jvp_inputs: set[str],
    jvp_outputs: set[str],
    tangent_vector: dict[str, Any],
) -> dict[str, FloatArray]:
    """Official `tesseract-core` endpoint name delegating to `jvp`."""
    return jvp(inputs, jvp_inputs, jvp_outputs, tangent_vector)


def vector_jacobian_product(
    inputs: InputSchema,
    vjp_inputs: set[str],
    vjp_outputs: set[str],
    cotangent_vector: dict[str, Any],
) -> dict[str, FloatArray]:
    """Official `tesseract-core` endpoint name delegating to `vjp`."""
    return vjp(inputs, vjp_inputs, vjp_outputs, cotangent_vector)


def abstract_eval(abstract_inputs: Any) -> dict[str, dict[str, Any]]:
    """Evaluate output array shapes and dtypes from abstract input metadata."""
    if isinstance(abstract_inputs, BaseModel):
        payload = abstract_inputs.model_dump()
    elif isinstance(abstract_inputs, Mapping):
        payload = dict(abstract_inputs)
    else:
        raise TypeError("abstract_inputs must be a Pydantic BaseModel or Mapping.")

    init_temp = payload.get("initial_temperature")
    if init_temp is None:
        raise ValueError("abstract_inputs must include 'initial_temperature'.")
    if isinstance(init_temp, Mapping) and "shape" in init_temp:
        shape_tuple = tuple(int(dim) for dim in init_temp["shape"])
    elif isinstance(init_temp, np.ndarray | jax.Array):
        shape_tuple = tuple(int(dim) for dim in init_temp.shape)
    else:
        arr = np.asarray(init_temp)
        shape_tuple = tuple(int(dim) for dim in arr.shape)

    if len(shape_tuple) != 1:
        raise ValueError(f"initial_temperature must be 1D, got shape {shape_tuple}.")
    n_cells = shape_tuple[0]

    scalar_spec: dict[str, Any] = {"shape": (), "dtype": "float64"}
    return {
        "final_temperature": {"shape": (n_cells,), "dtype": "float64"},
        "core_temperature": dict(scalar_spec),
        "lawson_integral": dict(scalar_spec),
        "radiated_energy": dict(scalar_spec),
        "relative_energy_error": dict(scalar_spec),
        "max_flux_ratio": dict(scalar_spec),
    }
