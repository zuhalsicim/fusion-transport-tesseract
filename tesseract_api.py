# Copyright 2026 Zuhal Karadavut
# SPDX-License-Identifier: Apache-2.0

"""Top-level `tesseract-core` entrypoint re-exporting the differentiable fusion transport API."""

from fusion_transport_tesseract.tesseract_api import (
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
    "DIFFERENTIABLE_INPUTS",
    "DIFFERENTIABLE_OUTPUTS",
    "HAS_TESSERACT_CORE",
    "InputSchema",
    "OutputSchema",
    "abstract_eval",
    "apply",
    "jacobian",
    "jacobian_vector_product",
    "jvp",
    "vector_jacobian_product",
    "vjp",
]
