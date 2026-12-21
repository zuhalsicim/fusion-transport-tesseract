> **Archived note:** Active development moved into [invaria v1.1.0](https://github.com/zuhalsicim/invaria) (`invaria.adapters.tesseract` and `physics.thermal_conservation`) and [physdeck v1.1.0](https://github.com/zuhalsicim/physdeck) (`#trace=` failure replay inspector).

# fusion-transport-tesseract

Conservative 1D spherical radial electron thermal transport in `float64` JAX, paired with a [Pasteur Labs Tesseract](https://github.com/pasteurlabs/tesseract-core)-compatible differentiable interface and three quantitative verification gates for inverse pulse shaping.

## Physical Problem and Numerical Failure Modes

In inertial confinement fusion and high-energy-density plasma transport, steep electron temperature gradients across laser absorption fronts cause classical Spitzer-Harm heat conduction

$$q_{\text{SH}}(T, \partial_r T) = -\kappa_0 \, T^{5/2} \frac{\partial T}{\partial r}$$

to exceed the kinetic free-streaming heat flux ceiling

$$q_{\text{FS}}(T, n_e) = f_{\text{lim}} \, \alpha_{\text{FS}} \, n_e \, T^{3/2}.$$

When differentiating radial transport models for gradient-based driver pulse shaping, three numerical failure modes appear even when forward radial temperature profiles look smooth:

1. **Spherical core volume bias in finite differences:** Weighting radial nodes by the midpoint Jacobian $4\pi r_i^2 \Delta r$ instead of exact spherical shell control volumes $V_i = \frac{4\pi}{3}(r_{i+1/2}^3 - r_{i-1/2}^3)$ underestimates the central core cell $[0, \Delta r]$ volume by $25\%$, breaking discrete spherical energy conservation.
2. **Non-smooth flux-limiter kinks:** Clipping heat flux via $|q_{\text{eff}}| = \min(|q_{\text{SH}}|, q_{\text{FS}})$ introduces a $C^0$ kink across the saturation threshold $|q_{\text{SH}}| = q_{\text{FS}}$ and zeroes $\partial q_{\text{eff}} / \partial (\partial_r T)$ abruptly inside flux-saturated shells, corrupting reverse-mode `jax.vjp` sensitivities across face crossings.
3. **Single-precision (`float32`) loss in energy balance and pulse sensitivities:** In `float32` (JAX's default precision unless `jax_enable_x64` is enabled), forward radial temperature profiles match `float64` to $2.94 \times 10^{-5}$ relative $L_2$ difference while discrete spherical energy conservation degrades by eight orders of magnitude and finite-difference gradient verification fails above $1\%$ relative error.

## Governing Formulation

The solver evolves volumetric electron thermal energy $E(r, T) = c_v(r) T$ with $c_v(r) = \frac{3}{2} n_e(r)$ on $N$ spherical radial shells $r \in [0, R]$:

$$\frac{\partial E(T)}{\partial t} + \frac{1}{r^2} \frac{\partial}{\partial r}\left(r^2 \, q_{\text{eff}}(T, \partial_r T; f_{\text{lim}})\right) = S(r, t; \theta_{\text{pulse}}) - Q_{\text{rad}}(r, T),$$

with zero-flux symmetry at $r = 0$ ($A_{-1/2} = 0, q_{-1/2} = 0$), an insulated outer boundary at $r = R$ ($q_{N-1/2} = 0$), optically thin bremsstrahlung cooling $Q_{\text{rad}}(r, T) = c_{\text{brem}} n_e(r)^2 \sqrt{T}$, and outer-corona driver energy deposition $S(r, t; \theta_{\text{pulse}})$ normalized by discrete spherical spacetime quadrature to a fixed total energy budget $E_{\text{budget}}$.

Both hard `jnp.minimum` flux limiting and smooth $L_p$ / Larsen flux limiting

$$|q_{\text{eff}}| = \left(|q_{\text{SH}}|^{-p} + q_{\text{FS}}^{-p}\right)^{-1/p} \iff \kappa_{\text{eff}}(T, \partial_r T) = \frac{\kappa_{\text{SH}}(T)}{\left(1 + \left(\dfrac{\kappa_{\text{SH}}(T)\,|\partial_r T|}{q_{\text{FS}}(T)}\right)^p\right)^{1/p}}$$

are implemented in `src/fusion_transport_tesseract/solver.py`. Factoring $\kappa_{\text{SH}}$ out of the negative power eliminates $0/0$ singularities in `jax.jvp` and `jax.vjp` when $\partial_r T = 0$. Each time step uses a two-stage predictor-corrector symmetric Crank-Nicolson discretization solved with a pure-JAX `jax.lax.scan` Thomas tridiagonal elimination so forward and reverse autodiff run natively on CPU and accelerator backends without external LAPACK FFI rules.

## Quantitative Verification Gates (`fusion-transport-audit`)

Running `fusion-transport-audit` (or `python -m fusion_transport_tesseract.audit`) executes all three verification gates deterministically on CPU in `float64`:

| Gate | Metric | Verified Value | Requirement |
| :--- | :--- | :--- | :--- |
| **Gate 1: Spherical Energy Balance** | Isolated hotspot relaxation drift | `1.204e-15` | `< 1e-13` |
| **Gate 1: Spherical Energy Balance** | Driven Marshak wave + bremsstrahlung (`larsen`) | `1.350e-14` | `< 1e-13` |
| **Gate 1: Spherical Energy Balance** | Saturated shaped pulse (`max(|q_SH|/q_FS) = 7.35`) | `2.634e-14` | `< 1e-13` |
| **Gate 2: Exact `jax.jvp` & `jax.vjp`** | `core_temperature` JVP / VJP vs 4th-order central FD | `6.919e-11` / `6.924e-11` | `< 1e-9` |
| **Gate 2: Exact `jax.jvp` & `jax.vjp`** | `lawson_integral` JVP / VJP vs 4th-order central FD | `2.459e-11` / `2.456e-11` | `< 1e-9` |
| **Gate 2: Exact `jax.jvp` & `jax.vjp`** | `<JVP(v), u>` vs `<v, VJP(u)>` adjoint duality | `2.519e-14` | `< 1e-13` |
| **Gate 3: Failure Modes & Pulse Shaping** | Hard `min` kink VJP vs FD error (`alpha = -0.75`) | `1.440e-02` (vs `1.700e-10` smooth Larsen) | Exposes kink |
| **Gate 3: Failure Modes & Pulse Shaping** | `float32` forward $T(r)$ diff vs spherical energy drift | `2.944e-05` forward / `1.608e-05` energy drift | Exposes `float32` loss |
| **Gate 3: Failure Modes & Pulse Shaping** | `L-BFGS-B` Lawson confinement integral (`E_dep = 10.0`) | `0.6296` -> `5.1440` (`8.17x`, energy err `2.716e-14`) | Fixed energy budget |

Under a strictly invariant driver energy budget (`E_budget = 10.000000000000`), `scipy.optimize.minimize(method="L-BFGS-B")` with exact `float64` `jax.value_and_grad` avoids both early bremsstrahlung cooling loss and late free-streaming flux choking, concentrating energy into an interior two-stage temporal phasing (`[0.0014, 0.5559, 0.4386, 0.0014, 0.0014, 0.0014]`) that raises final core temperature from `0.4798 keV` to `1.0189 keV` and increases the stagnation-window Lawson confinement integral by `8.17x`.

## Installation and Usage

```bash
pip install -e ".[dev]"
ruff check src tests tesseract_api.py
mypy --strict src tests
pytest -v
fusion-transport-audit
```

### Tesseract-Compatible Differentiable Interface

The package works standalone in pure Python (`jax`, `numpy`, `scipy`, `pydantic>=2.0`) and serves as a drop-in [Tesseract](https://github.com/pasteurlabs/tesseract-core) component via `src/fusion_transport_tesseract/tesseract_api.py`, top-level `tesseract_api.py`, and `tesseract_config.yaml`. It exposes `InputSchema`, `OutputSchema`, `apply`, `jacobian`, `jvp` (`jacobian_vector_product`), `vjp` (`vector_jacobian_product`), and `abstract_eval`:

```python
import numpy as np
from fusion_transport_tesseract.tesseract_api import InputSchema, apply, jacobian, jvp, vjp

inputs = InputSchema(
    pulse_params=np.zeros((8,), dtype=np.float64),
    e_budget=10.0,
    f_lim=0.06,
)
outputs = apply(inputs)

cotangent = {"lawson_integral": np.asarray(1.0, dtype=np.float64)}
grads = vjp(
    inputs,
    vjp_inputs={"pulse_params", "e_budget", "f_lim"},
    vjp_outputs={"lawson_integral"},
    cotangent_vector=cotangent,
)
```

## Repository Layout

- `src/fusion_transport_tesseract/solver.py`: Conservative 1D spherical radial finite-volume solver, pure-JAX Thomas tridiagonal scan, smooth $L_p$ / Larsen and hard `min` flux limiters, and fixed-budget pulse deposition.
- `src/fusion_transport_tesseract/tesseract_api.py`: Pydantic v2 schemas and `apply`, `jacobian`, `jvp`, `vjp`, `jacobian_vector_product`, `vector_jacobian_product`, and `abstract_eval` endpoints.
- `src/fusion_transport_tesseract/audit.py`: Quantitative verification gates, failure-mode diagnostics, `L-BFGS-B` pulse-shaping benchmark, and `fusion-transport-audit` CLI.
- `tesseract_api.py` and `tesseract_config.yaml`: Root-level `tesseract-core` entrypoint and build configuration.
- `tests/`: Unit and verification tests covering spherical shell geometry, tridiagonal adjoints, flux-limiter asymptotics, Tesseract schema/AD contracts, and all three verification gates.

## License

Apache License 2.0. See [LICENSE](LICENSE).
