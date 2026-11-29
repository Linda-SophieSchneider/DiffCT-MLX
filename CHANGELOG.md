# Changelog

All notable changes to DiffCT-MLX are documented in this file. Entries up to
1.3.0.dev0 track the vendored ``diffct`` dev line this repository was adapted
from; entries from 2.0.0.dev0 on track the unified ``diffct_mlx`` package.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project follows [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Changed

- **Metal dispatch order** for the parallel, fan and cone Siddon kernels
  (forward and adjoint), the three footprint forward kernels and the cone
  footprint adjoint. The view index is now the slowest grid dimension, so
  threads that run together are neighbouring detector pixels or voxels and
  read neighbouring memory. On an M1 Pro the cone kernels are 4.4x to 8.4x
  faster at 256^3 (footprint adjoint 1.1x) and the 2D kernels 1.1x to 1.6x at
  1024^2. Outputs change by at most 4e-6 relative (summation order). The 2D
  footprint adjoints and the geometry-gradient kernels keep their order.

## [3.2.0] - 2026-11-25

### Added

- **`dct.Projector`**, a matched projector and backprojector object with the
  constructor of the engine's `Projector`, on both backends. `P(x)`,
  `P.backproject(y)`, `P.project_into` / `P.backproject_into`,
  `P.subset(views)` and `P.as_operator()` (a `ProjectionOperator` for the
  operator algebra and the solver registry). Options: `precision="fast" |
  "float32" | "float64"`, per-axis `voxel_spacing`, `beam="parallel3d"`,
  `detector_surface`, chunking by views, volume and detector blocks, leading
  batch dimensions, `detector_convention` and `line_integrals`. On Torch the
  Siddon model runs on the engine with all engine options, including
  multi-device execution.
- **All of it on MLX, except multi-device execution, at Metal speed.** New
  Metal ray kernels (`diffct_mlx/backend/metal/kernels/ray_beam.py`) trace
  explicit rays, one thread each, with per-axis pitches and exact
  face-crossing VJPs returned per ray. They serve per-axis spacing,
  `parallel3d`, detector surfaces and `precision="float32"`; a 128³ cone
  projection with 180 views runs in about the time of the existing cone
  kernel. They match the engine's float64 backend to < 1e-5 in values and
  adjoints and < 1e-4 in trajectory and surface-parameter gradients
  (`tests/test_backend_parity.py`). MLX works in float32 throughout, because
  Metal has no float64; `precision="float64"` runs in float32 with a
  warning. Chunking, batch dimensions and `*_into` with NumPy memmaps work
  on every MLX path.
- `circular_trajectory_3d_parallel` and `dct.ParameterizedSurface` on both
  backends. On MLX, `P.project(x, trajectory=t, surface_parameters=p)` gives
  gradients for the trajectory and the surface parameters under `mx.grad`.

### Changed

- `ProjectionOperator.voxel_spacing` keeps per-axis pitches as a tuple.
  `to_physical` raises for per-axis pitches with `line_integrals="voxel"`.

### Known limits

- The footprint model supports flat detectors, scalar spacing and float32
  on both backends.
- MLX has no float64 projector; `precision="float64"` is float32 there.

## [3.1.0] - 2026-11-25

### Added

- **Fan and parallel geometry gradients on MLX.** `fan_forward` now returns
  gradients for `src_pos`, `det_center` and `det_u_vec`, and
  `parallel_forward` for `ray_dir`, `det_origin` and `det_u_vec`. Before,
  the MLX backend returned zeros for them. The new Metal kernels port the
  engine's exact face-crossing VJPs and use the forward kernels' traversal.
  They match the engine's float64 gradients to < 1e-3 relative, also for a
  detector inside the volume, a distant source, a far detector origin and
  non-unit ray directions (`tests/test_backend_parity.py`).
  `DIFFCT_GEOMETRY_VJP=fd` turns them off again.

## [3.0.0] - 2026-11-25

First stable 3.0 release. The code is that of 3.0.0rc1, which was tested
on an NVIDIA A40 without problems. Breaking changes against 2.x are listed under 3.0.0rc1. A migration
guide is in the documentation (`docs/source/migration.rst`) and the README.

### Changed

- README and documentation site rewritten for 3.0: package layout with
  `diffct_mlx.engine`, the new conventions, installation from PyPI, a
  geometry-gradient support table per backend and a 2.x migration guide.
  The API reference documents `diffct_mlx.engine` (`Projector`, solvers,
  `fbp`/`fdk`) in place of the retired top-level `diffct`.

## [3.0.0rc1] - 2026-11-25

Release candidate for 3.0.0 (install with `pip install --pre`). Not yet run
on CUDA hardware; plan and status in `docs/V3_PLAN.md`. Breaking: both
backends now use centred detector pixels and physical line integrals (see
"Changed (3.0 conventions)"); `detector_convention="legacy"` and
`line_integrals="voxel"` reproduce 2.x.

### Changed

- The Torch backend runs on upstream diffct 2.5.2, vendored as
  `diffct_mlx.engine`. It brings exact geometry gradients, the portable
  PyTorch backend (CPU, Apple MPS, ROCm; `precision="float64"`), the chunked
  `Projector`, per-axis voxel spacing, `parallel3d`, detector surfaces,
  solvers and all upstream kernel fixes since 2.0. Siddon calls on CPU or
  MPS tensors now run on the portable backend instead of failing.
- The footprint CUDA kernels follow the upstream conventions: detector cell
  `k` at `(k − (N−1)/2)·pitch` and physical line integrals. The MLX/Metal
  backend has not switched yet.
- Out-of-core FDK (`gather`) uses per-view `sdd/(2π·sid)` constants and the
  fitted isocenter, as the engine's `cone_weighted_backproject` does.
- The wheel no longer installs a top-level `diffct` package.
  `requires-python` is now `>=3.10`. New extra `[torch]` installs the
  portable engine without numba-cuda.

### Removed

- The vendored diffct `dev` engine (top-level `diffct/`) and its tests. The
  upstream tests in `tests/engine/` replace them.

### Changed (3.0 conventions)

- **Both backends use the upstream diffct conventions.** The Metal Siddon,
  footprint and cone geometry-gradient kernels place detector pixel `i` at
  `(i − (N−1)/2)·du` and return physical line integrals (µ·length); their
  adjoints and geometry gradients scale alike. The MLX analytical helpers
  (rebinning, Parker fan angles, quantitative FDK cosine weights,
  out-of-core shadow ranges) use the same grid. MLX and the Torch engine
  agree to < 2e-4 relative L2 in forward and backprojection
  (`tests/test_backend_parity.py`).
- `detector_convention` defaults to `"centered"` and `line_integrals` to
  `"physical"`. `"legacy"` (2.3 alias `"kernel"`) and `"voxel"` reproduce
  2.x results. `kernel_detector_center(..., convention="legacy")` shifts by
  `−du/2·u − dv/2·v`.
- Iterative reconstruction of physical data returns µ in 1/mm. The
  synthetic and npy cone cases feed the quantitative FDK with
  `sinogram_scale=1.0`. `NpyProjectionsConfig.projection_units="voxel"`
  converts stacks written by 2.x. `simulate_scan` treats operators without
  unit metadata as physical.

### Fixed (3.0)

- **Cone geometry gradient on Metal.** The analytic kernel differentiated a
  trilinear-interpolated volume, while the forward kernel has been
  cell-constant Siddon since 2.0, so `src_pos`, `det_center`, `det_u_vec`
  and `det_v_vec` gradients were off by about 100 % (already in 2.3.0). The
  kernel now ports the engine's exact face-crossing VJP with the forward's
  traversal. It matches the engine's float64 gradient to < 1e-3 relative
  (standard, detector-inside-volume and distant-source geometries) and
  finite differences at eps = 1e-5. Rays that lie exactly in a voxel face
  plane are not differentiable there; both backends then return one
  one-sided derivative.

### Fixed

Kernel and analytical fixes of upstream diffct 2.0 to 2.5, ported into the
Metal kernels (`diffct_mlx/backend/metal/kernels/`) and the MLX analytical
code. The Torch backend gets them with the engine. Metal keeps the
`(k − N/2)·du` detector convention and voxel units until the 3.0 convention
switch. Regression tests in `tests/test_upstream_kernel_fixes.py` use the
public API and do not depend on either convention.


- **Fan and cone rays integrate only from the source to the detector pixel.**
  The Metal Siddon forward, backward and cone geometry-gradient kernels clamp
  the ray parameter to the source-detector segment. Before, a source or
  detector inside the volume gave the full-line integral through the volume.
- **Distant sources no longer drift.** Fan and cone ray setup measures the ray
  parameter from the endpoint nearer the volume centre, and the traversal
  restarts at the volume entry point. Before, a source 1e4 voxels away gave
  relative errors of 3e-3 and a source 1e6 voxels away errors of 0.1.
- **Ray pieces of any positive length count.** The Siddon kernels skipped
  pieces of length up to 1e-6 voxels, so a projection jumped when a ray
  started or stopped clipping a voxel corner. They now skip only pieces of
  length 0, and a projection is a continuous function of the geometry.
- **Axis-parallel threshold.** A direction component counts as
  axis-parallel only below 1e-20 instead of 1e-6. With the old limit a ray
  that grazed a grid line stayed in the neighbouring row, and a ray with a
  small lateral component outside the volume bounds was dropped. The
  traversal parameter never moves backwards, so a nearly axis-parallel ray
  whose entry cell rounds to the wrong side of a grid line is not counted
  twice. The kernels keep the finite 1e30 sentinel in place of infinity,
  which fast math may assume never occurs.
- **2D parallel kernels normalize `ray_dir`.** A non-unit ray direction
  scaled every line integral of the forward and adjoint parallel projectors
  (upstream #79).
- **Cone geometry gradient with the detector inside the volume.** With the
  clamped segment, moving the detector pixel along the ray changes the
  integrated length. The gradient kernel adds this `mu(p)` boundary term and
  weights each sample by its distance from the source.
- **Parker weights.** `diffct_mlx.rebinning.parker_weights` uses the
  generalized Parker taper with half-width `max(gamma_max, (range - pi)/2)`,
  so scans longer than a minimal short scan keep their overscan views and
  every detector still integrates to `pi`. Before, views past
  `pi + 2*gamma_max` got zero weight. A full turn returns ones, decided from
  the acquired angles alone and not from the fan width.
- **Discrete Ram-Lak filter.** The MLX analytical ramp filter
  (`ramp_filter`, `ramp_filter_2d`, `ramp_filter_3d`) uses the transform of
  the finite Ram-Lak kernel, `h[0] = 1/2` and `h[k] = -2/(pi*k)^2` for odd
  `k`, in place of the sampled `2*|f|`. The scale at Nyquist is unchanged.
  The sampled ramp removed the small positive DC response of the finite
  kernel and biased the low frequencies of finite projections.
- **`custom_trajectory_3d` rejects non-finite sources** on MLX with a
  `ValueError`. It already rejected a source at the isocenter.

### Not ported

Upstream's per-view SID/SDD in the FBP/FDK constant, wrapped short-scan
angular weights (#77) and FP64 angular weights have no MLX counterpart. The
MLX analytical pipeline uses a scalar angular normalization, and Metal has no
FP64. The Torch backend has them through the engine.

## [2.3.0] - 2026-11-25

### Added

- `detector_convention=` and `line_integrals=` on `make_*_operator` and
  `make_*_operators`. `detector_convention="centered"` reads `det_center` as
  the geometric panel centre (pixel `i` at `(i − (N−1)/2)·du`) instead of
  the kernel-native `(i − N/2)·du`. `line_integrals="physical"` returns
  `A @ x` in µ·mm, and `A.T` scales alike. Together they reproduce the
  conventions of DiffCT-MLX 1.x and upstream diffct ≥ 2.0. Defaults are
  unchanged. New module `diffct_mlx.conventions` with
  `kernel_detector_center` for direct projector and FBP/FDK calls.
- `ProjectionOperator.line_integrals` and `.to_physical`; `simulate_scan`
  uses them, so physical-unit operators are not rescaled twice.

### Fixed

- The `[cuda]` extra pins `numpy<2.5`. numba-cuda calls `np.row_stack`,
  which numpy 2.5 removed, so a fresh install failed at import.

### Tests

- `test_cone_footprint_amplitude_holds_along_the_ray` pins the cone footprint
  amplitude for an object 25 mm off the isocentre along the ray, in the
  SID 500 / SDD 900 geometry. DiffCT-MLX 1.x fails it by about 10 %: it
  weighted each voxel with the cell size at the voxel's own depth instead of
  the true magnification. A centred object hides that error.

### Documentation

- README states the detector-pixel convention and how it differs from
  upstream diffct ≥ 2.0, which moved to centred pixels and physical units.

## [2.2.0] - 2026-11-18

### Fixed

- **Footprint projectors return line integrals.** The separable-footprint
  kernels (parallel, fan, cone; forward, adjoint and the sparse cone adjoint;
  Metal and CUDA) distributed every voxel with weights that sum to one over
  the detector cells it touches (`overlap / footprint_width`). The output was
  therefore not a line integral: the cone sinogram scaled with
  `(detector cell size at the isocentre / voxel size)**2` (0.21x for a 0.28 mm
  cell on 0.6 mm voxels), and the parallel and fan sinograms carried an
  additional view-angle factor `1 / max(|cos|, |sin|)` of up to 1.41x at 45
  degrees plus the factor `detector cell / voxel`. The kernels now use a
  mass-conserving amplitude (parallel: `1 / det_spacing_vox`; fan:
  `t * |r| / (|r.n| * det_spacing_vox)`; cone:
  `vs^2 * t^2 * |r| / (|r.n| * du * dv)` with local magnification `t`), so a
  footprint sinogram is a voxel-unit line integral averaged over the detector
  cell and agrees with the Siddon projector to within 1 % for any detector
  spacing, voxel spacing and magnification
  (`tests/test_footprint_amplitude.py`). The forward/adjoint pairs remain
  exact adjoints.

### Changed

- **Numerical output of every `*_footprint` projector and of operators built
  with `projector_mode="footprint"` (the default) changes** by the factors
  above. Consequences:
  - Sensitivity-normalised SART (`SARTParameters` default) is unaffected when
    data and operator come from the same footprint pair. Reconstructing
    line-integral data (Siddon simulation, measured data) with the footprint
    pair now yields the correct amplitude; before, the built-in fan and cone
    cases came out 1.4x and 2.4x too large.
  - Physical noise or beam-hardening models applied to footprint sinograms
    (`exp(-p)`) now see the correct attenuation.
  - Unnormalised iterative updates (`voxel_sensitivity_normalization=False`)
    need a `backprojection_scale`: the adjoint of ones is now
    `(vs * t / du)^2` per view instead of one. The case default 0.215 remains
    stable for the built-in cone case.
  - Results that mixed footprint sinograms with absolute thresholds or fixed
    step sizes tuned on 2.1.0 and earlier are not comparable across this
    change.


### Known issues

- The quantitative FDK path (`reconstruct_case_fdk`, `fdk_back_project`) is
  **torch/CUDA-only**: it drives the vendored `cone_weighted_backproject`
  gather kernel, which has no Metal counterpart yet. On MLX the cone cases
  fall back to the legacy calibrated path (synthetic cases) or report
  `supports_fdk=False` (measured/npy). Porting needs a Metal FDK gather
  kernel with `(FOD/U)^2` weighting plus a `cone_weighted_backproject`
  equivalent exposed through the backend's `analytical` module — same
  structure as the CUDA one (`diffct/kernels/cone_beam.py::
  _cone_3d_fdk_backproject_kernel`, wired via
  `diffct_mlx/reconstruction_algorithms/cases.py::_quantitative_fdk_operators`).

### Notes

- Acceptance tests hardened per the FDK review: object-size sweep
  (25/50/75 % FOV, amplitude 0.90–1.08×) and detector-pitch invariance
  (du ∈ {1.0, 0.556, 0.278} mm within 4 % of each other). A proposed
  du-free DFT-bin ramp (`|fftfreq|` without factor 2 and without
  `sample_spacing`) was evaluated against these and rejected: it scales
  the reconstruction by ~`du/2` (0.484/0.269/0.134× across the sweep —
  invisible only at `du = 1`). The physical filtering carries
  `Q = IFFT(FFT(g)·|f_k|)/du`; the quantitative path's
  `sample_spacing`/constants implement exactly that and are
  pitch-invariant (0.966–0.968× across the sweep).

## [2.1.0] - 2026-07-16

### Added

- **Quantitative FDK** (amplitude-true attenuation values) for all cone
  cases, incl. measured data (`supports_fdk=True` on the torch backend) via
  `reconstruct_case_fdk` and the new case fields `fdk_filter` /
  `fdk_back_project`: cosine weights → per-view trapezoidal angular weights
  (actual source angles) → zero-padded physical ramp (`|f|/du`) → voxel-driven
  `(SID/U)²`-weighted FDK gather backprojection with the analytic
  `SDD/(2π·SID)` constant. Sinogram units handled per source (measured −log
  data are physical µ·mm; raw Siddon output is voxel-unit → ×`voxel_spacing`).
  Verified on a known-µ cylinder at real camera geometry (du 0.556 mm, voxel
  0.278 mm, magnification 2, 75 % FOV object): recovers 0.99× true µ where the
  legacy calibrated path gives 0.47× (`tests/test_quantitative_fdk.py`).
- `ramp_filter`/`ramp_filter_2d`/`ramp_filter_3d` accept `pad_factor`
  (zero-padding against circular-convolution wrap-around — the unpadded ramp
  biases objects by up to 0.40× at 75 % FOV coverage, object-size-DEPENDENT,
  so no constant can compensate) and `sample_spacing` (physical `|f|/du`
  scaling).

### Fixed

- PyPI publishing now triggers directly from `v*` tag pushes. GitHub suppresses
  follow-up workflows for releases created with `GITHUB_TOKEN`, so the former
  `release.published` trigger required a manual dispatch.
- `simulate_scan` fed voxel-unit line integrals into the physical
  intensity/beam-hardening chain (`exp(-p)`, polychromatic nonlinearity) —
  silently wrong for `voxel_spacing != 1`. It now rescales by the operator's
  voxel spacing (new `ProjectionOperator.voxel_spacing` metadata, propagated
  by `.subset`; explicit `voxel_spacing=` override) and returns physical,
  scanner-like sinograms. Unchanged at `voxel_spacing = 1`.
- `ReconstructionCase.voxel_spacing` documents the unit contract: iterative
  reconstruction of physical (measured) sinograms yields attenuation per
  voxel — divide by `voxel_spacing` for 1/mm; the quantitative FDK path
  returns 1/mm directly.

### Changed

- `main` is the single development line; the redundant `cuda` branch has been
  retired and the README no longer describes branch-specific APIs.
- `FBPParameters`/`FDKParameters` gained `pad_factor` (default **2**) and
  route their `detector_spacing` into the ramp's `sample_spacing`. Analytic
  reconstructions therefore differ slightly (less interior depression) from
  earlier unpadded results; set `pad_factor=1` to reproduce legacy output.
  The legacy case constants remain valid for the synthetic unit-spacing cases.

## [2.0.1] - 2026-07-15

### Added

- **Analytic geometry gradients for the cone Siddon projector (CUDA and
  Metal)**:
  `_cone_3d_geometry_grad_kernel` computes closed-form per-view gradients
  for `src_pos`, `det_center`, `det_u_vec` and `det_v_vec` in a single
  kernel pass (endpoint derivatives of the trilinearly smoothed line
  integral, with the projected moment accumulated by the same segment
  quadrature as the gradient terms). Default for cone geometry gradients
  (`DIFFCT_GEOMETRY_VJP=fd` forces finite differences). The CUDA path is
  validated against an exact torch-autograd `grid_sample` reference
  (cos > 0.998, norm ratio within 1%) and is ~4× faster than FD; the Metal
  port uses the same center-based sampling, projected-moment quadrature and
  world/voxel unit conversion.
- **Footprint forward projectors are geometry-trainable** (parallel, fan,
  cone): finite-difference VJPs for their geometry arrays, so the operator
  layer's default `projector_mode="footprint"` — and pipelines built on it,
  e.g. differentiable view-coverage objectives — receive source/detector
  gradients. Backprojectors remain data-only.

## [2.0.0] - 2026-07-10

First stable release of the unified package. Includes everything in
[2.0.0.dev0] below; on top of it, the MLX backend is now runtime-validated
on Apple Silicon (the last open item of the unification) and the Torch
backend gains trainable projector geometry.

- **Trainable geometry on the Torch backend**: the Siddon projectors
  (parallel/fan/cone) return finite-difference VJPs for their per-view
  geometry arrays (`src_pos`, `det_center`/`det_origin`, `det_u_vec`,
  `det_v_vec`, `ray_dir`) — computed only for inputs that `requires_grad`,
  with magnitude-relative step sizes (mm- and m-scale setups both work).
  Enables pose/trajectory optimization and geometry-aware known-operator
  networks; verified by an exact matched-step contraction test and a
  pose-recovery integration test. Footprint projectors remain data-only;
  the FD gradients are smoothed subgradients (Siddon is piecewise-linear
  in geometry) and not second-order differentiable.
- `power_iteration` re-exported at the top level; README documents the
  bounded step-size parametrization for unrolled networks
  (`(1.8/L)*sigmoid(theta)`).
- Known-operator gradient-flow guarantees: torch `xp.grad` is composable
  (`create_graph` when the input carries gradients — unrolled TV steps are
  second-order differentiable, mirroring `mx.grad`), correct under
  `torch.no_grad()`; pinned by `tests/test_known_operator_gradflow.py`.

### Fixed (MLX runtime validation on Apple Silicon, 2026-07-10)

- **Metal Siddon kernels aligned with the CUDA reference** (parallel, fan
  and cone, forward *and* adjoint): the vendored kernels interpolated the
  image/volume bi-/trilinearly on nodes at **integer** indices — voxel
  centers live at `k + 0.5 - c`, so every Siddon projection was shifted by
  half a voxel per axis against the footprint kernels, the FBP/FDK gathers
  and the analytic phantom projector (view-dependent detector shifts up to
  ±1.24 px at fan/cone magnification 1.75). They now accumulate the
  traversed cell (`image[cell] * seg_len`), exactly like the CUDA kernels.
  **Geometry-affecting** for MLX-Siddon users: results shift by half a
  voxel relative to earlier MLX builds. Siddon-vs-footprint cone
  correlation on a 64³ Shepp-Logan rises from 0.972 to 0.994, case-builder
  FDK from 0.923 to 0.986.
- **Metal cone Siddon forward had a stray `voxel_spacing` factor** its
  adjoint lacked, breaking the forward/adjoint pairing (and CUDA parity)
  for `voxel_spacing != 1`.
- Regression-pinned in the backend-neutral `tests/test_siddon_centering.py`
  (centered-object centroid probes, anisotropic-spacing adjoint,
  Siddon-vs-footprint agreement), which runs on MLX and torch/CUDA alike.


## [2.0.0.dev0] - 2026-07-10

The unified, auto-backend **`diffct_mlx`** package: one API that runs on
Torch/numba-CUDA (NVIDIA) and MLX/Metal (Apple Silicon), selected at import
(`DIFFCT_BACKEND` overrides).

### Added

- **Unified API** with full parity to the Apple-Silicon `main` package:
  functional projectors (Siddon + separable footprint, all geometries,
  sparse cone backprojection), trajectory generators (+ laminography),
  FBP/FDK, SART/SIRT/normalized-SART, TV-/ASD-/AwTV-POCS, DART, case
  builders for simulated/measured/npy data, measured-data helpers.
- **Native CUDA footprint kernels** for parallel/fan/cone plus a sparse cone
  footprint backprojection (`indices=` → 1D vector).
- **Operator/functional/solver framework**: differentiable `LinearOperator`
  algebra with `ProjectionOperator.subset`, functionals
  (L1/Lp/Huber/TV/AwTV/Box/...), solver registry (`cgls`, `pcg`,
  `ls`/`wls`/`rls`/`rwls`, `dls`/`rdls`, `mlem`/`osem`, `mltr`,
  `landweber`) and Plug-and-Play denoisers (bilateral, guided, median,
  histogram-sparsity, azimuthal, dictionary).
- **Physics & simulation**: GPU-native preprocessing (flat field, rings, bad
  pixels, beam hardening, Wiener deblur, scatter, MAR inpainting) with a
  `PreprocessingPipeline`; forward simulation (`simulate_scan`) with an
  embedded, offline-generated X-ray spectrum + material-attenuation library
  (W anode, 40–225 kVp).
- **Sinogram-domain tools**: Parker short-scan and offset-detector
  weighting, truncation extension, fan→parallel and curved↔flat rebinning —
  backend-neutral.
- **Analytic phantom engine** (`Ellipsoid`/`Phantom`, exact cone-beam line
  integrals) and center-of-rotation self-calibration.
- **Out-of-core + multi-GPU orchestration** (CUDA): chunked
  forward/backward/FDK/SIRT/OS-SART with z-slab / v-band shadow geometry,
  async disk↔GPU conveyor, automatic RAM/disk spill (memmap or zarr),
  GPU-FFT streaming ramp filter; validated to 2048³ with a bounded working
  set.
- **MLX backend wiring**: the Metal kernels + `mx.custom_function`
  projectors from `main` are vendored under `diffct_mlx/backend/metal/` and
  adapted in `backend/_mlx.py`; the `xp` namespace is attribute-identical to
  the torch shim (pinned by a static parity test). Runtime validation on
  Apple hardware pending.

### Fixed (review/debug session, 2026-07-10)

- **Detector/voxel grid conventions standardized** to `(k - n/2) * spacing`
  package-wide: the CUDA *and* Metal cone footprint kernels (and the Metal
  cone Siddon kernels) used `(n-1)/2` — a half-pixel shift whenever kernel
  families were mixed; the FBP/FDK gather kernels placed voxel centers at
  `ix - c` instead of `ix + 0.5 - c` — a half-voxel shift of analytic
  volumes against iterative ones. Rebinning helpers aligned to the same
  grid. **Geometry-affecting** for cone-footprint / FDK-gather /
  MLX-cone-Siddon users: results shift by half a pixel/voxel relative to
  earlier builds.
- **Parker weights** in `rebinning` had half the correct feathering
  argument (conjugate-ray sums didn't normalize); now exactly matches the
  validated `diffct.analytical` formula, and real per-view angles can be
  passed via `betas`.
- Rebinning gathers build flat indices in int64 (float32 index math
  silently corrupted arrays above 2^24 elements); `curved_to_flat` /
  `flat_to_curved` resample the u axis (axis 1) of 3D stacks; single-view /
  non-uniform `fan_to_parallel` inputs now raise instead of mis-rebinning.
- Warm-started SART/SIRT no longer skip their first iteration; `rls` no
  longer discards `weights`; `rwls` rejects non-smooth regularizers instead
  of silently ignoring them; AwTV-POCS actually anneals `alpha`; POCS
  drivers reuse the geometry-only sweep cache; `normalized_sart_relaxation`
  is honored (`backprojection_scale` defaults to `None`); DART's masked
  subproblem no longer clips negative residual measurements.
- `build_npy_cone_3d_case` kept detector counts consistent with the data
  axes under `transpose_uv` (non-square detectors crashed; the expected
  stack order is now documented as `(views, v, u)` with the default
  `transpose_uv=True`).
- `scatter_correction`/`add_scatter` blur per view in the detector plane
  only (views used to mix); `box_filter` is separable (+`axes=`) and ~1000×
  cheaper at radius 12 in 3D; `detector_deblur` has unit DC gain (values
  were shrunk by ~`reg`); `auto_voxel_spacing_from_detector` bounds both
  lateral axes by the horizontal FOV; `load_tiff_projections` applies
  `revert` before the log transform; `estimate_cone_isocenter` survives a
  single view.
- Out-of-core conveyor propagates worker exceptions (a failing thread used
  to deadlock the run); auto disk scratch is cleaned up (TB-scale leaks);
  zarr gather writes are serialized; the gather path uploads the filtered
  sinogram once per GPU; `chunked_sirt` takes memmap/zarr inputs lazily;
  memmap outputs are flushed; the caller's CUDA device is restored.
- Backend hardening: auto-detection picks MLX only when Metal is available
  (Linux MLX wheels no longer shadow CUDA); `xp.grad` returns zeros for
  disconnected objectives (single-slice `tv_gradient` crashed); `xp.clip`
  with no bounds, `Box(-inf, inf).prox`, `xp.max(axis=...)` fixed;
  `ProjectionOperator.subset(slice)` reports correct metadata; sparse cone
  backprojection guards int32 overflow and empty index vectors.

### Changed

- Package renamed/versioned as `diffct-mlx 2.0.0.dev0` with extras
  `[cuda]` / `[mlx]` / `[zarr]`; docs (README, Sphinx) rewritten for the
  unified package; dead code removed (unused `_trig_tables`, eager
  deprecated-shim import, never-read parameters).

## [1.3.0.dev0] - 2026-04-14

First sync of the dev (arbitrary-trajectory) branch against the main
branch's 1.2.10 / 1.2.11 analytical reconstruction overhaul. Brings
dev up to functional parity with main 1.2.11 except for the 1.3.0
separable-footprint (SF) projector backends, which rely on closed-form
circular-orbit geometry and are not yet generalised to arbitrary
trajectories.

### Added

#### Analytical reconstruction helpers (``diffct.analytical``)

A new module exposes the following helpers, all trajectory-agnostic so
they work with both the circular trajectories and the arbitrary
``(src_pos, det_center, det_u_vec[, det_v_vec])`` trajectory arrays
that dev-branch kernels already accept:

- ``detector_coordinates_1d`` — detector cell centre coordinates.
- ``angular_integration_weights`` — trapezoidal per-view weights for
  the analytical FBP/FDK sum. Optional ``redundant_full_scan`` flag
  absorbs the ``1/2`` redundancy factor for full scans.
- ``fan_cosine_weights`` / ``cone_cosine_weights`` — per-detector-cell
  ``cos(gamma)`` pre-weight for fan / cone FBP pipelines.
- ``parker_weights`` — Parker short-scan redundancy weights for
  circular fan geometries.
- ``ramp_filter_1d`` — generic 1D ramp filter with ``sample_spacing``,
  ``pad_factor``, ``window`` (``"ram-lak"``, ``"hann"``, ``"hamming"``,
  ``"cosine"``, ``"shepp-logan"``), and ``use_rfft`` options, rescaled
  by ``1 / sample_spacing`` so the output is in physical units.
- ``parallel_weighted_backproject`` / ``fan_weighted_backproject`` /
  ``cone_weighted_backproject`` — voxel-driven FBP / FDK backprojection
  wrappers that dispatch to new dedicated gather kernels and apply the
  analytical Fourier-convention constant (``1/(2*pi)`` for parallel,
  ``sdd_mean/(2*pi*sid_mean)`` for fan and cone). These are the
  **recommended path for analytical reconstruction** and replace the
  previous pattern of passing a filtered sinogram through
  ``*BackprojectorFunction.apply``.

#### Voxel-driven FBP / FDK gather kernels

Three new CUDA kernels, each under the dedicated ``fastmath=False``
``_FDK_ACCURACY_DECORATOR`` added to ``diffct.constants``:

- ``_parallel_2d_fbp_backproject_kernel`` — no distance weighting.
- ``_fan_2d_fbp_backproject_kernel`` — ``(|S|/U_n)^2`` weighted,
  where ``U_n`` is the signed distance from the per-view source to
  the voxel along the detector normal.
- ``_cone_3d_fdk_backproject_kernel`` — same pattern in 3D.

Every kernel is voxel-driven: one thread per output pixel/voxel, loops
over views inside, projects the voxel onto the detector using the
per-view ``(src_pos, det_center, det_u_vec[, det_v_vec])`` arrays,
bilinearly samples the filtered sinogram, applies the per-view weight
and accumulates. They are completely separate from the pure Siddon
adjoint kernels that back the autograd path; autograd is untouched.

#### Tests (``tests/``)

The dev branch had no test directory at all prior to this change.
``pytest.ini`` and ``tests/__init__.py`` are new, plus 58 tests across
11 files that mirror the main-branch test layout:

- ``tests/test_adjoint_inner_product.py`` — ``<A x, y> = <x, A^T y>``
  identity for parallel / fan / cone autograd pairs, plus an extra
  ``test_cone_autograd_backward_matches_backprojector_forward`` that
  protects the autograd ``ConeProjectorFunction.backward`` from
  drifting away from the standalone ``ConeBackprojectorFunction``.
- ``tests/test_gradcheck.py`` — ``torch.autograd.gradcheck`` for every
  projector Function with float32-calibrated tolerances.
- ``tests/test_weights.py`` — unit tests for ``detector_coordinates_1d``,
  ``angular_integration_weights``, ``fan_cosine_weights``,
  ``cone_cosine_weights`` and ``parker_weights``.
- ``tests/test_cuda_smoke.py`` — end-to-end smoke tests for every
  Projector / Backprojector Function pair + the analytical
  ``*_weighted_backproject`` wrappers.
- ``tests/test_cone_projector_autograd.py`` — gradient finiteness and
  sparsity guard for the cone projector Function (circular + spiral
  trajectories).
- ``tests/test_fbp_parallel_accuracy.py`` /
  ``tests/test_fbp_fan_accuracy.py`` /
  ``tests/test_fdk_cone_accuracy.py`` — quantitative RMSE and
  amplitude bounds for a full Shepp-Logan FBP / FDK pipeline per
  geometry. These would have tripped on the old dev reconstruction
  path, which silently produced wrong-amplitude volumes.
- ``tests/test_fbp_fan_offsets.py`` /
  ``tests/test_fdk_cone_offsets.py`` — adapted from main's offset
  tests: dev's arbitrary-trajectory kernels have no scalar
  ``detector_offset`` / ``center_offset_*`` parameters, so offsets
  are applied by shifting the trajectory arrays directly. Verifies
  that the FBP / FDK gather kernels handle non-centred trajectories.
- ``tests/test_ramp_filter_windows.py`` — 29 parametrised tests covering
  every ``_ramp_window`` option (DC gain, Nyquist value, non-negativity)
  and the full ``ramp_filter_1d`` end-to-end (shape, DC annihilation,
  rfft vs complex-fft parity, ``sample_spacing`` scaling, high-frequency
  pass-through).

#### Benchmark suite (``tests/benchmarks/``)

Opt-in ``pytest-benchmark`` suite covering every CUDA kernel in the
library (forward projector, pure-adjoint backprojector, and the full
analytical FBP / FDK pipeline) across three sizes for each of the
three geometries. 27 benchmarks total, excluded from the default
``pytest tests/`` run via ``--ignore=tests/benchmarks`` in
``pytest.ini``. Run explicitly with
``pytest tests/benchmarks/ --benchmark-only``.

#### Parker short-scan demos in examples

``examples/circular_trajectory/fbp_fan.py`` and
``examples/circular_trajectory/fdk_cone.py`` now expose an
``apply_parker`` switch. When enabled, the example switches the
trajectory to a minimal ``pi + 2*gamma_max`` short scan and applies
``parker_weights`` to the sinogram before the ramp filter; when
disabled, the pipeline runs a full ``2*pi`` scan with the ``1/2``
redundancy factor absorbed by ``angular_integration_weights``. Both
branches produce correctly amplitude-calibrated reconstructions.

#### Documentation (``docs/source/api.rst``)

New "Analytical Reconstruction Helpers", "Ramp Filter Options", and
"Analytical FBP / FDK architecture" sections describe the new
``diffct.analytical`` module, enumerate every ``ramp_filter_1d``
option, and explain the analytical scale factors used in each
``*_weighted_backproject`` wrapper.

### Fixed

#### FBP / FDK amplitude bugs in the ``circular_trajectory/*.py`` examples

Prior to this release the circular-trajectory FBP / FDK examples
(``examples/circular_trajectory/fbp_parallel.py``,
``examples/circular_trajectory/fbp_fan.py``,
``examples/circular_trajectory/fdk_cone.py``) produced amplitude-wrong
reconstructions because they:

- used ``*BackprojectorFunction.apply`` (the pure Siddon adjoint) as if
  it were an FBP gather, so they missed the ``(sid/U)^2`` / ``(|S|/U_n)^2``
  distance weight that the classical FBP / FDK formula requires;
- hand-rolled a ramp filter missing the ``1/sample_spacing`` scale;
- multiplied by a standalone ``pi/num_views`` normalisation that only
  absorbs the angular step, not the ``1/(2*pi)`` Fourier-convention
  constant.

All three examples now go through the new
``parallel_weighted_backproject`` / ``fan_weighted_backproject`` /
``cone_weighted_backproject`` wrappers and end-to-end produce raw MSE
matching the main branch's 1.2.11 release to within rounding:

| Example                                 | Raw MSE   | Range             |
|-----------------------------------------|-----------|-------------------|
| ``circular_trajectory/fbp_parallel.py`` | ~0.00366  | ``[-0.02, 1.00]`` |
| ``circular_trajectory/fbp_fan.py``      | ~0.00220  | ``[-0.10, 1.01]`` |
| ``circular_trajectory/fdk_cone.py``     | ~0.00333  | ``[-0.07, 1.00]`` |

### Notes on the sync from ``main``

The ``main`` branch's 1.2.10 / 1.2.11 / 1.3.0 releases introduced several
changes which this update brings to the dev branch, adapted where
necessary for the arbitrary-trajectory kernel API:

- ``1.2.10`` FDK / FBP voxel-driven gather, ``ramp_filter_1d`` options,
  analytical constants, and the ``(sid/U)^2`` correctness fix: **ported**.
  Because dev's kernels take per-view ``(src_pos, det_center, u_vec,
  v_vec)`` arrays instead of closed-form ``sin(beta)/cos(beta)`` math,
  the new gather kernels use ``U_n = (P - S) . n`` (where
  ``n = u_vec x v_vec``) as the generalisation of the classical ``U``.
  For a canonical circular orbit this reduces to the textbook
  ``sid + x*sin(beta) - y*cos(beta)``.
- ``1.2.10`` cone / fan autograd ``distance_weight=1.0`` bug fix:
  **not applicable**. The dev cone / fan backward kernels were
  already correct (they never had that parameter), so the autograd
  adjoint identity holds on dev and is now protected by
  ``tests/test_adjoint_inner_product.py``.
- ``1.2.11`` gradcheck / ramp window tests / CHANGELOG: **ported**.
- ``1.2.11`` benchmark suite: **not ported yet** (dev's benchmarks
  directory stays empty).
- ``1.3.0`` SF-TR / SF-TT projector backends: **not ported**. SF relies
  on closed-form ``sin(beta)/cos(beta)`` math for the trapezoidal
  transaxial / rectangular axial footprints. Generalising SF to
  arbitrary per-view ``(S, C, u_vec, v_vec)`` trajectories is a
  non-trivial research effort (the "separable" part is not separable
  when the detector is not plane-aligned to the voxel axes) and will
  be tackled in a dedicated follow-up.

[Unreleased]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/compare/v3.0.0rc1...HEAD
[3.0.0rc1]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/compare/v2.3.0...v3.0.0rc1
[2.3.0]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/compare/v2.2.0...v2.3.0
[2.2.0]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/compare/v2.1.0...v2.2.0
[2.1.0]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/compare/v2.0.1...v2.1.0
[2.0.1]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/Linda-SophieSchneider/DiffCT-MLX/releases/tag/v2.0.0
