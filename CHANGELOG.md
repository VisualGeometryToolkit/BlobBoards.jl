# Changelog

## 0.8.2

- **Julia 1.13.4 or newer** (`julia = "1.13.4"`, was `"1.13"`), the stack's one Julia floor. On Julia 1.13.0 (macOS,
  Apple silicon) NLLSsolver 5.3.4's `updatesymA!` raises an `ArgumentError` from `Base.unaliascopy` of a
  `StaticArrays.SizedArray` under VisualGeometryToolkitCore's Levenberg–Marquardt route; on the same runners Julia
  1.13.4 runs it without error (RadiometricCamera 0.6.2, General #178313's review). The test, test/training, docs, gpu,
  examples and authoring environments carry the same floor; the pinned paper project bmvc2026/ keeps its own. No API
  change, no record change.

## 0.8.1

A patch: no public Julia name is added, removed or re-signatured (the two functions the change touches,
`_image_size_python` and `_write_opencv_python`, are the Python package's private bridge), and the Python package's
functions keep their signatures and returned files. The `blobboards` Python package is 0.2.2: its
`blobboards.correspondences` module drops the module constants `CAMERAS_MAJOR` and `OPENCV_COEFFICIENTS`, which no
documented function took or returned (neither is in `blobboards.__all__`), and `image_size(run_dir)` now goes through
Julia, as the module's other functions already did.

### Changed

- One owner of the camera body (owner directive 2026-12-01: no camera IO outside VisualGeometryToolkitIO). The Python
  package's `blobboards.correspondences` no longer reads or writes a camera itself:
  - `image_size(run_dir)` reads `camera_mocap.json` through IO's `load(BoundedCamera, …)` and Core's `extent` (Julia,
    `BlobBoards._image_size_python`), where it parsed the store's `cameras[0].image_size` in Python; an earlier store is
    refused by IO (the module's own `CAMERAS_MAJOR` check is gone).
  - `write_native_calibration` hands OpenCV's `K`, `dist` and poses to Julia (`BlobBoards._write_opencv_python`): IO's
    `opencv_camera` builds the camera, IO's one writer of the OpenCV shape, `save_opencv_calibration`, stages the export
    (it was hand-written in Python, a second writer of `fx fy cx cy k1…`; `OPENCV_COEFFICIENTS` is gone) and
    `convert_opencv_calibration` converts it, as before. The staged export now declares `unit = "mm"` (was
    `tvec_unit`); the native files are unchanged. A wrong-length `dist`, a skewed `K` or an image posed twice is refused by
    IO (`opencv_camera`, `save_opencv_calibration`, `convert_opencv_calibration`), as by the module's own checks before.
- `dev/convert_legacy_cameras.jl` is deleted: a one-off (2026-08/09) port of the legacy `camera_matrix` /
  `distortion_coefficients` camera files of old dataset copies, and a second reader of the shape
  `bmvc2026/src/cameras.jl` `upstream_camera` reads for the cameras of record — which is now its only reader. (It is
  in git history, 3c0ffa3, should an unconverted copy turn up.)

- The `[find_boards.track]` table is built by VisualGeometryToolkitCore's `construct_from_table` (the stack's one
  construction of a config from its table; a missing or refused value is an `ArgumentError` naming the section), where
  a copy of that construction stood.

- On VisualGeometryToolkitCore 0.14.1 and VisualGeometryToolkitIO 0.12.1 (`[compat]` floors `"0.14.1"` / `"0.12.1"` in
  every member that declares them), each the one owner of a concept this package restated:
  - `RulerTick` subtypes Core's `ParametricFieldVector{2, T}`, the stack's one `StaticArrays.similar_type` for a
    FieldVector whose one parameter is its eltype; its own `similar_type` method pair is deleted. A `RulerTick` stays a
    `RulerTick` under an eltype change as before (bit for bit: no board identity or byte pin moves).
  - The identity pins compare the hero board's re-save with its tracked v5 file through IO's `same_record` (the
    envelope aside, a number by value, a `Bool` strictly); the suite's own `_same_record` recursion is deleted.

### Duplication findings accepted as not the same concept (owner decision, 2026-12-02)

The upstream duplication gate (VisualGeometryToolkitCore's `check_duplication`, token similarity) reports three pairs
that are not one concept. The code is left as it is; the owner accepted them as false positives:

- `src/authoring/pdf.jl` `_xml_text` ⇔ IO's test helper `as_v4_rig`: both are one `replace` call, but one escapes XML
  text for the PDF's XMP metadata and the other rewrites a test fixture's JSON keys to an old schema.
- `src/board_output.jl` `_recorded_density` ⇔ IO's `colmap_model`: the same `x === nothing ? nothing : f(x)` shape,
  but one writes a raster output's density as a file number and the other names a lens's COLMAP camera model.
- `src/training.jl` `_augmentation_homography` ⇔ Core's `_refine_strategy`: both are fallback methods that throw an
  `ArgumentError`, but one refuses a non-homography detection model for the perspective augmentation and the other
  refuses an optimization strategy a LevenbergMarquardt refine cannot run.

### Fixed

- `python/tests`' GPU parity test (`test_find_boards_matches_julia_gpu`, skipped without a GPU) read Julia's
  `find_boards` results as 0.7's `(uid, model, quality, scored)` tuples, a `BoundsError` since 0.8.0's
  `uid => FoundBoard`; it reads `board.correspondences.weights`. The four board TIFFs' byte pins are 0.8.1's (the
  version they print).

## 0.8.0 (2026-12-01)

A breaking release on VisualGeometryToolkitCore 0.14 (`[compat]` VisualGeometryToolkitCore `"0.14"`,
VisualGeometryToolkitEstimation `"0.13"`, VisualGeometryToolkitFeatures `"0.10"`, VisualGeometryToolkitIO `"0.12"`,
LocalOptimizationDoneRight `"0.8"`), whose estimators are `solve(problem, algorithm)`. The task verbs `find_boards`,
`track_boards` and `find_board` are unchanged.

### Changed (breaking)

- Estimation's readers take their type first: `optimization_strategy_from_toml(P, table)`, `scoring_from_toml(P, table)`
  (`board_ransac_from_toml` and the tests follow).

- A configuration's class is named by its problem type (VisualGeometryToolkitEstimation 0.13, the owner's ruling of
  2026-11-30): `board_ransac_from_toml(P, d; defaults, section)` reads the strategy for the class of the arm's problem type
  `P` (was `board_ransac_from_toml(P, class::Symbol, d; …)`, the class a second spelling of `P`).

- Fixed: Python's `find_boards` (BlobBoardsPythonExt) still called `board_ransac_from_toml(P, class, table)`, a
  `MethodError` on every call. Its arm is now built through the arm's one reader (`_geometry_from_keywords`, the
  homography or pose arm at the caller's `outlier_halfwidth` and `min_inliers`), tested without Python.

- The blob adaptation's iteration budget is read with VisualGeometryToolkitCore's `iteration_budget(stops)` (the stops'
  one budget reading); the private `_stops_budget`/`_has_budget` copy is deleted. Stops without a `StopAfterIteration`
  stay an `ArgumentError` (Core's message, naming it); stops composing two now run the least of their budgets (were
  refused). Bit-identical.
- **Renamed** (`fit_` and `find_` name kinds, check_naming R15): `fit_rng` → `board_rng`, `board_fit_keywords` →
  `board_solve_keywords`, `find_boards_table` → `read_find_boards_table` (beside `read_run_config`); same values.
- **Renamed** (one owner per name, check_duplication; DUPLICATION.toml deleted): `default_config_path` →
  `run_config_path` (VisualGeometryToolkitEstimation owns `default_config_path`, the path of its own file), and the
  board-overlay Makie recipe `board`/`board!` → `projectedboard`/`projectedboard!` (type `ProjectedBoard`;
  VisualGeometryToolkitCore owns `board`, a target's physical board); same arguments and drawing.
- The models a board fit returns are spelled as their types (check_naming R20): a pose is a `CameraExtrinsics` (was
  `Extrinsics3`), a pinhole lens `Lens(Perspective())` (was `Pinhole()`), a descriptor match
  `Attributed{Correspondence{Int, Int}, NNMatchMeta}` (was `NNMatch`).
- **A board is found as a `FoundBoard`, not a tuple.** `find_board` returns `nothing` or a `FoundBoard(fit,
  correspondences)`: `fit` the board's `FitResult` (the RANSAC find's, or the guided local optimization's that
  polished it), read by field (`fit.u`, `fit.metadata.quality`, `fit.retcode`), `correspondences` the scored set with
  its `weights` column. `find_boards` returns `Vector{Pair{String, FoundBoard}}` (`uid => board`; was the
  `(uid, model, quality, scored)` tuples), and so do its frames and pre-extracted forms and the serial oracle.
- **An arm's settings are its algorithms.** Each geometry arm holds `ransac::Ransac` — its scorer (the Student-t +
  uniform marginal at the arm's half-width), its local-optimization strategy and its `RansacConfig` — and
  `min_inliers`: `HomographyGeometry(; ransac, min_inliers)`, `PoseGeometry(camera; ransac, min_inliers,
  pose_disambiguation, undistortion)`, `RadialHomographyGeometry(image_size; ransac, min_inliers)`. The fields and
  keywords `outlier_halfwidth` and `local_optimization_strategy` and `FindBoardsConfig.ransac_config` are gone (one
  value per setting); a `ClassDefault()` scorer or strategy is refused (the guided final fit runs the same two from the
  RANSAC's seed, `LocalOptimization(ransac.local_optimization_strategy; scoring = ransac.scoring)`).
  `board_ransac_from_toml(P, class, table; defaults)` builds an arm's `Ransac` from its TOML table (it replaces
  `geometry_local_optimization_strategy`); `radial_geometry_from_toml` takes the arm's problem type `P`.
- `find_board(geometry, board_features, image_features; extent, rng, …)`: the arm leads (was a camera token) and the
  per-board inputs are the solve's context and stream, `extent = Rect(bundle, :world)` and `rng =
  board_rng(config.ransac_seed, uid)`; `board_solve_keywords` and the `fit_kw` and `resolve_pose_ambiguity` keywords
  are gone. `find_board` takes no `refine_workspace` keyword: each solve owns its RANSAC workspace.
- **The planar pose ambiguity is an algorithm.** `PlanarPoseDisambiguation(refine::LocalOptimization; min_separation
  = deg2rad(4), same_basin = deg2rad(1))`, a refine on the pose arm's `AbsolutePoseProblem` (`RefineProblem(f, θ₀,
  (; extent, mirror_center))`): it reflects the find's pose, refines both branches by the same seeded local
  optimization and keeps the one of higher score; `metadata = (; candidates, selected, separation)`. The pose arm's
  `pose_disambiguation` holds it (`nothing` by default; was `resolve_pose_ambiguity::Bool`). Same gates, same solves
  in the same order; the branch log is unchanged.
- **The undistortion policy is a value.** `PoseGeometry`'s `undistortion` is `nothing` (raw pixels, the default) or
  `GlobalUndistortion()` (was `:none` / `:global`); the TOML tags `"none"` and `"global"` are unchanged
  (`UNDISTORTION_TAGS`).
- **Run configuration version 2** (`config_version = 2`, `BB_CONFIG_VERSIONS`, VisualGeometryToolkitCore's
  `ConfigVersions`): the arm's find is the table `[find_boards.geometry.ransac]` (`scoring = { type =
  "student_t_uniform", outlier_halfwidth }`, `local_optimization_strategy`, `min_trials`, `max_trials`,
  `success_prob`), and the pose arm's disambiguation `pose_disambiguation = { type = "planar_pose_disambiguation" }`
  or `"none"`. `read_run_config` migrates a version-1 file (no `config_version`: every configuration before 0.8, the
  paper's included) value for value: `[find_boards.ransac]` moves whole, the geometry's `local_optimization_strategy`
  joins it, `outlier_halfwidth = h` becomes its scorer, `resolve_pose_ambiguity = b` the disambiguation or `"none"`.
  A version-1 file that tuned only `[find_boards.ransac]` (no `[find_boards.geometry]`) keeps the default arm: a
  geometry table without a `type` inherits configs/default.toml's, as an absent table does.
  `write_config` writes version 2. A version-1 name in a version-2 file is refused, naming the current one.
  The run-config hash (`canonical_config_json(config_dict(FindBoardsConfig()))`) is re-pinned: a layout-only
  identity move (759414ed… → ba8e5b8a…), the values unchanged. The annotation `config_hash` does not move (it hashes
  the arm's RANSAC budget under the key it always did; pinned in the suite).
- **The blob adaptation is an ensemble solve.** `adapt(detections, img; config = AdaptConfig(), device)` →
  `solve(EnsembleProblem(BlobBatch(detections, img), length(detections)), BlobAdaptation(; …), EnsembleKernel(device);
  stops = blob_adaptation_stops(; max_iter, rtol))` (VisualGeometryToolkitCore 0.14's `EnsembleProblem` batch form, one
  item per detection, a `FitKind`), and `adapted_blobs(result)` the kept blobs (`adapt`'s return value, the same
  `BlobDetection`s in the same order). `adapt` and `AdaptConfig` are gone: `AdaptConfig`'s settings are
  `BlobAdaptation`'s fields, its `max_irls_iter` and `rtol` the solve's `stops`, Core's criteria
  `StopWhenIncrementLess(rtol) | StopAfterIteration(max_iter)` evaluated per blob in the kernel (a `stops` with no
  `StopAfterIteration` is refused: the budget). The result is an `EnsembleResult`, one entry per detection: `u[i]` its
  `BlobDetection` or `nothing` where a gate dropped it, `retcode[i]`/`stop_rule[i]` its termination record (a dropped
  blob's too: `(InitialFailure, NoRule)` never fitted, `(Failure, NonFinite)` a singular solve, `(Failure, ShapeGate)`
  the frame gates), `nsteps[i]` its iterations (new), `rms` NaN. `FindBoardsConfig`'s field `adapt` is
  `blob_adaptation::BlobAdaptation` and `blob_adaptation_stops`; the keyword `adapt_config` of
  `extract_image_features`, `describe_detections` and `adapt_detections` is `blob_adaptation` and `adaptation_stops`;
  `trace_pipeline`'s `adapt_arms` are `BlobAdaptation`s, solved with its `adaptation_stops`. Same frames, bit for bit
  on the CPU and the GPU. Without a `find_config`, `trace_pipeline` records its stops in the trace's
  `FindBoardsConfig`, so stops not of the form `blob_adaptation_stops(; max_iter, rtol)` are an `ArgumentError` before
  any work (they failed to convert after the adaptation ran).
- **Run configuration version 3** (`config_version = 3`, decision 11): `[find_boards.adapt]` is
  `[find_boards.blob_adaptation]`, its `max_irls_iter` and `rtol` `[find_boards.blob_adaptation.stops]` `max_iter` and
  `rtol`. `read_run_config` migrates a version-2 file (and a version-1 one through both steps) value for value; a
  version-2 name in a version-3 file is refused, naming the current one; the retired keys `init` and `store` move with
  the table and still warn. The configs of record (bmvc2026's, CaliBlobs' and icra2026's, read in place) load to the
  same values. The run-config hash is re-pinned for the layout (ba8e5b8a… → 63d0cd75…): version 2's default tree
  migrated is version 3's. The annotation `config_hash` does not move (it hashes the adaptation as version 2's
  `[find_boards.adapt]`).
- **Run configuration version 4** (`config_version = 4`): the blob adaptation's weight model is a type field,
  `BlobAdaptation(; weighting = SpatialWeighting())` (`weighting = nothing`: the posterior weight alone), stored as
  `[find_boards.blob_adaptation] weighting = "spatial"` or `"none"` (a tag); the Bool field and key `spatial_weighting`
  are gone. `read_run_config` migrates a version-3 file (`spatial_weighting = true` → `"spatial"`, `false` →
  `"none"`) and every earlier one through the steps; `spatial_weighting` in a version-4 file is refused. Same weights,
  same bits. The run-config hash is re-pinned for the layout (63d0cd75… → 406f5b2b…); the annotation `config_hash`
  does not move (it hashes the weighting as version 2's `spatial_weighting`).
- **The training optimizer is a type** (the training extension): `TrainingConfig(; optimizer = AdamW)` takes an
  Optimisers.jl rule type, `AdamW` (the default) or `Momentum` (was the Symbol `:adamw` or `:sgd`, an unknown one an
  `error`); a stored spelling is a tag of the extension's `OPTIMIZER_TAGS` (`"adam_w"`, `"momentum"`; the retired
  `"adamw"` and `"sgd"` are refused, naming their successors). Same rules, same updates.
- `track_boards` keeps one find cache per track: `init(EstimationProblem(f, (; extent)), ransac; rng)` on its first
  warm frame, then `solve!(reinit!(cache; f, p, rng = board_rng(seed, uid)))` per frame (was a fresh solve per frame):
  the same draws, the same bits, the workspace kept.

### Added

- `board_raster(board)` (public): a loaded board's raster (`load_board`'s result), the image its features are extracted
  from, through the content-addressed scratch cache (was the private `_board_raster(image_path, bundle, config_hash;
  density)`, which a dependent's experiments reached). Same pixels.
- `SpatialWeighting` (public): `BlobAdaptation`'s spatial weighting, its `weighting` field's default.
- `board_ransac_toml(r::Ransac)` (public): a board fit's `Ransac` as its TOML table, the inverse of
  `board_ransac_from_toml` (was the private `_ransac_toml`). A downstream package writes its own board fits with it
  (CaliBlobs' `[board_refinement.ransac]`).
- A host package's run config: `read_run_config(path; versions)` and `write_config(path, config; extra, versions,
  tables)` take the host's converter (a VisualGeometryToolkitCore `ConfigVersions` that delegates `find_boards` and
  `descriptor` to `BB_CONFIG_VERSIONS`). The reader migrates the whole file through it and key-checks `[descriptor]`
  as for BlobBoards' own files; the writer stamps the host's `config_version` and each delegated owner's under
  `[config_versions]`. `read_run_config` also returns the whole file at the current version (`tables`). Without
  `versions`, both behave as before.
- `test/training/`: the training extension's test environment (`BlobBoardsTrainingExt` with its seven trigger
  packages), outside the workspace so its root Manifest never resolves Reactant or Enzyme, and its test
  (`TrainingConfig`, `OPTIMIZER_TAGS`, the Optimisers rules, the descriptor network). `test/training/README.md`
  says how to run it, locally and on the cluster.

### Changed

- The board fits are Estimation 0.13's algorithms: the find `solve(EstimationProblem(f, (; extent)), Ransac(;
  scoring, local_optimization_strategy, config); rng = board_rng(seed, uid))` on `HomographyProblem`,
  `AbsolutePoseProblem` or `RadialHomographyProblem` (was `find_homography`, `find_absolute_pose`,
  `find_radial_homography`), and the guided refit and the pose-ambiguity branches `solve(RefineProblem(f, θ₀, (;
  extent)), LocalOptimization(strategy; scoring))` (was `locally_optimize`). Results are read by field (`r.u`,
  `r.metadata.quality`) and `weights(r)`.
- No exception to the duplication gate: DUPLICATION.toml is deleted. The defaults are read by Core's `toml_default`
  directly (`toml_default(_TOML_DEFAULTS, table, key)`; the package's `_dflt` and its `_board_dflt`,
  `_pattern_dflt` and `_raster_dflt` siblings are gone); the adaptation's launch policy is Core's `OnBackend(backend;
  workgroupsize = 256, host_workgroupsize = 1)` (was `_adapt_groupsize`); the training gallery's ONNX provider is
  `KernelAbstractions.isgpu(device) ? :cuda : :cpu` (was `_execution_provider`). The adaptation's per-blob record is
  the record its stops return, Core's `(Success, IncrementSize)` and `(MaxIters, IterationCap)` (was
  `irls_termination`). Same values, bit for bit on the CPU. The arm's `[find_boards.geometry.ransac]` reader takes its
  key list and its `RansacConfig` fields from Core's `allowed_keys` and `read_table` (the package's `_allowed_keys`
  synonym and its hand-written field walk are gone), and the arm's seeded local optimization has one spelling (the
  pose disambiguation's TOML loader builds it through the guided final fit's step).
- The adaptation's per-blob convergence test is VisualGeometryToolkitCore's `StopWhenIncrementLess(rtol)` (Core 0.14, set 3),
  evaluated in the apply kernel on the blob's model parameters (`rtol` at the accumulation precision); the kernel's own
  copy of the increment rule is gone. Same values, bit for bit on the CPU and the GPU.
- `max_detections`' uncapped count is read and written by VisualGeometryToolkitCore's one TOML encoding,
  `toml_unbounded` and `unbounded_from_toml` (Core 0.14, C2): `typemax(Int)` is still the string `"unbounded"`, so no
  stored file changes; the package's own converter (`_max_detections`) is gone. A value that is neither an integer nor
  `"unbounded"` is still an `ArgumentError`, its message now naming the key as `` `max_detections` ``.
- `bmvc2026/`, the paper project, stays on its released environment: it reproduces with BlobBoards 0.7.4 on the Core
  0.13 stack, and is no longer a member of the workspace nor in the naming and duplication gates.
- The engine's board fits reuse their workspaces again, through Core's cache API (the 0.7 per-thread workspace pools
  were deleted with the move to `solve`): each agenda entry holds its board's fit caches, the find's `Ransac` cache
  and the guided refit's `LocalOptimization` cache, `init` on the board's first fit and `solve!(reinit!(c, …))` over
  the rounds. A cache's result aliases its buffers until its next solve, so the caches are the board's rather than a
  thread's: the engine reads a board's fit in the round that made it, before the board's next fit, and a committed
  board leaves the agenda. `find_board` takes them as `fit_caches` (the engine's); without, each fit solves on its own
  as before (the serial reference, the tracker's own cache). Same results, bit for bit (cached ≡ one-shot on the
  homography and pose arms; serial oracle ≡ engine bit for bit); the engine allocates 8–9 % fewer bytes per
  `find_boards` call on an 8-board scene.
- The pose disambiguation's selection is VisualGeometryToolkitEstimation's `LikelihoodRatioSelection(refine;
  stop_on_failed_first = true, undecided_keeps_later = true)` on the seed and its reflection; the package's copy of
  the selection rule is deleted. The reflection, its separation gate, the slide-back and the result record stay the
  package's (`PlanarPoseDisambiguation`). Same results, bit for bit (6000 direct calls and the engine's pose arm
  against the deleted copy; the failed-seed arm is a test item).

## 0.7.4 (2026-11-24)

On VisualGeometryToolkitCore 0.13 (`[compat]` in the package, `test/`, `gpu/`, `examples/` and `bmvc2026/`;
bmvc2026 also VisualGeometryToolkitEval 0.10). Core 0.13 installs every artifact into the ARTIFACT STORE
(`artifact_store()`: `VGTK_ARTIFACT_STORE`, the site profile `VGTK_SITE` names, a preference, else the depot, refused on
a cluster): the descriptor networks and the example data (`[descriptor] model = { artifact = … }`, `example_data`) now
install there through the same `install_artifact` call, so a cluster's jobs share one copy on its project space. The
ONNX runtime binary stays in the depot. No API change.

bmvc2026 follows the stack's storage design: its tiers are DataArtifacts `tree` entries of
`configs/data_artifacts.toml` (their `mount_dir`, `dir` and `filter` are the file lists; each reproduces its published
git-tree-sha1), `scripts/fetch_data.jl` installs them (`fetch_data!`), `scripts/make_zenodo_artifacts.jl` packs and binds
them through `pack_artifacts` (its own packer is gone), `src/data.jl` binds the catalog's view (`catalog_view`) without
the `BlobBoards.data_dir()` rung (the site profile's data root takes its place), and `configs/reproduce.toml` names no
machine path.

bmvc2026 is ported off the Eval 0.8 caching API that Eval 0.9 retired (see 0.7.2): every run is a VisualGeometryToolkitEval
`Product` (`<[experiment] layout…>/bmvc2026/<name>/<key>`, keyed by the config of record, the code it runs and its
upstream products), every driver produces through `produce`, the pose-error cells and the hand-eye fit are products,
and the stages declare their products or are checks. Results move to that layout; the runs of record were regenerated
from the published inputs and their paper assets compared with the deployed ones. The records' time origin carries the
capture clock's UTC offset (`[mocap] utc_offset`), as VisualGeometryToolkitIO 0.11.1 requires; the formats test pins
IO's current record schemas.

The detection operating point's tuning session is catalogued: `bb_absolute_pose_tuning_260521` (record `bb_260521`, a
placeholder until it is deposited) holds the 260521 bb captures, the latest surviving copy of the camera store the
tuning runs of record read (theirs is lost; the copy differs only in its provenance run key, its sha256 now stated in
`configs/detection_cv.toml`) and its calibration export, so every experiment of the paper names its data.

**The detector of record recovers its oblique boards.** VisualGeometryToolkitFeatures f0246942 (2026-11-10) stopped
searching the boundary DoG slices of each octave and dropped unrefined extrema; with one upsampling and three scales
the run config of record then lost boards on oblique frames (1274 of the paper run's 1346 poses on the bb subset,
against 1330 with the old kernel restored). Features 0.9.11 makes the scale ladder a setting (`asift_detect`'s
`upsample` count, `nb_scales`, `nb_octaves`), forwarded here as `[find_boards.detect] upsample`, `nb_scales` and
`nb_octaves` (`DetectConfig`; `upsample` is now a count, `nb_octaves = 0` Features' default). The run configs of record
detect with upsample = 2, nb_scales = 3, nb_octaves = 10 (searched σ 0.57 … 460 px). The detector-ladder CV
(`scripts/detector_levels.jl`, `configs/detector_levels.toml`; a `reproduce.toml` stage) evaluates seven ladders on the
tuning session 260521 under the half-width CV's split and criterion; a ladder is eligible only if its searched range
holds the record-era 0.90 … 290 px (interior and refined), and the selection is the eligible one of best mAA, a tie
broken by seconds per frame, then memory, is the challenger; it replaces the incumbent A (the owner's design: one
upsampling more and one octave more) only when its paired frame bootstrap P(better) is ≥ 0.95, the joint CV's
incumbent rule (VisualGeometryToolkitEval's). On 260521 the best eligible ladder is C (upsample 1, nb_scales 10,
nb_octaves 9: mAA 0.4093, 1756 boards, 1.35 s/frame, 78 GiB) against A (0.4090, 1765 boards, 1.42 s/frame, 68 GiB): a
gain of 0.0003 mAA that the frame bootstrap does not resolve (C wins 56% of resamples, A 38%, B 6%), and A recovers
more poses on the bb subset (1341 at the half-width of record; C 1326 at 0.9646 px against A's 1332), so A is kept.
Base (0.3758, 1481 boards), E (= A on this session; σ tops out at 230 px), D (finest σ 0.91 px) and F (= C; 212 px)
are reported, not eligible. The record is `tuning/bmvc2026/detector_levels/0ba0995f05da891e` (2026-11-24, the release tree from General, RTX
PRO 6000): A kept, P(better) of C 0.568. `[compat]` floors at the gated versions everywhere:
VisualGeometryToolkitCore 0.13.3, Features 0.9.11, IO 0.11.2, Estimation 0.12.2, LocalOptimizationDoneRight 0.7.3;
bmvc2026 on VisualGeometryToolkitEval 0.11 (a figure config's `[render]` keys its product as `render_files`; the launch
examples name the `vcai` profile). The annotation and run-config hashes move (`test/suites/identity_pins.jl`, re-pinned):
`[find_boards.detect]` holds three new values, so an annotation run of 0.7.3 is not reused by 0.7.4's.

**Outlier half-width 0.9646 → 1.716 px.** The 2026-10-09 one-axis half-width CV (`configs/halfwidth_cv.toml`: split
`blobboards_cross_session`, tune on 260521/bb, mAA@10 mm of the inter-board relative pose's translation, coarse grid
16^(i/7) on [1, 16] with the edge extension, 12-point fine stage, 1000-resample frame bootstrap) rerun on the detector
of record: optimum 1.716 px, inside the 2026-10-09 run's interval [0.965, 2.208]; its curve reproduces that run's
level and shape (mAA 0.4089 at 2.21, 0.4070 at 4.88, 0.4053 at 16). The record is
`tuning/bmvc2026/detection_cv/6ec5ea34c5f30021` (2026-11-24, the release tree resolved from General, on an RTX PRO
6000): 1.716 px, frame-bootstrap 90% interval [1.46, 2.84] px. The first run (2026-11-22, a B200, Features and Core
from source) selected the same 1.716 px with [1.0, 2.84]. The interval's lower end is device- and build-dependent, not
a seeding fault: the bootstrap's draws are the same (seed 20261009, same frames), and the same tree on the same device
gives the same interval bit for bit (two RTX PRO 6000 runs). But the curve is flat (0.0011 mAA over [1, 2.84]), so
detections that differ at the 4th decimal of mAA between devices and builds (0.40887 against 0.40894 at 2.21 px) move
the argmin of a share of the resamples between neighbouring grid points, and with it the 5% quantile. On the regressed
one-upsampling detector the same CV is flat (mAA 0.3743–0.3754 over [1, 52.5]; optimum 13.4, interval [1.49, 16]), so
that detector could not reproduce the 2026-10-09 curve. 5 px (the paper run's value) is 0.0018 mAA below the peak
(0.4071 against 0.4089) and outside the interval. Bb-subset poses with the detector of record: 1332 at 0.9646 px, 1341
at 1.716, 1344 at 5. The half-width CV is a `reproduce.toml` stage (`halfwidth_cv`), and its record is what
`test/operating_points_tests.jl` holds the configs to; the joint CV's incumbent (`configs/detection_cv.toml`) carries
the new half-width.

**The paper's half-width sentence is edited** (owner's approval, 2026-11-22): `papers/blob_boards_bmvc.tex` stated
a = 5 px (the paper run's value); it now reads the generated `\bbSetHalfwidthPx` (1.716, `make_supp_tables.jl` at 4
significant digits) and says the value was cross-validated on a separate capture session (mAA@10 mm; a flat optimum),
its frame-bootstrap interval the record's (`\bbSetHalfwidthCiLoPx`–`\bbSetHalfwidthCiHiPx`, generated from the
half-width CV record by `make_supp_tables.jl`).

**The run of record of 0.7.4** (2026-11-24): BlobBoards `cc2057c`, a clean clone resolved from General
(VisualGeometryToolkitCore 0.13.3, Eval 0.11.0, Features 0.9.11, LocalOptimizationDoneRight 0.7.3, Estimation 0.12.2,
IO 0.11.2; Julia 1.13.4), every stage of `configs/reproduce.toml` on an RTX PRO 6000 of the vcai cluster, results in
its profile's results root. The numbers that move against the published paper (AprilTag and ArUco: every number
unchanged):
- poses on the bb subset (`\bbDetPoses`) 1346 → 1341;
- unoccluded medians: rotation 0.46 → 0.45°, attitude rotation 0.58 → 0.57°, medium boards 0.43 → 0.42°, small boards
  0.49 → 0.48°; rotation P90 large 0.98 → 0.99°, medium 0.99 → 1.02°, small 1.76 → 1.51°; small boards' detection
  78 → 77 %; translation medians unchanged;
- occlusion: detection at 50 % 69 → 70 %, at 70 % 49 → 51 %; rotation median at 50 % 1.05 → 1.04°, at 70 %
  0.89 → 0.83°; translation median at 10 % 3.9 → 3.8 mm, at 70 % 3.6 → 3.7 mm, range 3.6–4.0 → 3.5–4.1 mm;
- hand-eye: BlobBoards' rotation residual 0.27 (table 0.270) → 0.272° (one more digit; the fit is unchanged);
- timing (another machine): BlobBoards mean 2.03 → 1.89 s, median 1.84 → 1.47 s, standard deviation 2.18 → 2.75 s;
- the settings table: half-width 5 → 1.716 px (interval 1.46–2.84), adaptation IRLS cap 20 → 100 (2026-11-11);
- **flips (> 10°), BlobBoards without / with the likelihood-ratio test: 45 / 33 (12 corrected) → 22 / 23 (−1)**: the
  new detector and half-width halve the flips before the test, and the test no longer reduces them. This reversed the
  paper's claim that the test corrects flips; by the owner's decision (2026-11-24) the claim is reworded to what the
  record shows (`papers/blob_boards_bmvc.tex`, the planar-ambiguity paragraph and the flip table's caption): the new
  detector and half-width halve the flips, and the test is neutral at this operating point. The diagnostics (scratch runs of
  the flip table's whole chain at BlobBoards `cc2057c`, the run configs' half-width changed in both, nereus, jobs 10949
  and 10951), BlobBoards flips without / with the test:

  | half-width | without | with |
  |---|---|---|
  | 0.9646 px | 24 | 23 |
  | 1.716 px (the record) | 22 | 23 |
  | 5 px (the paper run's) | 26 | 28 |

  The half-width does not explain it: at the paper run's 5 px the test is still neutral (−2 within the run's
  variation). What moved is the detector: since the paper run the flips before the test halve at every half-width
  (45 → 22–26), and the few that remain are no longer the ones the test corrects. AprilTag and ArUco: 124 and 152 in
  every run.

The submitted paper's generated assets are REPLACED by this record's (the owner's approval of 2026-11-24, Eval's
`replace_submitted`): every number above, the tables and figures under `papers/figures/`, and the images the asset
stages draw (`papers/images/`: the adapted and pipeline panels, the pattern variations, the validation overlays, the
intro overlay, the occlusion picks). Until now `papers/` held the published snapshot.

Follow-up (not this release): the likelihood-ratio test is neutral at all three half-widths of the diagnostics,
because the new detector leaves few flips it could correct; the open question is whether the test is still worth its
cost at this detector (measured on the tuning session 260521), not a half-width of its own.

Known issue (follow-up): two runs that share a results root race on the board-gallery cache file
(`results_root()/cache/board_features_*.jld2`, `BoardGallery`): a second process opened the file while the first was
writing it ("Did not find a Superblock") and failed. The records of 0.7.4 ran their CVs one after the other. The cache
should be keyed per product, or written atomically under a lock as VisualGeometryToolkitCore's store is.

`scripts/detection_cv.jl` refused every run since 2026-11-12: its validation-scene check compared the session against
the wrong path component of `[inputs.images]`. Fixed; its frames, camera, network and gallery now come from
`src/invariance_cv.jl`, which the detector-ladder CV shares.

## 0.7.3 (2026-11-21)

On VisualGeometryToolkitCore 0.12 and VisualGeometryToolkitIO 0.11 (`[compat]` in every workspace member's entry), with
LocalOptimizationDoneRight 0.7.2. Their radiometric types and kinds (vignetting, the environment light, the panorama record)
moved to the Visual Radiometry Toolkit and PanoramaStitching; BlobBoards uses none of them. No API change. An authored board
names 0.7.3 where it names the version, so its bytes differ from 0.7.2's there.

## 0.7.2 (2026-11-16)

On VisualGeometryToolkitCore 0.11, Estimation 0.12, IO 0.10.6 and Features 0.9.7, with LocalOptimizationDoneRight 0.7.1
(`[compat]` in every workspace member's entry; bmvc2026 also Eval 0.9.2). No API change.

Core 0.11.0 reports a host-LM tolerance stop on a finite step as `Success` (it used to be `Stalled`). BlobBoards reads
no host-LM verdict: its convergence record is the detector's IRLS (`retcode`, `stop_rule`, through Estimation's
`irls_termination`), and it never reads the `worst_retcode` of `find_homography` or `find_absolute_pose`. Detections
and board geometry are unchanged; an authored board names 0.7.2 where it names the version (the TIFF Software tag,
the PDF Creator, the sheet footer), so its bytes differ from 0.7.1's there.

The GPU readme row's environment takes `test/Project.toml`'s GPUCompiler ≤ 1.9 and LLVM ≤ 9.8.0 bounds. The
install line resolves CUDA 5.11.1, and with GPUCompiler ≥ 1.10 its 3-argument `link_libraries!` override is
deprecated, so the row's first kernel failed under `--depwarn=error`.

bmvc2026 needs its held Eval 0.9 / IO 0.10 port (on port-eval09 for the owner); the package itself is unaffected. Core
0.11 admits no Eval 0.8, and bmvc2026 still calls the Eval 0.8 caching API that Eval 0.9.0 removed (`cached_result`,
`keyed_cell_dir`); its formats test still expects the record schemas from before IO 0.10 (`vgio/transforms/v4`,
`vgio/rig/v9`, a target type `planar`).

## 0.7.1 (2026-11-14)

- **The `blobboards` Python package (0.2.1) no longer touches a Julia host's environment.** Imported from Julia through
  PythonCall (`pyimport("blobboards")`, as BlobBoards' own test suite does), its first call ran `import Pkg`,
  activated `authoring/` and instantiated it inside the host session: under `Pkg.test` (whose LOAD_PATH holds no
  `@stdlib`) that failed with `Package Pkg not found in current path`, and elsewhere it re-pointed the host's active
  project. With Julia as the host it now only runs `using BlobBoards` in that session's environment; from Python
  (juliacall the host) it activates `authoring/` as before.

## 0.7.0 (2026-11-13)

On the VisualGeometryToolkit wave-10 stack: VisualGeometryToolkitCore 0.10, IO 0.10, Features 0.9,
Estimation 0.11 (floor 0.11.1, the registry resolve; bmvc2026 also Eval 0.8), with LocalOptimizationDoneRight 0.7. Breaking:

- **The stack's terminology** (Core 0.10: detection, correspondence, observation; `check_naming` refuses the old
  words). No alias for any old name:
  - `load_cspond_sets` → `load_correspondence_sets`; it returns Features' `CorrespondenceSet` (was `CspondSet`):
    per board blob, its reference patch and its observations in the camera images (a track).
  - `find_boards`' fourth element is Core's `Correspondences` set (`ScoredCorrespondence` rows, was
    `Csponds`/`ScoredCspond`); its content is unchanged.
  - Python: a board's dictionary key `n_csponds` → `n_correspondences` (`find_boards`, `BlobBoards.find_boards`
    through PythonCall); the `blobboards` Python package is 0.2.0.
  - "measurement" is out of every name and of the prose (observation, or the experiment it meant); the
    stack's observation-noise convention is `conventions/observation-noise.md`.
- **A pose model projects through its posed camera** (`PosedCamera(model(camera), pose)`, Core's `plane_map`) on
  both pose arms. Under `undistortion = :global` the guided association now applies the same cheirality test as
  under `:none` (Core's `transfer_ellipse(::PosedCamera, _)`): a board blob behind the camera transfers nothing,
  where the bare plane homography imaged it as a (spurious) ellipse. In front of the camera the transfer is
  bit-identical.
- **`BoardDetection` → `BoardObservation`** (no alias): one board observed in one frame, its fitted model with
  quality and inlier count; `track_boards` returns each board's track, `Dict(uid => Vector{BoardObservation})`.
- **`adapt` fits a blob with 10–19 usable samples isotropically** (one curvature, θ₄ = θ₆, θ₅ = 0) instead of refusing
  it: the 4-parameter path solved θ₁…θ₄ against a shape gate that read θ₅ = θ₆ = 0, so every such blob came back
  `:not_peak` at its seed (`InitialFailure`). Fewer than 10 samples stays invalid. Small, faint and clipped blobs are
  now adapted; adapted frames and `count_rejected` move accordingly.
- **`find_boards`' `max_detections` is `detect_blobs`' cap** (Features' `spread_strongest`: about that many of the
  strongest, spread over the image, applied per polarity group), not the top-N by |response|. With a finite cap
  (the default is unbounded) the kept detections, and so the boards found and `build_tracks`' training data, change.
- **Board files are `blobboards/board/v7.0`, pattern files `blobboards/pattern/v5.0`** (VisualGeometryToolkitIO 0.10's
  envelope): the record states no `units` block of its own; the file's `units` object (the world length, `dpi`, on a
  point grid the length role `pattern` in pt), `generator` (IO and BlobBoards, with their versions) and `conventions`
  are written by IO's `write_record`. Every earlier board and pattern file (v1–v6, v1–v4) still loads, through its
  version step, with its stored identity; `VisualGeometryToolkitIO.vgio_migrate` rewrites one. No board's uid or QR
  code moves (`IDENTITY_SCHEMA` stays `blobboards/board/v4`).
- **Python `blobboards.correspondences` goes through VisualGeometryToolkitIO** (no Python copy of its formats):
  `load_correspondences(run_dir, convention)` reads IO's `save_correspondences` export of the run
  (`vgio/observations` + `vgio/rig`), one entry per (frame, target) — `t`, `image`, `sensor`, `target`,
  `object_points` (mm, on the target's surface: a calibrated target's measured points, which the old reader
  refused), `image_points` — where it was one entry per frame with `keys`; `write_native_calibration` writes the
  OpenCV export and converts it with IO's `convert_opencv_calibration` (the current camera store and poses);
  `opencv_lens_record` is deleted (IO's `opencv_lens`); `calibrate_opencv` and `save_matlab` take one target's views.
- **Annotation and run-configuration hashes move** (`config_hash`, `canonical_config_json`, the bmvc2026 run keys):
  they are the SHA-256 of VisualGeometryToolkitIO's canonical JSON, whose numbers are RFC 8785's in IO 0.10
  (`1.0e-6` is written `0.000001`), the stack's one deliberate re-id. The configuration trees are unchanged; board
  identities do not move.
- **`reserve_workspace!` is deleted** (no alias). A descriptor network's ONNX runs (`describe`, and the CUDA extension's
  device-tensor runs) go through VisualGeometryToolkitFeatures' `onnx_run`, which charges the session's arena growth to
  the ASIFT detector's device budget; the warm-up that tried to make free memory truthful instead is gone. Until now
  the runs bypassed Features' accounting, so the detector's plans could be sized too large by what the arena grew.
- **A track trace stores no decoded frames** (the owner's "RAW + results only" rule): `TrackTrace`'s `keep_frames`
  (`:thumbs` / `:full`, PNGs of decoded video frames in the bundle) is deleted; a replay always re-decodes each frame
  from the source video by its index, as `:none` did. The manifest is `blobboards/track_trace/v3.0` (no
  `keep_frames`); a v1 or v2 bundle still loads, its policy and any PNGs it kept ignored.
- **One TIFF codec in the stack** (owner ruling): a `Tiff` board output and `rasterize_pdf`'s page go through
  VisualGeometryToolkitIO's `write_tiff` / `read_tiff` (libtiff; byte-identical board TIFFs). BlobBoards' own copy is
  deleted, with its public `BlobBoards.write_tiff` (call `VisualGeometryToolkitIO.write_tiff`) and the `Libtiff_jll`
  dependency.
- bmvc2026: the motion-capture markers are written as `TargetObservations{WorldFrame}` (IO's `observations` kind;
  `TargetPoints3D` and `vgio/target_points3d` are retired by Core 0.10 and IO 0.10); its config of record's
  `formats = "io-0.10"`, so the run key moves and the records are regenerated.

Not breaking:

- No call splats a collection whose length is data (Core's `check_splat`, now in the suite): the QR encoder's bit
  concatenations, the print master's object list, the ruler ticks, the frame-mark union, the annotation patch chunks and
  the JSON object builder take their collections whole (`reduce(vcat, …)`, `reduce(hcat, …)`, `append!`, an iterable
  form); Makie's `linkaxes!` gets its axis vector.

- For a driver's config built on BlobBoards' (CaliBlobs' `CalibrationConfig`): `write_config(path, config; extra)` takes any
  config with a `config_dict` (the header names its type); `radial_geometry_from_toml(G, tag, d; camera, image_size)` reads a
  radial arm's `[find_boards.geometry]` table (BlobBoards' `RadialHomographyGeometry` through it); `find_boards_table(path;
  tables)` is the `[find_boards]` table of a run config file, the one door of every file loader.

- CompatHelper runs on the root project only and no longer auto-merges: Pkg's writer deleted the workspace members'
  comments (authoring/'s header and the PythonCall pin's reason, restored here). Every member's `BlobBoards` compat
  is stated (`"0.7"`); test/'s CUDA compat is the root's (`"5.11.0"`; the workspace resolves by the root).
- test/runtests.jl takes item-name patterns (`julia --project=test test/runtests.jl <regex>…`,
  `Pkg.test(; test_args = […])`), and sizes its worker pool from `RETESTITEMS_NWORKERS` /
  `RETESTITEMS_NWORKER_THREADS` when set.

## 0.6.3 (unreleased)

A patch: no API change. One result change, in `adapt` (review BB#1):

- **A blob of 10 to 19 samples is fitted, not refused.** Such a blob fits the isotropic paraboloid
  `z = a₀ + bᵀx + c·|x|²` (4 parameters, VisualGeometryToolkitCore's `Paraboloid3D{T,4}`: `C = c·I`); 20 or more
  samples fit the anisotropic one, as before. Since 0.6.0 the 4-parameter solve used the anisotropic model's column
  `dx²` and left `θ₅`, `θ₆` at zero, so the shape gate judged the singular `C = [θ₄ 0; 0 0]` and refused every such
  blob at its seed: `retcode = InitialFailure`, `rejection = :not_peak`, the frame the detection's seed (before 0.6.0
  the same seed frame was counted as converged). Now the solve's fourth column is `dx² + dy²`, the gate judges
  `C = c·I`, and the blob keeps its fit. **Result change**: those blobs (small, faint or edge-clipped) return their
  fitted centre and scale, with `retcode = Success` (or `MaxIters`) unless the fit itself is not a peak, so
  `count_rejected(frames, :not_peak)` counts fewer blobs; blobs of 20 or more samples are unchanged, bit for bit. A
  round fit is the model of record for so few samples: an elongated blob of 10 to 19 samples is returned round (its
  aspect ratio 1), as the model has always intended.
- The unreachable 2-parameter branch is deleted (its threshold equalled the isotropic one: a blob of fewer than 10
  samples is dropped, as before).
- Compat floors raised to the versions the release's gated environment resolves (latest only), in the package and every
  workspace member: VisualGeometryToolkitCore 0.9.6, IO 0.9.4, Features 0.8.3, Estimation 0.10.2, Eval 0.7.3.

## 0.6.2 (2026-11-13)

A patch: requires Julia 1.13 (`julia = "1.13"` in the `[compat]` of the package and of every
workspace member: test, docs, gpu, examples, authoring and bmvc2026). CI runs Julia 1.13 only. No API change.

- Compat floors raised to the versions the release's gated environment resolves (latest only), in the package and
  every workspace member; the Downgrade workflow (the suite at the old floors) is deleted.

## 0.6.1 (2026-11-13)

A patch: no API change, the same results. On VisualGeometryToolkitEstimation 0.10 (`[compat]`
VisualGeometryToolkitEstimation "0.10" in the package, test and bmvc2026 environments). Estimation 0.10.0 retired the image-space refine of
a free SplineLens camera's controls (`refine_camera_and_poses` on a SplineLens camera now takes `fixed = (:controls,)`
only); BlobBoards never called that route, so nothing here changes.

## 0.6.0 (2026-11-12)

On the VisualGeometryToolkit 0.9 stack, from General: VisualGeometryToolkitCore 0.9.3, IO and
Estimation 0.9, Features 0.8 (bmvc2026 also Eval 0.7), with LocalOptimizationDoneRight 0.6
(its 0.9 port). Breaking:

- **The pose arm takes a `BoundedCamera`** (the stack's rule: pixel operations
  take a BoundedCamera). `PoseGeometry(camera)`, `FindBoardsConfig(path; camera)`,
  `board_quad`, `trace_pipeline` and the Makie overlays take a `BoundedCamera`;
  a bare `CameraModel` is refused with an `ArgumentError` naming
  `BoundedCamera(camera, Size2(width, height))` and
  `VisualGeometryToolkitIO.load(BoundedCamera, path)` (a camera store records
  the extent). The estimators are handed the model; nothing else moves.

- **`read_run_config` (and `FindBoardsConfig(path)`) admit a top-level
  `[inputs]` table**, unchecked like `[experiment]` and `[gallery]`: the paper
  projects' `[inputs.<id>]` statement of what a run reads (tier, path,
  provenance, sha256; VisualGeometryToolkitEval's convention).

- **The geometry's strategy is `local_optimization_strategy`** (the stack's 0.9
  rename: a `find_*` takes `local_optimization_strategy`, a `refine_*` and a
  `fit_*` take `optimization_strategy`). The `[find_boards.geometry]` key, the
  `HomographyGeometry`/`PoseGeometry`/`RadialHomographyGeometry` keyword and
  field, and the public reader (`geometry_local_optimization_strategy`, was
  `geometry_local_optimization`) are renamed. The old key is refused with an
  `ArgumentError` naming the new one; there is no alias. The bmvc2026 configs of
  record use the new key, so their run keys move. A Welsch-HQ table's width is
  `efficiency_constant` (was `scale_multiple`; Welsch's value is unchanged).

- **`AdaptConfig`'s `max_irls_iter` default is 100** (was 20; `rtol` stays
  1e-6). At 20 most blobs were still moving when the budget ran out (21 of 30
  on the suite's synthetic field) and were returned as if converged; at 100
  they converge. Adapted frames move accordingly; the bmvc2026 sets of record
  take 100 too.
- **`adapt` records every blob's outcome.** `BlobDetection`'s metadata is
  `(; id, retcode, stop_rule, rejection)`, in
  VisualGeometryToolkitCore's termination record (`retcode::ReturnCode.T`,
  `stop_rule::StopRule`; a blob's convergence is `successful_retcode(retcode)`,
  §14, not a field of its own): converged at `rtol` (`Success`, `IncrementSize`: VisualGeometryToolkitEstimation's `irls_termination`, the reweighted fits' one record),
  capped at `max_irls_iter` (`MaxIters`, `IterationCap`: unconverged), or
  rejected by the shape gate (`Failure`, or `InitialFailure` at the first step
  from the seed; `ShapeGate`; `rejection` is `:not_peak` or `:aspect_ratio`). Capped and
  rejected blobs are still returned, flagged; `count_unconverged(frames)` and
  `count_rejected(frames[, rejection])` (public) count them. The frames
  themselves, and which blobs are returned, are unchanged. Code that builds a
  `BlobDetection` itself supplies the outcome fields.

- **`image_origin` is `pixel_frame`**, the stack's name for the pixel convention
  (`:colmap`, `:opencv`, `:julia`), everywhere: `AffineMap(…; pixel_frame)`, the
  `*_python` functions and the Python package's keywords (`pixel_frame="opencv"`).
  No alias.
- **`detect_blobs(…; max_detections)` keeps about that many of the strongest
  detections spread over the image** (VisualGeometryToolkitFeatures'
  `spread_strongest`, which replaces its `strongest`), ordered by response. The
  default (`"unbounded"`) is unchanged.
- **`load` and `save` are VisualGeometryToolkitIO's functions** (the stack's one file reader's
  and writer's names); BlobBoards adds the methods of its own types and owns no
  `load`/`save` binding. Reading takes the type first, as IO's `load` does:
  `BlobBoards.load(path)` is now `BlobBoards.load(BlobBoards.BoardBundle, path)`
  (or `PatternBundle`, or `AbstractBundle` for either; a file holding the other
  kind is an `ArgumentError`). `BlobBoards.save(pattern, bundle; dir)` is unchanged
  in form, a method of IO's `save`. `AbstractBundle` is public. No other BlobBoards
  function was named `load` or `save`, so nothing is renamed.
- **`config_dict` is VisualGeometryToolkitEstimation's generic** (one of its
  CONTRACT_GENERICS); BlobBoards adds its methods. `BlobBoards.config_dict` is the
  same function, and a downstream configuration adds its method as before;
  `BlobBoards.CONTRACT_GENERICS` no longer lists it.
- **New public helpers for a downstream geometry arm** (CaliBlobs'):
  `board_fit_keywords`, `board_endpoints`, `distortion_center`,
  `load_descriptor_network`, `geometry_local_optimization_strategy`.
- **One adaptation implementation on every backend**: the per-blob
  KernelAbstractions kernels run on `KA.CPU()` (one work item per blob); the
  threaded host twin is deleted. CPU frames move by at most ~2e-7 px.
- **The adaptation computes the same numbers on every backend**: its ν step is
  VisualGeometryToolkitCore's (`nu_point_terms`, `next_nu_from_sums`: Newton only
  where the objective is concave), and one lgamma (Core's `lgamma_lanczos`) and
  one 6×6 solve run on every backend (CUDA's cuBLAS LU and `__nv_lgamma`, and the
  CPU's SpecialFunctions `loggamma`, are gone; SpecialFunctions is no longer a
  dependency). Frames change: blobs whose ν Newton step went downhill move, so the
  CPU and CUDA frames now agree to ~1e-8 px (they differed by up to 0.3 px).
- **RANSACScoringDoneRight is no longer a dependency.** The Student-t + uniform
  scorer and its per-partition score `partition_score` are VisualGeometryToolkitCore's;
  every fit builds the scorer from its table through VisualGeometryToolkitEstimation's
  `scoring_from_toml` (`outlier_halfwidth` the one number it states, the priors the
  stack's configuration: Jeffreys and flat, as before). The scores are unchanged.
- The fallback of every function whose methods live in a package extension is
  VisualGeometryToolkitCore's `require_extension` (Core 0.9.3; BlobBoards' private copy is
  deleted): the same install-line error without the extension, the same `MethodError`
  with it loaded.
- The docstring gates are VisualGeometryToolkitCore's `test_docs`; the suite runs
  Core's `check_duplication` (its open findings listed, each an item of
  `.release/duplication-checklist.md`).

Known issue (bmvc2026, not the package): `bmvc2026/scripts/make_param_variations.jl`
does not run on this release. It builds each panel's `PatternConfig` from a v1
`pattern_config` table through `JSON.parse(…, PatternConfig)`, which BlobBoards no
longer reads (a v1 table's `max_diameter_fraction` is converted by the board-file
migration only). The fix (a public v1 pattern-config reader, or each panel's
`max_scale` stated in configs/figures/param_variations.toml) is for the next release;
the paper's `blob_variations_squared` panels are the tracked ones meanwhile.

## 0.5.1 (2026-11-09)

On the VisualGeometryToolkit 0.8 stack, from General: VisualGeometryToolkitCore, IO and
Estimation 0.8, Features 0.6.1, RANSACScoringDoneRight 0.6 and LocalOptimizationDoneRight
0.5.1 (bmvc2026 also Eval 0.6.1). The radial-homography arm runs on Core 0.8's
`RadialHomography{T, 1}` unchanged. Nothing else changes.

## 0.5.0 (2026-11-09)

On the 0.7 series of the VisualGeometryToolkit stack, every dependency from
General, and every JSON file through VisualGeometryToolkitIO's file boundary.

- **Board files `blobboards/board/v6`, pattern files `blobboards/pattern/v4`.**
  The records are board v5's and pattern v3's, key for key and number for
  number; the file is written by VisualGeometryToolkitIO's `write_record`
  (JSON.jl's printing: an integral float keeps its `.0`) instead of the
  JSON3.pretty clone BlobBoards carried, so the bytes differ. Every earlier
  file still loads: board v5 and pattern v3 through a step that reads the
  record with the current reader, board v1–v4 and pattern v1–v2 through their
  steps as before, in
  memory, the stored identity kept; `VisualGeometryToolkitIO.vgio_migrate`
  rewrites one once. **No board identity moves**: every uid, `hashes.config`
  and QR code is the one it was (checked on 386 stored boards and patterns,
  the published records' included).
- **Track-trace manifests `blobboards/track_trace/v2`** (`trace.json`), the
  same keys under a `schema` string, written by `write_record`; a v1 manifest
  (`"schema_version": 1`) still loads.
- **Removed: BlobBoards' JSON hooks on JSON.jl's own style.** Its types lower
  and lift on VisualGeometryToolkitIO's `VgioStyle` only, so loading BlobBoards
  changes no other package's JSON. `JSON.json(bundle)` and `JSON.parse(text,
  BoardBundle)` no longer give a board file or a board: use `save_json` and
  `load_bundle`. The StructUtils dependency is dropped.
- **A board's lengths round-trip exactly.** A board file declares as its
  `world` unit the first of millimetres, inches and metres in which every
  length it holds (a PDF's bleed included) reads back bit for bit. Every board
  built in millimetres, and every stored or published one, stays millimetres,
  byte for byte. A board built in inches (`8.5inch`, a `0.33inch` margin) is
  written in inches, and one mixing values neither unit holds in metres; before,
  about one inch-built length in forty came back one ulp off. The values in
  memory are the ones built, so no identity and no QR code moves. The reader has
  always honoured the declared `world`: no schema change.
- A migrated board v5 file keeps the unit it declares; its render numbers are
  carried as it states them (a raster's `52.4` dpi stays `52.4`; a length only
  takes the writer's Float64 form, so `"bleed": 0` is `0.0`), so a migrated
  file is byte for byte what a fresh write of the board gives.
- **Removed: the `pretty_json` keyword** of `save_json` and `save`: every file
  is written in the one vgio file shape.
- Every board and pattern file, and a JSON text given to `rebuild_board`, is
  read by VisualGeometryToolkitIO's `read_record` (`read_record(io)`, new, for
  the text), so the Python wrappers now read every earlier schema too.
- Core 0.6: `shape_matrix` is `shape_factor` (the `.tracks` builder's affine
  shapes and overlays; values unchanged).

### On the 0.7 stack

Breaking: BlobBoards 0.5.0 requires the VisualGeometryToolkit 0.7 series and
LocalOptimizationDoneRight / RANSACScoringDoneRight 0.5.

- The 0.7 renames: a paraboloid's shape is `shape_matrix` (M), and the
  branch log's inter-branch gap reads `mahalanobis_distances!`.
- **Removed: `px_per_mm` and `mm_per_px`.** A density's conversions are
  FlexUnits' own: `ustrip(px / mm, density)` and `inv(density)` (the stack has
  no density-taking conversion verb). Values unchanged.
- **Removed: `inliers!`'s `threshold` keyword.** An inlier is the stack's MAP
  rule, `is_map_inlier` of its posterior weight (the same decision as the
  former default, 0.5).
- What BlobBoards had copied is the stack's, every number unchanged (measured
  on the example data: the 4057 detections of the still, the 50 boards rebuilt
  from their definitions, the gallery's features, and `find_boards` under the
  homography, pose and radial arms, models and weights bit for bit):
  - the adapt E-step is Core's `StudentTMixture{T}` (built in the kernel's
    float type with the backend's lgamma), and its apply-time shape gate Core's
    closed-form `is_peak` / `is_valid_shape`;
  - blob placement's collision tests are Core's `intersects` (Circle–Circle
    in its norm form, Circle–Rect); no example board's placement moves;
  - the detection cap is VisualGeometryToolkitFeatures' `strongest` (the capped
    set is then ordered by response, as before), and the supersampled patch's
    downfilter its `box_downsample`;
  - the radial arm's distortion and undistortion are Core's
    `distortion_map(::RadialHomography)` and its inverse;
  - the config tags are `TagRegistry`s (`NMS_TAGS`, `GEOMETRY_TAGS`), written
    through `tag_of`; an unknown tag's error is the registry's, naming the
    known ones;
  - the migration check is VisualGeometryToolkitIO's `same_value(…;
    length_ulps = 0)`; every SHA-256 is Core's `sha256_hex` (the SHA dependency
    is dropped); a QR length's unit is spelled by `unit_string`; the point
    grid's density is the stack's `px/pt`;
  - the `.tracks` builder's view angle and overlays use Core's
    `PerspectiveMap() ∘ HomographyMap(H)` and its `transform_deriv` (the view
    angle moves by rounding only, at most 1.3e-15 rad).
- The adapt ν M-step keeps its own Newton step: Core's `next_nu_from_sums`
  adds an ascent safeguard that moves results (on the example still, inlier
  counts 177/39 → 174/37 under the homography arm), which awaits a decision.

## 0.4.1

Installing for a task no longer means adding packages by hand.

- **Install for your task.** The README and the new documentation page
  *Install for your task* give one `pkg> add` line per task: authoring boards,
  finding boards on the CPU, finding boards on the GPU (with the CUDA 12 runtime
  pin ONNX Runtime's CUDA provider needs), tracking boards in a video, plotting,
  training the descriptor network, using the Python package, and working in a
  clone. Each line names exactly the packages its task needs, including the
  trigger packages of the extension that provides it.
- **One runnable example per task.** Each is a complete script that starts by
  naming its install row, loads exactly that row's packages and writes its files
  to a temporary directory. The test suite builds a fresh environment from each
  row's install line and runs that row's examples in it; the GPU row runs where
  a CUDA device is functional and records a skip otherwise, and the Python row
  runs under the pixi `py` environment. The training example is illustrative
  only: it needs annotation files from the reader's own recordings.
- **A clear error when an extension is missing.** Calling a function whose
  methods live in an extension (the Makie plots and overlays, `board`/`board!`,
  `inspect_pipeline`, the `*_python` functions, `LuxDescriptorNetwork`,
  `train_descriptor`) without the extension's packages loaded raises an error
  that names the exact `pkg> add` line, instead of a `MethodError`.
  With the extension loaded, a call no method fits still raises the
  `MethodError`; `applicable` and `hasmethod` on these functions are now true
  for any arguments (the fallback), so a check of an argument order calls the
  function and expects the `MethodError` instead.
  `DescriptorNetwork`'s refusal to start without the CUDA provider names the GPU
  row's line and the runtime pin.
- **`BlobBoards.train_descriptor`** (public) is the training loop of
  BlobBoardsTrainingExt, reached without `Base.get_extension`.
- The README holds the purpose, installation, one example, the documentation
  links and the citation. The reference material it carried is in the
  documentation (the contributors on its home page), and the paper project's
  cross-validation note in `bmvc2026/README.md`. A coverage badge is added.
- **Documentation gates.** The docs build checks that every public docstring
  is in the manual, runs the doctests and the link check, and tolerates no
  warning. A new API page, *Extensions, Tooling and Internals*, holds the 95
  public names that were missing from the manual; the vendored QR encoder is the
  one exempt module. A `docs` test item finds public names with no docstring,
  docstrings detached from their definitions and signature lines no method
  accepts. `BoardConfig`, `TrainingPair` and `ViewAngleStat` gained docstrings,
  `BoardConfig`'s was reattached, and the docstrings Documenter flagged now
  open with a one-sentence summary.
- Every dependency is in General: CI, CompatHelper, the Downgrade and docs
  workflows, the install instructions and the Python interface's first-import
  bootstrap add General only (CauRegistry is no longer needed).
