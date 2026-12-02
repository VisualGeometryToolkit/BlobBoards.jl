# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Build & Development Commands

```bash
# Setup (with pixi - recommended)
pixi install
pixi run julia --project=.

# Setup (standard Julia)
julia --project=. -e 'using Pkg; Pkg.instantiate()'

# Once per clone: let git regenerate the Manifest whenever a pull, checkout or
# rebase moves Project.toml (compat bumps from a release cut elsewhere).
# Without this every such pull leaves the Manifest illegal. The hooks are
# VisualGeometryToolkitCore's (its githooks/, one copy for every stack repository).
julia --project=. -e 'using VisualGeometryToolkitCore; VisualGeometryToolkitCore.install_githooks()'

# Development mode with auto-reload
julia --project=. dev.jl

# Run tests
julia --project=. dev.jl test

# Clean precompilation cache
julia --project=. dev.jl clean

# Run examples
julia --project=. examples/generate/board.jl

# Anything that needs the GPU (headless-safe: no Makie) — use gpu/, not .
julia --project=gpu -e 'using Pkg; Pkg.instantiate()'
julia --project=gpu -t auto examples/training/build_tracks.jl VIDEOS BOARDS MODEL.onnx

# The example scripts (GPU + GLMakie/CairoMakie) — use examples/
julia --project=examples examples/pipeline/find_boards.jl

# Board authoring is part of the package (no CairoMakie): --project=. works
julia --project=. examples/generate/board.jl
# authoring/ = the checkout + PythonCall (the Python package runs here) + CairoMakie/Revise
julia --project=authoring -e 'using Pkg; Pkg.instantiate()'
```

### One workspace, one Manifest

The repository is one Pkg workspace (root `[workspace]`: `test`, `docs`, `gpu`,
`examples`, `authoring`). `bmvc2026/`, the BMVC 2026 paper project, is not a
member: it is pinned to its released environment (BlobBoards 0.7.4 on the Core
0.13 stack, `git checkout v0.7.4`), where it reproduces, and the naming and
duplication items leave it out. Each member keeps its own `Project.toml`
— its own deps, and `[sources] BlobBoards = {path = ".."}` — but all of them
resolve together into the ONE `Manifest.toml` at the root, which is not
committed (no member has a Manifest; `.gitignore` ignores them all). The test
deps live in `test/Project.toml` (no `[extras]`/`[targets]`), and `Pkg.test()`
runs that member without a sandbox, against the shared Manifest. After a pull
that moves any member's `Project.toml`, the git hooks (VisualGeometryToolkitCore's, `install_githooks`) re-resolve the root.

### `--project=.` has no CUDA — use `--project=gpu`

CUDA and cuDNN are `[weakdeps]` (they must be, or `BlobBoardsCUDAExt` could not
be an extension), and Julia refuses to load a package's own weakdeps from that
package's project env — `julia --project=. -e 'using CUDA'` is an
`ArgumentError`. The adaptation side is quiet: `default_device()` stays
`KA.CPU()`. The descriptor side is not: ONNXRunTime's CUDAExt never registers,
and `DescriptorNetwork(path)` (default `execution_provider = :cuda`) THROWS,
naming the extension to load and the two opt-outs, `execution_provider = :cpu`
and `allow_cpu_fallback = true` (the latter warns and runs the CPU provider).
GPU first: a CPU descriptor is always the caller's explicit choice.

Board authoring used to bite the same way (an extension triggered by
`using CairoMakie`); since 2026-10-14 it is the submodule `BlobBoards.Authoring`
(src/authoring/) and needs nothing extra — the sheet font is vendored in
assets/fonts, libtiff/zlib/FreeType are ordinary deps. `authoring/Project.toml`
remains the companion env for what `--project=.` cannot load: PythonCall (the
Python package activates it), CairoMakie for the Makie plots, Revise; it
resolves with the rest of the workspace.

`gpu/Project.toml` is the GPU env (renamed from `dev/` 2026-09-07; `dev/` is now
tooling only — `dev.jl`'s gates baseline and the ICC profile generator, no Project.toml):
it dev's the checkout and lists CUDA, cuDNN
and CUDA_Runtime_jll as ordinary deps, and carries the runtime pin itself in a
`[preferences.CUDA_Runtime_jll]` block (12.9, the SAME pin as the root
Project.toml — ORT's CUDA provider takes 12.x only). The pin lives in `Project.toml` rather than a `LocalPreferences.toml`
because `.gitignore` excludes the latter. Use `--project=.` for CPU-only work;
`test/Project.toml` carries CUDA + cuDNN (and the same pin) of its own.

`examples/training/build_tracks.jl` (the `.tracks` builder CLI) runs under this
env. The package ships no Slurm launcher: a cluster run of record goes through
VisualGeometryToolkitEval's runner (the paper project's job). `examples/Project.toml` is the desktop superset
(gpu + GLMakie + CairoMakie + every package the example scripts import) for
`examples/pipeline/*.jl` and `examples/generate/*.jl`; GLMakie cannot
precompile headless, which is why the two envs are separate. The paper-side annotation and training scripts
live in `bmvc2026/scripts/training/` — see that directory's README for the
annotation-vs-training-loop environment split.

## Architecture

BlobBoards generates deterministic multi-scale blob patterns and printable calibration boards for computer vision. All outputs are bit-exact reproducible via seeded configuration.

### Module Structure (Flat)

```
src/                        (include order)
├── BlobBoards.jl        # Entry point, includes all files in order
├── config_defaults.jl   # Defaults read from configs/default.toml (run) and configs/authoring.toml (boards, patterns), before every config struct
├── json.jl              # a board's file numbers and frozen identity form; the styles its types lower on
├── types.jl             # PatternConfig, BoardConfig, PatternBundle, BoardBundle
├── coordinates.jl       # Coordinate maps, reference frames, unit conversion
├── pattern.jl           # blob_pattern() — level-grid collision placement, blob rendering
├── board_output.jl      # Pdf / Tiff / Png — what a board is written as (the writer dispatches on it)
├── io.jl                # JSON serialization, board image loading (render cache, raster density)
├── board_code.jl        # board_code / parse_board_code — the board definition its QR carries
├── authoring_stubs.jl   # Stubs for BlobBoards.Authoring (blob_board, rebuild_board, render_board)
├── media.jl             # Media enumeration — directory tree → ordered frame work list
├── device.jl            # re-exports VisualGeometryToolkitCore.default_device (resolver lives upstream since 2026-09-07)
├── detect_config.jl     # DetectConfig + NMS strategies
├── detect.jl            # Blob detection pipeline (detect_blobs, ASIFT tilts)
├── canonicalize.jl      # Canonical patch extraction (canonicalize)
├── descriptor.jl        # Descriptor model abstract type + ONNX backend (Lux backend in ext/BlobBoardsLuxExt.jl)
├── adapt_utils.jl       # Shared adapt types + site accessors
├── adapt.jl             # Unified adapt interface (backend-generic via adapt_ka.jl)
├── adapt_ka.jl          # KernelAbstractions adaptation — CPU/CUDA/Metal/ROCm
├── inspect.jl           # Pipeline stage capture (trace_pipeline/save_trace)
├── api.jl               # Public exports (single surface)
├── pipeline.jl          # find_boards/find_board — agenda-driven multi-board pipeline; PoseGeometry.undistortion (:none raw detection verified through the FULL camera, the default | :global image warp + pinhole twin)
├── config_toml.jl       # FindBoardsConfig ↔ TOML — the single source of truth for a run
├── verify.jl            # Descriptor + spatial verification (board_quad)
├── gallery.jl           # BoardGallery — cached per-board feature extraction
├── track_trace.jl       # TrackTrace — capture/replay records for track_boards
├── track.jl             # Board tracking across frames
├── annotate.jl          # annotate_blobs — GT annotation for training data
├── training.jl          # .tracks builder — track generation from video + GT homographies
└── authoring/           # BlobBoards.Authoring: board, sheet, glyphs, vector_blobs, pdf, io_save, tiff — layout, frame marks, the PDF/X-4 writer, TIFF (libtiff)/PNG conversions; qrencode/ (vendored)

ext/
├── BlobBoardsPythonExt.jl    # *_python wrappers — fires on `using PythonCall`
├── BlobBoardsLuxExt.jl       # Lux descriptor inference (Lux + NNlib + cuDNN)
├── BlobBoardsTrainingExt.jl  # Training loop (adds Reactant + Enzyme + Optimisers + Zygote + TensorBoardLogger)
├── BlobBoardsCUDAExt.jl      # CUDA adapt/canonicalize/warp kernels + ORT device tensors
└── BlobBoardsMakieExt.jl     # Makie recipes: board overlay, inspection grid, TrackTrace viewers
```

`BlobBoardsLuxExt` is the inference-only Lux backend; loads with just
`using BlobBoards, Lux, NNlib, cuDNN`. `BlobBoardsTrainingExt` (Lux +
Optimisers + Enzyme + Reactant + NNlib + TensorBoardLogger + Zygote — NO
cuDNN) is independent of it: both include `ext/training/model.jl`, so the
architecture is one source file compiled in two extension modules. It used
to reach into LuxExt via `get_extension` behind a "LuxExt must load first"
assertion, on the false claim that its trigger set was a superset — and since
`Pkg.precompile` compiles an extension with exactly its own triggers,
TrainingExt could never precompile (found 2026-09-07 updating bb-slurm-env).
The split predates a cuDNN/Reactant load conflict (libReactantExtra.so
symbol mismatch — Reactant bundles its own cuDNN); on 2026-09-07 cuDNN 1.4.7
and Reactant 0.2.264 loaded together in one process without error, so the
conflict is historical, but the lean inference trigger set is still the
reason to keep the extensions separate.

The Python interface lives in `ext/BlobBoardsPythonExt.jl` (since 0.1.7).
Inside `pixi run -e py julia ...`, `JULIA_PYTHONCALL_EXE` (set by
`pixi.toml`'s `[feature.py.activation.env]`) points PythonCall at pixi's
Python — numpy + pint preinstalled. The DEFAULT pixi env carries
nothing: under it (`JULIA_PYTHONCALL_EXE` unset) `test/runtests.jl` SKIPS the
Python suite with a warning, so a green run there says nothing about the
Python interface — always test with `pixi run -e py`. Outside pixi, BB's
pure-Julia core works but the Python wrappers will fail at
`pyimport("numpy")` unless the user provides a numpy-equipped Python. There is no `CondaPkg.toml`; pixi is
authoritative.

### Key Type Hierarchy

- **Config objects** → **Bundles** → **Files**
  - `PatternConfig` + blobs → `PatternBundle` → `.json` + `.png`
  - `BoardConfig` + `PatternConfig` → `BoardPreamble` → `BoardBundle` → `.json` + `.pdf`

### Adaptation Strategies

`solve(EnsembleProblem(BlobBatch(detections, img), n), BlobAdaptation(; …), EnsembleKernel(device); stops)` fits
(`adapted_blobs(res)` gives the kept detections)
elliptical frames to raw blob detections. **Adaptation is backend-generic**
(src/adapt_ka.jl, KernelAbstractions): ONE set of KA kernels runs on every
backend, a blob one workgroup — 256 work items on a GPU, ONE on `KA.CPU()`,
which then walks the blob's pixels in scan order (the threaded host twin the
CPU used to run was deleted 2026-11; its frames and the kernels' agree to
~2e-7 px). Barriers in those kernels follow KA's CPU rules (the header of
"The per-blob kernels" in adapt_ka.jl). There is no backend hook: one
per-blob register LU (`_lu6_kernel!`) and one lgamma (Core's `lgamma_lanczos`)
on every backend (the owner's ruling of 2026-11-11 retired CUDA's cuBLAS LU and
`__nv_lgamma` and the CPU's SpecialFunctions `loggamma`). The ν step is Core's
(`next_nu_from_sums`, with its ascent safeguard). CPU and CUDA frames agree to
~1e-8 px, but atomic accumulation order still differs, so cross-backend parity
is frame-level with tolerances, never bitwise.

The per-blob solver is FIXED: the Student-t / uniform mixture IRLS with the
sort-and-sweep posterior partition, whitened normal equations. It used to be
selectable by a `solve` field of the old adaptation config (whitened_linear / linear / hq); that field
is gone. Two of the three were inert — `_adapt` dispatched on
the config's float type alone, so `linear` never reached a kernel — and the
HQ-Welsch arm (`src/adapt_hq.jl`, since deleted) measured worse than the
mixture.

Adaptation precision: accumulation and the 6×6 solve are `Float64` wherever
the backend supports it (`KA.supports_float64`), `Float32` on Metal — a
distinct numeric regime; per-pixel staging is pinned Float32.
(The old config's `store` field was DELETED 2026-09 — inert since the KA port.)

Seeding uses `Paraboloid3D(disc, z_max)` + `coeffs(p)`.

Whitened radius is called `r_whitened`.

### Descriptor inference — use the `_cuda` ONNX variant

ONNXRuntime's CUDA EP has no kernel for `Pad` in `wrap`/`edge` mode. The
as-exported log-polar network uses circular padding, so all ten `Pad` nodes
fell back to the CPU EP, cutting the graph into CPU islands with 16 `Memcpy`
nodes — a flat ~0.85 ms/patch that batching could not improve, and 93% of
frame time. `bmvc2026/scripts/onnx_depad.py` rewrites those `Pad`s as
`Slice`+`Concat` (CUDA-supported, semantically identical); descriptors are
bit-identical and the graph places entirely on the GPU. The current network
of record is `models/track_logpolar_circ_s96_iter4.onnx` (RealFourthIteration,
2026-08-10): it exports with ZERO Pad nodes so it needs no depad, runs at the
same µs/patch, and is measurably stronger on distant small boards than the
older depadded `_cuda` export. See
`bmvc2026/_research/findings/descriptor_inference_speedup.md`.

Consequence for `max_batch`: with the graph GPU-resident, **bigger batches are
slower**. The ORT arena shares a 24 GB card with the ~13.5 GiB detector plan,
and past ~64 the allocator, not the convolutions, sets the pace (64 →
~65 µs/patch, 256 → ~80, 512 → OOM). Both defaults are 64. Batching is
numerically exact here — each patch is normalized independently and the export
folded away every BatchNorm — so it is purely a throughput knob.

### Student-t mixture — the sweep is on-device now

The adaptation's sort-and-sweep posterior seed no longer calls RVG's
host-side `sweep!`/`ScoringWorkspace` (those imports were removed): each
blob's sweep runs inside the per-blob device kernel (bitonic sort of r² in
shared memory → outlier_halfwidth median → marginal sweep, `_sort_sweep_ka!`).
Each partition is scored by VisualGeometryToolkitCore's `partition_score` (public,
device-callable) at the Jeffreys prior, the one per-partition formula of every
sweep in the stack; the kernel supplies the backend's lgamma(j/2).

The CPU `posterior_adapt.jl` implementation that extended RVG's `irls!` hooks
was removed: that driver is now Core's `BlockCoordinateDescent` (solved through
`solve` on a `RefineProblem`).
The CPU runs the same kernels (one work item per blob: its bitonic sort and
sweep run sequentially in that item).

## Unit System

Units are FlexUnits with VisualGeometryToolkitCore's pixel dimension, checked at run
time (quantities are FlexUnits `Quantity`s; BlobBoards re-exports `mm`, `inch`, `px`,
`dpi`, …). Lengths are held in metres, so strip in a named unit
(`ustrip(mm, q)`, `ustrip(px, q)`); a bare `ustrip` of a length is metres. The
project was ported off Unitful and DynamicQuantities — never import units
from another package:

- **Logical units**: `px` (pixels)
- **Physical units**: `mm`, `inch`, `cm`
- **Density**: `dpi` (dots per inch)

Critical distinction:
- `blob_pattern()`: `blob_sizes` are disc **diameters** (2·cutoff·σ) in **logical** units (e.g., `(12px, nothing)`)
- `blob_board()`: `blob_sizes` are printed disc **diameters** in **physical** units, BOTH ends REQUIRED (no default, and no `nothing` max): `suggest_blob_sizes(600dpi, "A4")` — `suggest_blob_sizes(density, extent)` returns `(smallest, largest)`: the disc that prints well on a printer (3 mm × 1200/dpi), and 20% of the board's shorter side, at most 64 mm (`extent`: a paper name — the default board on it, less 10 mm margins — a `Size2` or a `(w, h)` tuple); a plain length or `0.2short_side` (of the PATTERN's short side, no cap) is taken as given; stored as σ in **points** (`min_scale`/`max_scale`). A board (identity schema v4: the point grid) is laid out on a fixed 1/7200-inch grid (`PointGrid`, 0.01 pt — sized for 6 significant digits below 9999.99 pt, the precision of the Ghostscript writer it was introduced with) and has NO density: `blob_board("A4"; blob_sizes, dir)` takes none, and the PDF mentions none. A density belongs to a raster OUTPUT only — `output = Pdf()` (default) | `Tiff(600dpi)` | `Png(300dpi)` (src/board_output.jl; `render_board(bundle; dir, output)`), which must give the smallest blob ≥ 2 px per σ — and to pixel coordinates you ask for (`blobs(…; density)`, `AffineMap(…; density)` — every pixel density in the API is called `density`). The detector's image of a v4 board is rendered at the board's own raster density (smallest disc 16 px across, `[board_raster]` in configs/authoring.toml; `load_board(path; density)` overrides). Placement keeps SHAPES apart in one per-level grid of `Union{Circle, Rect2}`: each blob's footprint `Circle(disc, cutoff)` and the keep-out `Rect2`s (`_keepouts`) as the first level, checked first (A/B 2026-10-14: 0.83–0.91× a circles-only grid on ruler boards) — the frame's marks are switched by their sizes — `corner_size` (corner cells: QR, uid; blobs keep `CORNER_CLEARANCE` off them) and `ruler_width` (ruler bands), 10 mm each, a zero length turning one off (no `frame_style`/`frame_width` on a v4 board); the circle test was measured bit-identical to the old σ form on every stored board. Stored v3 boards keep `PixelGrid(density)` (JSON key still `print_density`), render exactly as printed (`test/fixtures/v3_render`) and rasterize at that density only.

## Coordinate Systems

### Pixel Frames (`pixel_frame`)
- `:julia` - pixel center at (1, 1)
- `:colmap` - pixel center at (0.5, 0.5)
- `:opencv` - pixel center at (0, 0)

### Reference Frames (for boards)
- `:pattern` - origin at pattern top-left (excludes borders; on a v4 board the pattern is the whole board, so it coincides with `:board`)
- `:board` - origin at board top-left (includes borders, negative coords possible)
- `:canvas` - origin at page top-left (includes margins)

Both `pixel_frame` and `reference_frame` are **positional arguments with no defaults** - users must explicitly choose.

## Serialization

Every JSON file crosses VisualGeometryToolkitIO's file boundary:
`VgtkIO.write_record(path, record; style)` writes it (the vgio file shape,
JSON.jl's printing, a NaN refused by its field) and `VgtkIO.read_record(path)`
reads it, an earlier schema through its version steps. Each serialized
BlobBoards type has `JSON.lower(::VgtkIO.VgioStyle, x)` /
`JSON.lift(::VgtkIO.VgioStyle, T, record)` (src/types.jl), on IO's style only:
no method lands on JSON.jl's own style, so `JSON.json(bundle)` is not a board
file (`save_json` and `load_bundle` are). A lift reads a parsed record by
property access. Configuration captures everything needed for bit-exact
reproduction. Board identities are SHA-256 over a canonical encoding
independent of any JSON library (`canonical_config_json`, VisualGeometryToolkitIO's
`canonical_json`). `test/suites/identity_pins.jl` pins board uids, the
annotation config hash, the render-cache key and the saved bytes of patterns,
point-grid boards and the stored pixel-grid fixtures; a serializer change that
moves a uid or an identity is a bug, never a re-pin, and one that moves a
file's bytes is a new schema version.

### Board and pattern files: board v6, pattern v4

A board file is `blobboards/board/v6` and a pattern file `blobboards/pattern/v4`
(2026-11-06): every quantity a NUMBER in the unit the file's `units` block
declares (VisualGeometryToolkitIO's `UnitContract`: `world` mm, `density` dpi,
the length role `pattern` pt on a point-grid board, pixels undeclared), written
by IO's `write_record`. Board v5 / pattern v3 (2026-10-27) are the same records,
printed by the JSON3.pretty clone BlobBoards had (an integral float as an
integer); their step reads them with the current lift and gives the tree the
current writer writes (a migrated v5 file is byte for byte a fresh v6 write). The earlier `{value, unit}` schemas
(board v1–v4, pattern v1–v2) are read through the steps that hold the retired
reader (the one place that parses a `{value, unit}` object). Every step lives in
src/migrate_boards.jl, runs on load in memory, and is also the file form
`VgtkIO.vgio_migrate(path)` runs to rewrite a file once; both keep the stored
`hashes.config`. IO's command knows these migrations only once BlobBoards is
loaded: `julia --project=. -e 'using BlobBoards; import VisualGeometryToolkitIO as
VgtkIO; include(joinpath(pkgdir(VgtkIO), "bin", "vgio_migrate.jl"))' tree --apply DIR`.

Two forms of the same lowering, never mixed (src/json.jl): a FILE holds numbers
(lowered on `VgioStyle`), and a board's IDENTITY is minted over a canonical tree
in which each quantity is the object `{value, unit}` (lowered on BlobBoards'
`_IdentityStyle`, by `_identity_lowering`) — frozen, because it is what every printed uid
was minted from. The file format version is not in the
identity: `IDENTITY_SCHEMA` ("blobboards/board/v4", frozen) is the tree's schema
field and the source of the QR code's `BB4` tag; `BOARD_SCHEMA` is the file's.
A change to the file format therefore moves no uid and no printed QR code; a
change to what a configuration places is a new IDENTITY schema and a new tag.
The memory ↔ number conversion is ONE pair, `_file_number`/`_file_quantity`
(src/json.jl), for every file number including the point grid's pt values and
the blob columns: `ustrip(u, q)` and `number * u` in the file's declared world
unit `u` (a density and a pixel count likewise in theirs), not IO's
decimal-exact `write_quantity`/`read_quantity`, which every stored board's
numbers were not written with. No one unit's file number reads back to every
metre double, so a file declares as its `world` the first of mm, inch and m in
which every length it holds (its bleed included) reads back bit for bit
(`_file_length_unit`, src/json.jl): mm for every board built in millimetres and
every stored one, inch for one built in inches, m (exact for any double) for
one mixing values neither holds. Memory → file → memory is exact; the values in
memory are the ones built, so identities and QR codes are untouched. A
migration keeps the unit the old file declares. The file declares its unit
once: the `units` block (blobs carry none).

## GLMakie off the main thread — thread 1

GLFW requires thread 1 for GLMakie module init AND every `display(fig)`.
A REPL backend that evaluates on a worker thread (agent or editor tooling,
`Threads.@spawn`-ed evals) cannot display — a worker-thread `display` kills the
session, usually silently.

**Compute in the worker; plot in a plain REPL.** `trace_pipeline` +
`save_trace` (src/inspect.jl) capture pipeline stages on the GPU;
`load_trace` + `inspect_pipeline` render them in a plain `julia -i` process.
If you must plot from such a worker, route through
`REPL.eval_on_backend(Meta.parseall(code), Base.active_repl.backendref)`.

**Never call `GLMakie.closeall()` from such a worker** — window teardown
kills the session even when `display` via the backend worked. Open a new
`GLMakie.Screen` per figure and close windows by hand instead.

Black (unrendered) windows are separate: use
`GLMakie.activate!(render_on_demand = false)`.

## Makie Image Display

When displaying images with `image!` in Makie, always use:
```julia
ax = Axis(fig[1,1], aspect=DataAspect(), yreversed=true)
image!(ax, rotr90(img))  # or transpose(img)
```

- **`rotr90(img)`** or **`transpose(img)`**: Required because Julia arrays are column-major
- **`yreversed=true`**: Image convention has y=0 at top, Makie has y=0 at bottom
- **`DataAspect()`**: Preserves pixel aspect ratio

For SpecApi scenes with vector graphics in image coordinates, use `yreversed=true` in scenekw:
```julia
scenekw=(; camera=campixel!, yreversed=true)
```

## External Dependencies

- **None for the print master**: `src/authoring/pdf.jl` writes the PDF/X-4 master directly (objects, Flate via Zlib_jll, the text set in the embedded sheet font, TeX Gyre Heros — searchable; no image); Ghostscript and qpdf were removed 2026-10-13, with `pdf_standard` `:x3`/`:x1a`/`:none`. An X-4 master is also PDF/A-2b, so veraPDF (`flatpak run --command=verapdf org.verapdf.veraPDF --flavour 2b`; no PDF/X profile) validates it; the suite runs it when installed
- **Poppler** (`Poppler_jll`): `pdftocairo` converts the master to its TIFF/PNG and gallery rasters
- **GLMakie/CairoMakie**: Visualization and figure export
- **QR encoding**: the board QR corner uses the QR encoder of QRCoders.jl 1.4.5, vendored in `src/authoring/qrencode/` (declared in `VENDORED.toml`; no QRCoders dependency)
- **SpatialIndexing** (General 0.1.6): the detection R-tree; its allocation-free queries (`foreach_intersecting`, `nearest_neighbor!`) and in-place bulk load (`bulk_load!`) come from `VisualGeometryToolkitCore.SpatialQueries`

## Code Conventions

- Functions: `snake_case` (e.g., `blob_pattern`, `logical_blobs`)
- Types: `CamelCase` (e.g., `PatternConfig`, `BoardBundle`)
- **Acronyms in types**: treat as words, not all-caps (e.g., `IrlsLo` not `IRLSLO`, `SvdWorkspace` not `SVDWorkspace`, `GnSolveType` not `GNSolveType`). This prevents unreadable compound acronyms like `IRLSLO`.
- Constants: `UPPERCASE_SNAKE_CASE` (e.g., `PRINT_SIZES`)
- Section headers: `# ===...===` dividers

### Argument Order

**Julia's style-guide order**, in this priority:

1. a function argument (so `do` blocks work)
2. an IO stream — an RNG takes this slot
3. the input(s) being mutated
4. a type
5. the other, non-mutated inputs — the model or tool first (below)
6. a key, 7. a value, 8. an `else`, 9. varargs
10. keywords

Consequences:

- **`!` means a Julia OBJECT argument is modified**, and the mutated inputs
  lead (after a function/IO/RNG argument): `_run_matching_phase!(gallery_pool,
  all_accepted, feat_pool)`, `annotate_frame!(refs_inserted, output_dir,
  gallery, network, uid_to_path, frame_path, source_id, img)`. Writing FILES
  alone takes no `!` — Base's `write`, `mkpath`, `rm`, `cp` —
  `append_log(output_dir, meta)`, `check_annotation_hashes(output_dir, m_hash,
  c_hash)`. A path is not a mutated argument.
- **A keyword OUTPUT the caller reads back is RETURNED** (as a field of the
  result the function already returns) **or delivered through a callback**,
  never a vector/object keyword the function fills in. When returning would
  make the return type depend on a keyword, use a sink function:
  `find_board(…; on_guided_read = j -> push!(deps, j))`,
  `build_absolute_tracks(…; on_view_stats = stats -> append!(collected, stats))`,
  `track_boards(…; on_frame = f -> push!(trace, f))` (a `TrackFrame` carries
  the record, the pixels and the configuration of record). A callback is not
  mutation — the caller's closure decides what to do. A SCRATCH keyword whose
  contents do not matter afterwards is exempt (Base: `sort(v; scratch)`).
- **Every type argument is positional and leads the non-mutated inputs; never
  a keyword**: `blob_pattern(Gray{N0f16}, size)`,
  `undistort!(dst, Float32, camera, src)`, `relabel(Src, Dst, x)`,
  `VisualGeometryToolkitIO.save(PixelFrame{:julia}, path, obs)`. Supplying `pixel_type =`
  to a generation entry point is an `ArgumentError` naming the positional form.
  A config STRUCT keeps its type-valued field (`PatternConfig(; pixel_type)`) —
  that is data, not an argument.
- **An RNG leads** (slot 2), except where a call is solve-shaped: `find_board`'s
  `rng` is a solve-style keyword, as in `solve(prob, alg; rng)`.
- **Among the non-mutated inputs, the model or tool leads** (the stack's
  `conventions/signatures.md`: the model or shape first, then the data it
  acts on or is measured against, then parameters):
  - a given model, in task verbs too:
    `find_board(geometry, board_features, image_features)` (the geometry arm leads;
    it returns `nothing` or a `FoundBoard`),
    `board_quad(camera, model, bundle)`, `symmetric_iou_match(H_ij, frames_i,
    frames_j)`, `trace_pipeline(cam, img)`;
  - a required tool; a defaulted policy stays last: the gallery and the network
    before the images — `find_boards(board_feature_dict, descriptor_network,
    img)`, `track_boards(…, video)`,
    `annotate_blobs(…, img)`, `prepare_image_features(network, img)`,
    `extract_board_features(model, board)`, `describe_frames(model, frames,
    img)`, `load_board_gallery(descriptor_model_path, board_dir)`,
    `build_tracks_for_sequences(board_dir, descriptor_model_path, video_dir)`.
    Several leading tools keep their relative order (gallery, then network);
  - shapes lead the image they are sampled from — and the image a plot draws
    on comes last: `BlobBatch(detections, img)`, `canonicalize(frames, img)`,
    `plot_boards(camera, results, board_bundles, img)`,
    `plot_board_poses(camera, poses, board_bundles, img)`.
- A method on a function owned elsewhere keeps the owner's order
  (`Base.insert!(gallery, path, model)`, `Base.get!(f, cache, key)`); a writer
  whose arguments do not fit the owner's shape gets its own name
  (`save_tracks(path, tracks)`, not a `save` method).

**A reorder or rename must make the old call fail LOUDLY and add no
ambiguity.** An untyped argument lets a call in the retired order bind with
every value in the wrong slot, so type a slot with the narrowest type every
caller satisfies (`AbstractDict` for a gallery, `AbstractMatrix` for an image,
`AbstractVector` for detections and frames, `BoundedCamera` for a camera, `Set`
for a mutated uid set) and check no ambiguity appears among same-named
methods. When every argument is a string, check what each must be before any
work and throw an `ArgumentError` naming the order (the descriptor model is a
FILE: `_check_model_file`). A removed keyword is already loud (unsupported
keyword); a renamed function leaves the old name undefined.
`test/suites/argument_order.jl` pins the retired forms with `applicable`,
`hasmethod` (with keyword names) and `isdefined`.

### Stack Conventions

The conventions every stack package follows — naming and the estimator verbs,
signatures, data arguments, coordinate frames and normalization ("frame in =
frame out"), pixel origins, bearings, Jacobians, units and the stack
contracts — live ONCE, in VisualGeometryToolkitCore's `conventions/` folder
(`conventions/README.md` indexes it). Read them before changing code here.
This file carries no copy of them, only how they land in this package. Where
the folder is:

- in a checkout of the stack's monorepo: `../VisualGeometryToolkitCore/conventions/`
  (the root CLAUDE.md imports it);
- in VisualGeometryToolkitCore's own repository: `conventions/`;
- from Julia, the installed copy: `VisualGeometryToolkitCore.conventions_dir()`, i.e.
  `joinpath(pkgdir(VisualGeometryToolkitCore), "conventions")`.

The agent-docs test checks that this file points there and holds no copy.

### Coordinate Frames and Normalization

The rule is the stack's (`conventions/frames.md`); how it lands here:

**In this package:**

Task verbs forward COLMAP pixels and pixel thresholds to VisualGeometryToolkitEstimation
untouched and read results back in pixels. BlobBoards builds no normalization.
`image_size` and `center` are sensor data (the distortion centre), never
described as a normalization. The Python bindings state the pixel convention of
everything they return.

### Terminology: detection, correspondence, observation

The stack's taxonomy (VisualGeometryToolkitCore 0.10; `check_naming` enforces
it), as it lands here:

| term | what it is here |
|------|-----------------|
| detection | a detector's output in one image, unassociated: `BlobDetection`, the adapted `EllipticFrame`s, `image_features` (with a descriptor, `DescribedFeature`) |
| `matches` | the RAW descriptor matches, BEFORE verification (VisualGeometryToolkitFeatures `match`: `Attributed{Correspondence{Int, Int}, NNMatchMeta}`) |
| `correspondences` | the board-disc ↔ detection pairings a fit scores: Core's columnar `Correspondences` (`ScoredCorrespondence` rows); an **inlier** is one the fit kept (`is_map_inlier` of its weight) |
| observation | a detection associated with a board point (the target entity), as an estimator or a training record consumes it; a **track** is the observations of one board blob |

The words `cspond`, `measurement`, `keypoint` and `sighting` are retired from
every identifier (Core's RETIRED_NAMES and R14 refuse them); "measured" is a
provenance value only. `pairs` is not a name for correspondences either: it
says nothing (a `(uid, model)` tuple, an `(R, t)` pose, `grid_size = [gw, gh]`
and `Base.pairs` are all "pairs"). "pair" survives ONLY where the thing
genuinely is an arbitrary 2-tuple — `(R, t)`, `grid_size`, `Base.pairs` — and
as a VERB ("a false board's inliers pair blobs with unrelated detections").

## Git Commit Conventions

- **NEVER** add "Co-Authored-By: Claude" or similar AI attribution to commit messages
- **NEVER** add "🤖 Generated with Claude Code" or similar footers
- Write clean, concise commit messages focused on the change itself
