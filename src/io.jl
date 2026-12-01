# IO subsystem: file naming, saving figures/images, JSON sidecars (consolidated)
using Poppler_jll: pdftocairo

# NOTE: `load_camera` (the ad-hoc "camera_matrix"/"distortion_coefficients"
# JSON reader) is GONE (2026-08-18). Cameras are stored in VisualGeometryToolkitIO's
# canonical `vgio/cameras` schema (v3: a store of named `BoundedCamera`s; the
# retired v1/v2 files were migrated once, 2026-10). Read them with
#
#     import VisualGeometryToolkitIO as VgtkIO
#     cam = VgtkIO.load(BoundedCamera, path)               # single-camera store
#     cam = VgtkIO.load(BoundedCamera, path; name = "…")   # multi-camera store
#
# A second reader here would be a second authority over the same bytes;
# VgtkIO owns serialization.

"""
    make_filebase(bundle::AbstractBundle; config_hash = <the bundle's identity>) -> String

Base filename (without extension) computed from the bundle type and configuration hash.
Returns "blob_board_<hash>" for `BoardBundle` and "blob_pattern_<hash>" for `PatternBundle`,
where <hash> is the first 8 characters of the hex-encoded SHA-256 hash of the complete configuration,
formatted as XXX_XXXXX (3 chars underscore 5 chars) for readability.

For BoardBundle: the board's identity (`hash_config`: on a point-grid board,
over its schema, configuration and blobs). For PatternBundle: the SHA-256 of
its PatternConfig. A bundle loaded from disk
must be given its stored `config_hash` (`hashes.config`), its identity.
"""
function make_filebase(
        # `config_hash`: the bundle's identity. A FRESH bundle mints it from its
        # config; a bundle loaded from disk must be given its STORED
        # `hashes.config` — the recomputed hash of a v1 (or migrated v0) board
        # is not its identity.
        bundle::Union{BoardBundle, PatternBundle};
        config_hash::AbstractString = _bundle_identity(bundle)
    )
    full_hash = config_hash
    uid = full_hash[1:3] * "_" * full_hash[4:8]
    return (bundle isa BoardBundle ? "blob_board_" : "blob_pattern_") * uid
end


# Bundle JSON schema. Files are written in ONE format, board v7.0 and pattern v5.0:
# every quantity a number in the unit the file's `units` object declares (the
# envelope's, VisualGeometryToolkitIO 0.10), the file in the vgio file shape
# (`VgtkIO.write_record`). Every earlier schema is read through its version
# step in memory (the `migrate_schema(::Val{schema}, tree)` methods of
# src/migrate_boards.jl, run by `VgtkIO.read_record`), and can be rewritten
# once by `VisualGeometryToolkitIO.vgio_migrate`; both keep the stored identity.
# The history of the schemas the steps read:
#
# The pre-v1 ("v0") reader — per-scalar {value, unit} blobs, `α`/Julia-type-name
# spellings, schema-less files — was REMOVED in 0.19 after every known corpus
# was migrated in place (281 bundles, 2026-08-20, identity-preserving). A stray
# v0 file migrates with the permanently registered BlobBoards@0.18
# (`migrate_bundles!`).
#
# pattern v2 (0.36): `pattern_config.max_scale` (px, the top rung of the scale
# ladder) replaces v1's `max_diameter_fraction`; a v1 config's fraction converts
# to the rung it always produced, so v1 boards re-place bit-identically.
# Identity is the stored `hashes.config`, never a recompute.
#
# board v3 (0.37): the ruler is its ticks — `ruler_spec.width` is gone and the
# tick widths are FULL lengths across the frame band (a v1/v2 board's ruler
# migrates: drop `width`, double the half-extent tick widths).
#
# board v4 (2026-10): physical boards. A board is laid out on a fixed
# 1/7200-inch grid (`PointGrid`), independent of the print density; its pattern
# config and blobs are stored in points ("pt"), blob centres on 0.01 pt grid
# points — the numbers the print master holds. `print_density` left the config
# (and so the identity: one layout, one uid, whatever it is printed at) for the
# `render` block. A v3 board is a `PixelGrid(density)` board.
#
# board v5 / pattern v3 (2026-10): the quantity format. Nothing else changes:
# a v3 (pixel-grid) and a v4 (point-grid) board are both written as v5, told
# apart by their grid key (`print_density` or `layout_grid`), and the file
# format is NOT part of a board's identity: `IDENTITY_SCHEMA` names the identity
# (the canonical tree's schema field, and the `BB4` tag of the QR code), and it
# stays "blobboards/board/v4", so no uid moves and no printed QR code is
# unreadable.
#
# board v6 / pattern v4 (2026-11): the vgio file shape. The records are v5's /
# v3's, key for key and number for number; the file is written by
# VisualGeometryToolkitIO's `write_record` (JSON.jl's printing: an integral
# float keeps its `.0`, an empty array is `[]`) instead of the JSON3.pretty
# clone v5 and v3 were written by (which printed `3.0` as `3`), so the bytes
# differ. Their version step reads the record with the current lift and gives
# the tree the current writer writes (a render block's `"bleed": 0` is `0.0`).
#
# board v7.0 / pattern v5.0 (2026-11, VisualGeometryToolkitIO 0.10): the 0.10
# envelope. The record states no `units` of its own: `write_record` writes the
# style's (`_bundle_style`: the world length, dpi and, on a point grid, the
# length role `pattern` in pt) with `generator` and `conventions`; the body is
# v6's / v4's key for key. Their step (and every earlier one) gives that units
# object from the old layout by IO's `migrate_units`.
const BOARD_SCHEMA = "blobboards/board/v7.0"
const PATTERN_SCHEMA = "blobboards/pattern/v5.0"
const IDENTITY_SCHEMA = "blobboards/board/v4"   # frozen: the schema a point-grid board's identity (and its QR code) is minted under
const READABLE_SCHEMAS = (BOARD_SCHEMA, PATTERN_SCHEMA)
# the schemas of the retired quantity form: read through their version steps (never written)
const MIGRATED_SCHEMAS = (
    "blobboards/board/v4", "blobboards/board/v3", "blobboards/board/v2", "blobboards/board/v1",
    "blobboards/pattern/v2", "blobboards/pattern/v1",
)
# the schemas of the JSON3-printed files, the current records under an earlier
# name: read with the current lift through their version steps (never written)
const PRINTED_SCHEMAS = ("blobboards/board/v6", "blobboards/pattern/v4", "blobboards/board/v5", "blobboards/pattern/v3")

_bundle_schema(::BoardBundle) = BOARD_SCHEMA
_bundle_schema(::PatternBundle) = PATTERN_SCHEMA
# A bundle's identity, minted from what it holds: a board's from its own blobs
# (no placement), a pattern's from its configuration.
_bundle_identity(b::BoardBundle) = _board_identity(b.preamble, b.blobs)
_bundle_identity(b::PatternBundle) = hash_config(b.pattern_config)

# `render`: how the board's file was rendered (`_render_record`: its format and
# that format's options, whether the id label was drawn) — recorded beside `hashes` and NEVER part of
# `hashes.config`: the same board rendered with or without its id label keeps
# one identity, but a reconstruction (`rebuild_board`, a regenerated gallery
# render) reproduces the sheet as it was printed. Absent in every file written
# before 0.36.2; readers then fall back to the as-printed defaults
# (`_render_options`).
function save_json(
        json_path, bundle::AbstractBundle;
        overwrite::Bool = false, render = nothing,
        config_hash::AbstractString = _bundle_identity(bundle)   # the STORED one for a loaded bundle
    )
    if !overwrite && ispath(json_path)
        throw(ArgumentError("JSON already exist: $json_path"))
    end
    (; tree, style) = _bundle_file(bundle, config_hash, render)
    _write_record(json_path, tree; style)
    return @info "Saved metadata" metadata = json_path
end

# The current file's tree of a bundle: the one serialization path (`save_json`, and the version steps of the
# retired schemas, src/migrate_boards.jl). lower() is the source of truth. Fresh saves mint identity canonically,
# so hashes.config IS the canonical hash; a re-save of a loaded bundle gives its stored `config_hash`, which stays
# the identity across format migrations (a migrated v1 board re-saved as the current schema keeps its uid). A
# `nothing` hash (an old record read that stored none) leaves `hashes` out, as that record had it.
#
# The file declares its world `unit`: by default the first in which every length of the bundle and its render
# block reads back bit for bit (`_exact_length_unit`, json.jl); a migration keeps the unit of the file it migrates,
# whose numbers it carries.
#
# Returns the record (`tree`, no `units`: the envelope's) and the `style` it is written with, whose units object
# `write_record` writes: the world `unit`, dpi and, on a point grid, the length role `pattern` (`_bundle_style`).
function _bundle_file(
        bundle::AbstractBundle, config_hash::Union{Nothing, AbstractString}, render; unit = _bundle_length_unit(bundle, render)
    )
    style = _bundle_style(bundle, unit)
    output = (schema = _bundle_schema(bundle), JSON.lower(style, bundle)...)
    config_hash === nothing || (output = merge(output, (; hashes = (config = String(config_hash),))))
    tree = render === nothing ? output : merge(output, (; render = _lower_render(style, render)))
    return (; tree, style)
end

# The lengths a bundle's file holds (its configuration's, its render block's bleed), and the world unit they
# read back in. A pattern holds none: millimetres.
function _bundle_length_unit(bundle::AbstractBundle, render)
    p = _LengthProbe()
    bundle isa BoardBundle && JSON.lower(p, bundle.preamble)
    _lower_render(p, render)
    return _exact_length_unit(p.lengths)
end


# `load` and `save` are VisualGeometryToolkitIO's, the stack's one file reader's and
# writer's names: BlobBoards adds the methods of its own types (a bundle type to
# read, a pattern bundle to write) and owns no `load`/`save` of its own.
import VisualGeometryToolkitIO: load, save

"""
    save(pattern::AbstractMatrix, bundle::PatternBundle; dir, overwrite=false)

Save a grayscale pattern image directly and its JSON sidecar (a method of
VisualGeometryToolkitIO's `save`).
Saves the colorant array directly as a grayscale PNG (single channel, no alpha).
Returns `(img_path, json_path)`.
"""
function save(pattern::AbstractMatrix, bundle::PatternBundle; dir, overwrite = false)
    valid_dir = validate_dir(dir; create = true)
    base = make_filebase(bundle)
    fig_path = joinpath(valid_dir, base * ".png")

    if !overwrite && ispath(fig_path)
        throw(ArgumentError("Pattern already exists: $fig_path."))
    end

    # Save colorant array directly to preserve grayscale format
    # Use file_gamma=1.0 for linear (non-gamma-corrected) output for photometry
    PNGFiles.save(fig_path, pattern; file_gamma = 1.0)
    @info "Saved pattern" image = fig_path

    json_path = joinpath(valid_dir, base * ".json")
    save_json(json_path, bundle; overwrite)
    return fig_path, json_path
end

# =============================================================================
# PDF rasterization — a PDF page as pixels
# =============================================================================

# The rasterizer's name in a cache key (a raster of the same PDF by another
# renderer differs: `pdftoppm`, used before 2026-10, altered 36 % of a 300 dpi
# board's pattern pixels).
const _RASTERIZER = "pdftocairo"

"""
    rasterize_pdf(pdf_path, render_dpi::Integer) -> Matrix{Gray{N0f8}}

Render a PDF's first page to an 8-bit grayscale image at `render_dpi` dots per inch, with Poppler's
`pdftocairo` (Poppler_jll). Cairo copies an embedded image 1:1 and evaluates a
smooth shading at every pixel, so a board's pattern comes back as written: a
raster pattern pixel for pixel, a vector one within one grey level at every σ.
The pixel grid is Poppler's: the page rounded UP to whole pixels and anchored
at its top-left corner. It goes through an uncompressed TIFF (`pdftocairo`
cannot write one to stdout): ≈1 s for a 12000² board, 32 s as PNG.
"""
function rasterize_pdf(pdf_path::AbstractString, render_dpi::Integer)
    return mktempdir() do dir
        stem = joinpath(dir, "page")
        run(`$(pdftocairo()) -tiff -tiffcompression none -gray -r $render_dpi -singlefile $pdf_path $stem`)
        Gray.(reinterpret(N0f8, VgtkIO.read_tiff(UInt8, stem * ".tif")))   # the stack's one TIFF reader (a min-is-white page inverted)
    end
end

"""
    _resolve_paths(path) -> (json_path, image_path)

Resolve JSON and image file paths from any supported input path.
"""
function _resolve_paths(path::AbstractString)
    isfile(path) || error("File not found: $path")
    base_name, ext = splitext(path)

    if lowercase(ext) == ".json"
        json_path = path
        pdf_path = base_name * ".pdf"
        png_path = base_name * ".png"
        # `nothing` = no sibling render; load_bundle regenerates from the
        # PARSED bundle (stored blobs + stored identity), which the raw path
        # cannot do — a pre-v1 JSON re-fed to the generator re-RUNS placement
        # under today's algorithm and produces a different board (957 vs 1326
        # blobs on the 2025-era gallery, 2026-08-20 run).
        # (a TIFF is a print output and is never read: a board kept as one is
        # rendered from its JSON, like a board kept as JSON alone)
        image_path = isfile(pdf_path) ? pdf_path :
            isfile(png_path) ? png_path : nothing
    elseif lowercase(ext) in [".png", ".pdf"]
        image_path = path
        json_path = base_name * ".json"
        isfile(json_path) || error("Could not find JSON sidecar for $path (expected $json_path)")
    else
        error("Unsupported file extension: $ext (expected .json, .png, or .pdf)")
    end
    return json_path, image_path
end

# Module-owned so the scratch key is ALWAYS BlobBoards' UUID: @get_scratch!
# expands with the CALLING module, so a qualified BlobBoards.@get_scratch! in
# a test or script silently keys a different directory (bit us 2026-08-20 —
# a "purged" cache kept serving a stale render).
const _RENDER_LOCK = ReentrantLock()

# Keyed by the board, its id label, the writer's render record AND the identity
# schema (what its QR carries and its blobs are placed under): a render made
# otherwise (or by an older writer — a QR carrying an older schema's preamble)
# is a different file, never served for this JSON. (The file format is not in
# it: the same board is the same render in v4 and v5; the record as a millimetre
# file holds it, as the key has always been spelled.)
_render_cache_dir(config_hash::AbstractString, id_label::Bool) = joinpath(
    @get_scratch!("board_renders"),
    String(config_hash)[1:16] * "_" *
        sha256_hex(string(_lower_render(_FILE_STYLE, _render_record(Pdf(), id_label)), IDENTITY_SCHEMA))[1:8]
)

"""
    _regenerate_render(json_path, bundle::BoardBundle, config_hash; id_label) -> String

Fallback for a board definition with no sibling render: render the STORED
bundle (its recorded blobs, frame, QR and uid — `render_board`, never a
placement re-run) as the PDF print master into a scratch cache keyed by the
stored config hash, and return its path. `id_label`: as the sheet was printed
(the JSON's render record). The source directory is NEVER written to — board
definitions can live in a content-addressed artifact tree, which must stay
immutable.

A PDF, not a raster: it has no density, so one cached file serves every
density a caller rasterizes at (`board_raster`'s own content-addressed cache,
which runs in parallel), and writing it is milliseconds.

The cache is content-stable:
the render is a pure function of the stored bundle, and the key is its
authoritative identity, so a cached render never goes stale and is shared by
every consumer of the same board.
"""
function _regenerate_render(json_path::AbstractString, bundle::BoardBundle, config_hash::AbstractString; id_label::Bool)
    # One render at a time: callers load boards on several threads (the
    # gallery's batch `insert!`, `load_board_gallery`). The check repeats under
    # the lock, so a board two threads ask for is rendered once.
    return lock(_RENDER_LOCK) do
        dir = _render_cache_dir(config_hash, id_label)
        pdfs = isdir(dir) ? filter(endswith(".pdf"), readdir(dir; join = true)) : String[]
        isempty(pdfs) || return only(pdfs)
        mkpath(dir)
        render_board(bundle; dir, output = Pdf(), id_label, config_hash)
        only(filter(endswith(".pdf"), readdir(dir; join = true)))
    end
end

# A render record's `blob_encoding` (written before 2026-10-13) → the
# `shading_function` it names; any other value goes on as it is, and is refused
# by the writer it reaches.
const _LEGACY_SHADING_FUNCTIONS = Dict(
    "vector" => :calculator, "vector_sampled" => :sampled,
    # a TIFF/PNG written 2026-10-10/11 records its sheet's raster pattern engine,
    # removed since; its blobs re-render as the calculator function, as a record
    # without one does
    "raster" => :calculator,
)

"""
    _render_options(json_obj) -> (; format, icc_profile, id_label, shading_function, density, bleed)

The render options a bundle JSON records in its `render` block — how its print
file was made (`_recorded_output` turns them into the output). A file without
one (every board written before 0.36.2) gets format "pdf", the linear profile
and NO id label. That is how every board before 0.36.1 was printed; boards
written by 0.36.1 itself carried a label by default but recorded nothing, and
rebuild without it (set `id_label = true` on `rebuild_board` to reproduce one).

`shading_function` missing means `:calculator`: a board's blobs are always
vector since 2026-10 (the raster pattern engine was removed after an A/B showed
its sheets and the vector ones agree to an 8-bit level), so a board printed
before then rebuilds with vector blobs. A record written before 2026-10-13
names it `blob_encoding`, "vector" or "vector_sampled" (`_LEGACY_SHADING_FUNCTIONS`).

`density` is a RASTER's (a TIFF's or PNG's pixels per inch; `nothing` for a
PDF, which has none). A record written before 2026-10-14 names it
`print_density` and carries one whatever the format; it is read for a raster
and means nothing for a PDF. A recorded `pdf_standard` (written until
2026-10-14) is not read: the print master is always PDF/X-4. A custom ICC
profile is embedded in the record (`_icc_record`) and written back to a
content-addressed scratch file for the rebuild.

`bleed` is a PDF's trim allowance (`Pdf(; bleed)`), a length; `nothing` when
none is recorded (every board written before it existed: no bleed).
"""
_render_options(json_obj::_ParsedObject) =
    @with _FILE_UNITS => _declared_units(json_obj; required = false) _render_options_in_units(json_obj)

function _render_options_in_units(json_obj::_ParsedObject)
    # isa-narrowed field by field: dynamic JSON access is a union JET cannot
    # narrow (the core ratchet). A wrong-TYPED entry falls back to the default; a
    # well-typed but unknown value (`"shading_function": "x"`) is refused, loudly,
    # by the output it reaches.
    format = "pdf"
    icc_profile = nothing                   # the linear-reflectance default
    id_label = false
    shading_function = :calculator          # the calculator function: the exact profile
    density = nothing
    bleed = nothing                         # a PDF's trim allowance; none recorded: no bleed
    r = get(json_obj, :render, nothing)
    if r isa _ParsedObject
        f = get(r, :format, nothing)
        f isa AbstractString && (format = String(f))
        c = get(r, :icc_profile, nothing)
        c isa AbstractString && c != "linear" && (icc_profile = String(c))     # (a path: recorded before 2026-10-14)
        c isa _ParsedObject && (icc_profile = _icc_from_record(c))
        l = get(r, :id_label, nothing)
        l isa Bool && (id_label = l)
        e = get(r, :shading_function, nothing)
        e isa AbstractString && (shading_function = Symbol(e))
        legacy = get(r, :blob_encoding, nothing)
        e === nothing && legacy isa AbstractString &&
            (shading_function = get(_LEGACY_SHADING_FUNCTIONS, legacy, Symbol(legacy)))
        d = get(r, :density, nothing)
        d isa Real || (d = get(r, :print_density, nothing))
        d isa Real && lowercase(format) != "pdf" && (density = _density_record(d))
        b = get(r, :bleed, nothing)
        b isa Real && lowercase(format) == "pdf" && (bleed = _bleed_record(b))
    end
    return (; format, icc_profile, id_label, shading_function, density, bleed)
end

# An embedded ICC profile (`_icc_record`) as a file the output can name: its
# bytes, checked against the recorded sha256, under a content-addressed scratch
# directory and the profile's own file name.
function _icc_from_record(c::_ParsedObject)
    data, recorded, name = get(c, :data, nothing), get(c, :sha256, nothing), get(c, :name, nothing)
    (data isa AbstractString && recorded isa AbstractString && name isa AbstractString) ||
        throw(ArgumentError("render.icc_profile: an embedded profile records its name, sha256 and data (base64), got $(c)"))
    bytes = base64decode(data)
    h = sha256_hex(bytes)
    h == recorded || throw(ArgumentError("render.icc_profile: the embedded profile does not match its recorded sha256"))
    path = joinpath(@get_scratch!("icc_profiles"), h, basename(name))
    isfile(path) || VgtkIO.write_staged(p -> write(p, bytes), path => basename(path); dry_run = false)
    return path
end

# A recorded bleed, a number in the file's world unit; anything else is refused.
function _bleed_record(b)
    b isa Real || throw(ArgumentError("render.bleed must be a length (a number in the file's declared unit), got $(b)"))
    return _file_quantity(b, :length)
end

# A recorded density, a number in the file's density unit; anything else is refused.
function _density_record(d)
    d isa Real || throw(ArgumentError("render.density must be a density (a number in the file's declared unit), got $(d)"))
    return _file_quantity(d, :density)
end

_regenerate_render(json_path::AbstractString, bundle, config_hash; id_label = false) = error(
    "no render beside $json_path and regeneration is only supported for " *
        "BoardBundle (got $(typeof(bundle))) — place the render next to the JSON"
)

"""
    _render_dpi(density) -> Int

The rasterization DPI for a density (a raster output's, a board image's). MUST use the
target-unit `ustrip(dpi, …)` form: a bare `ustrip` of a density yields
its base-unit magnitude (px/m; px/mm under the old (mm, px) basis), which
under the old basis silently
rendered boards at ~47 dpi instead of 1200 — every blob a ~2 px smudge
and canvas-frame coordinates pointing off the image (2026-07-29 gallery
regression, masked for months by the gallery feature cache).
"""
_render_dpi(density) = round(Int, ustrip(dpi, density))

# The whole-number density at which a board's smallest σ is at least `σ_px`
# pixels: the one conversion behind the raster floor and the board's own
# raster density.
function _density_for_sigma(preamble::BoardPreamble, σ_px::Real)
    σ_inch = ustrip(px, preamble.pattern_config.min_scale) / ustrip(dpi, stored_density(preamble.board_config))
    return ceil(σ_px / σ_inch - 1.0e-9) * dpi
end

# A v3 board is laid out on its printer's pixels: its rasters exist at that
# density and no other. `what` names the caller's request in the message.
function _check_v3_density(g::PixelGrid, density, what::AbstractString)
    isapprox(ustrip(dpi, density), ustrip(dpi, g.density)) || throw(
        ArgumentError("a v3 board is laid out at the density it was printed at, $(g.density); got $what")
    )
    return nothing
end
_check_v3_density(::PointGrid, density, what) = nothing

"""
    _default_density(bundle::BoardBundle) -> density

The density a board is converted to pixels at when nobody names one — the
detector's gallery image. A v3 board is laid out on its printer's pixels: its
grid's density. A v4 board has none, and its image no halftone, so it is
rendered just fine enough to sample its smallest blob well: the whole-number
dpi at which the smallest disc is at least `min_blob_px` pixels across
(`configs/authoring.toml`, `[board_raster]`) — and never under the floor every
raster of a board must meet (`MIN_SIGMA_PX` per σ, which a cutoff above 4
would otherwise undercut).
"""
_default_density(bundle::BoardBundle) = _default_density(bundle.preamble.board_config.layout_grid, bundle)
_default_density(g::PixelGrid, _) = g.density
function _default_density(::PointGrid, bundle::BoardBundle)
    across = toml_default(_AUTHORING_DEFAULTS, "board_raster", "min_blob_px") / _diameter_factor(bundle.preamble.pattern_config.cutoff)   # as σ, in pixels
    return _density_for_sigma(bundle.preamble, max(across, MIN_SIGMA_PX))
end

"""
    _image_density(image_path, bundle::BoardBundle; density = nothing) -> density

The density of the pixels a board's image gives. A raster beside the JSON IS
at a density — a v3 board's grid's, else the one its `render` block records.
A PDF has none: it is converted at `density` when the caller names one,
else at the board's own (`_default_density`). A v3 board's layout is its
printer's pixels, so another density is refused.
"""
function _image_density(image_path::AbstractString, bundle::BoardBundle; density = nothing)
    g = bundle.preamble.board_config.layout_grid
    density === nothing || _check_v3_density(g, density, "density = $(density)")
    g isa PixelGrid && return g.density
    # (a PDF is converted on Poppler's pixel grid, at a whole number of dpi)
    lowercase(splitext(image_path)[2]) == ".pdf" && return density === nothing ? _default_density(bundle) : _output_density(density)
    json_path = splitext(image_path)[1] * ".json"
    rec = isfile(json_path) ? _render_options(_read_record(json_path)) : nothing
    # the record describes the board's LAST output: its density is this raster's
    # only if that output was this format (a PNG and a TIFF share one JSON)
    ext = lowercase(splitext(image_path)[2])
    fmt, rd = rec === nothing ? ("", nothing) : (lowercase(rec.format), rec.density)
    d = ext in (fmt == "png" ? (".png",) : fmt in ("tiff", "tif") ? (".tiff", ".tif") : ()) ? rd : nothing
    d === nothing && density !== nothing && return _output_density(density)     # the caller knows it
    d === nothing && error(
        "$(json_path) records no density (`render.density`) for the raster $(basename(image_path)) of this " *
            "board (schema v4) — none, or that of another output written after it — and its layout has none: " *
            "the density of its pixels is unknown (render it again, or load the board's PDF)"
    )
    density === nothing || isapprox(ustrip(dpi, density), ustrip(dpi, d)) || throw(
        ArgumentError("$(basename(image_path)) is a raster at $(d); got density = $(density)")
    )
    return d
end

# The DPI a bundle's PDF is rasterized at: the board's image density
# (`_image_density`); a pattern's PDF at 300.
_raster_dpi(image_path, bundle, density) =
    bundle isa BoardBundle ? _render_dpi(_image_density(image_path, bundle; density)) : 300

"""
    _load_image(image_path, bundle; density = nothing) -> image

Load a bundle's image; a PDF is rasterized at `density` when the caller
has it (`load_board(path).density`), else at the board's own
(`_image_density`).
"""
function _load_image(image_path::AbstractString, bundle; density = nothing)
    return if lowercase(splitext(image_path)[2]) == ".pdf"
        rasterize_pdf(image_path, _raster_dpi(image_path, bundle, density))
    else
        _load_raster(image_path, bundle)
    end
end

# A raster as its file holds it. A v4 board's PNG is written linear
# (`file_gamma = 1.0`: the grey values ARE the profile), and a PNG reader's
# default applies a display gamma to such a file — 127 comes back 186 — so it
# is read with none: the pixels it holds, exactly (measured 2026-10-14; the
# gallery's image of a board must not depend on which file sits beside its
# JSON). Every board's and pattern's PNG alike (v3 ones too, since 2026-10-14:
# `_GALLERY_VERSION` 6 — they were read display-gamma converted before).
_load_raster(image_path, _) = PNGFiles.load(String(image_path); gamma = 1.0)

"""
    board_raster(board) -> Matrix{Gray{N0f8}}

The raster of a loaded board ([`load_board`](@ref)'s result: its `image_path`, `bundle`, `config_hash` and
`density`), the image its features are extracted from, at the board's `density`, through a lossless scratch cache. A
PDF is rasterized once (`rasterize_pdf`, ~1.3 s for a 150 mm board at 1200
dpi) and the result kept as PNG (0.5 s to decode, 1/6 of a raw PGM's disk), so
a warm build never rasterizes. Any other image is decoded as before.

The key is the board's identity (`config_hash`), the render DPI, the rasterizer
(`_RASTERIZER`) and the
SHA-256 of the PDF's own bytes. The bytes make it content-addressed: a print
run's PDF and a regenerated render of the same board (which differ
radiometrically at the blob rims) never share an entry, so the cached raster
is always the one this PDF produces, whoever populated the cache first, and
an entry can never go stale. The source directory is never written to; the
PNG is written to a temporary name and renamed, so a concurrent build sees
either no entry or a whole one.
"""
function board_raster(board)
    (; image_path, bundle, config_hash, density) = board
    lowercase(splitext(image_path)[2]) == ".pdf" || return _load_image(image_path, bundle; density)
    render_dpi = _raster_dpi(image_path, bundle, density)
    key = string(
        String(config_hash)[1:16], "_", render_dpi, "dpi_", _RASTERIZER, "_",
        open(sha256_hex, image_path)[1:16]
    )
    path = joinpath(@get_scratch!("board_rasters"), key * ".png")
    isfile(path) && return PNGFiles.load(String(path); gamma = 1.0)
    raster = rasterize_pdf(image_path, render_dpi)
    VgtkIO.write_staged(p -> PNGFiles.save(p, raster; file_gamma = 1.0), path => basename(path); dry_run = false)
    return raster
end

"""
    load_bundle(path) -> (bundle, image_path, config_hash)

Parse the JSON sidecar to get the typed bundle (BoardBundle or PatternBundle),
resolve the image path, and return the stored configuration hash. A board
with no render beside its JSON is rendered into a cache as its PDF print
master (`_regenerate_render`), which has no density.

The `config_hash` is the hex-encoded SHA-256 hash stored at write time in the
`hashes.config` field of the JSON.  This is the authoritative board identity —
use `uid_from_hash(config_hash)` to derive the 3-character UID rather than
recomputing from the deserialized config (which may differ after format migrations).

See also: `BlobBoards.load(BlobBoards.AbstractBundle, path)` for loading bundle + image together.
"""
function load_bundle(path::AbstractString)
    if lowercase(splitext(path)[2]) in [".tracks", ".h5", ".hdf5"]
        error("load_bundle does not support track files (read them with HDF5.jl or the Python `blobboards.load_tracks`)")
    end

    json_path, image_path = _resolve_paths(path)
    bundle, config_hash = _parse_bundle(json_path)

    if image_path === nothing
        id_label = _render_options(_read_record(json_path)).id_label
        image_path = _regenerate_render(json_path, bundle, config_hash; id_label)
    end

    return bundle, image_path, config_hash
end

# A board or pattern file (its path, or its JSON text as an `IO`) as its CURRENT record — the one read every
# reader of a bundle file takes (`_parse_bundle`, the render options, `rebuild_board`, the Python wrappers):
# VisualGeometryToolkitIO's `read_record`. An earlier schema a published file holds is read, not refused: its
# version steps (src/migrate_boards.jl) give the current record in memory, the stored identity kept, and the file
# is not rewritten. A schema with no step comes back as it is, for the caller's refusal; a step's refusal names
# the file. The typeassert pins the record's type — a parsed value infers as a wide union otherwise and every
# haskey/getindex below union-splits (the 6 JET reports that broke the ratchet, 2026-08-06).
_read_record(src::Union{AbstractString, IO}) = VgtkIO.read_record(src)::_ParsedObject

# A current record as its typed bundle: a board (it has a preamble) or a pattern.
function _lift_bundle(json_obj, where_::AbstractString)
    haskey(json_obj, :preamble) && return JSON.lift(_FILE_STYLE, BoardBundle, json_obj)
    haskey(json_obj, :pattern_config) && return JSON.lift(_FILE_STYLE, PatternBundle, json_obj)
    return error("Unknown bundle format in $where_ (missing both :preamble and :pattern_config)")
end

# A bundle sidecar parsed — the typed bundle and its stored configuration hash —
# without resolving or regenerating its render (the design resolver reads
# geometry only).
_parse_bundle(json_path::AbstractString) = _bundle_and_hash(_read_record(json_path), json_path)

# A current record (read by `_read_record`) as its typed bundle and stored
# configuration hash (minted, with a warning, for a record that stores none);
# `where_` names it in a refusal.
function _bundle_and_hash(json_obj::_ParsedObject, where_::AbstractString)
    bundle = _bundle_of(json_obj, where_)
    config_hash = _stored_config_hash(json_obj)
    if config_hash === nothing
        @warn "No stored config hash in $where_, recomputing"
        config_hash = _bundle_identity(bundle)
    end
    return bundle, config_hash
end

# A current record as its typed bundle, its schema checked (a caller that does
# not need the identity: `_bundle_and_hash`, the Python wrappers).
function _bundle_of(json_obj::_ParsedObject, where_::AbstractString)
    schema = get(json_obj, :schema, nothing)
    schema in READABLE_SCHEMAS || error(
        schema === nothing ?
            "$where_ has no schema key — a pre-v1 bundle. The v0 reader " *
            "was removed in 0.19; migrate the corpus once with the " *
            "permanently registered BlobBoards@0.18 " *
            "(BlobBoards.migrate_bundles!(dir))." :
            "$where_ declares unknown bundle schema $(repr(String(schema))); " *
            "this BlobBoards reads $(join(READABLE_SCHEMAS, ", ")) and, through their version steps, " *
            "$(join((PRINTED_SCHEMAS..., MIGRATED_SCHEMAS...), ", "))"
    )
    return _lift_bundle(json_obj, where_)
end

# A bundle JSON's stored identity, `hashes.config` — authoritative across
# format versions (a v1 board's recomputed hash is not its identity); `nothing`
# when the file stores none. isa-narrowing instead of bare getindex: a
# malformed `hashes` value is "none stored", not a MethodError.
function _stored_config_hash(json_obj::_ParsedObject)
    hashes = get(json_obj, :hashes, nothing)
    h = hashes isa _ParsedObject ? get(hashes, :config, nothing) : nothing
    return h isa AbstractString ? String(h) : nothing
end

"""
    load(T::Type{<:AbstractBundle}, path::AbstractString) -> (bundle::T, image)

Load a blob board or pattern from disk, including both the JSON metadata and
image (a method of VisualGeometryToolkitIO's `load`, which takes the type to read
first). `T` is [`BoardBundle`](@ref), [`PatternBundle`](@ref) or
[`AbstractBundle`](@ref) (either, the one the file holds); a file that holds
another kind than `T` is an `ArgumentError`.

Accepts any of the paired files (image or JSON) and automatically finds the sidecar:
- `.png` → finds `.json` sidecar
- `.pdf` → finds `.json` sidecar (a board's PDF is converted at the board's own raster density, a pattern's at 300 dpi)
- `.json` → finds image (`.png` or `.pdf`)

Returns a tuple `(bundle, image)` where:
- `bundle`: the `BoardBundle` or `PatternBundle` the JSON holds (a `T`)
- `image`: Loaded image array

See also: [`load_bundle`](@ref) for metadata-only loading (no rasterization).
"""
function load(::Type{T}, path::AbstractString) where {T <: AbstractBundle}
    bundle, image_path = load_bundle(path)
    bundle isa T || throw(ArgumentError("$(path) holds a $(nameof(typeof(bundle))), not a $(nameof(T))"))
    image = _load_image(image_path, bundle)
    return bundle, image
end

# =============================================================================
# The Python package's correspondence exports (python/blobboards/correspondences.py)
# =============================================================================
#
# A BlobBoards run directory holds its observations (`observations.json`, IO's
# `vgio/observations`) and the target definitions they resolve in (`targets_*.json`,
# `vgio/rig`). The Python package hands them to third-party calibrators through
# VisualGeometryToolkitIO's ONE export and converter — `save_correspondences` (the
# references resolved into point arrays, the pixels moved into the calibrator's
# frame), `save_opencv_calibration` + `convert_opencv_calibration` (an OpenCV fit
# into the native camera store and poses) and `load(BoundedCamera, …)` (a run's
# camera) — rather than restating them in Python. A pixel convention the
# Python side names is IO's pixel-frame name ("opencv": top-left pixel centre at
# (0, 0), "colmap" (0.5, 0.5), "julia" (1, 1)), MATLAB's under its own name too.
_python_pixel_frame(convention::AbstractString) = VgtkIO.pixel_frame_from_name(convention == "matlab" ? "julia" : String(convention))

# `run_dir`'s correspondences in `convention`, exported to `out` (IO's `export/correspondences/v2`).
function _correspondences_python(run_dir::AbstractString, convention::AbstractString, out::AbstractString)
    obs = VgtkIO.load(VgtkCore.TargetObservations, joinpath(run_dir, "observations.json"))
    rigs = sort!(String[f for f in readdir(run_dir; join = true) if startswith(basename(f), "targets_") && endswith(f, ".json")])
    isempty(rigs) && throw(ArgumentError("$(run_dir): no targets_*.json beside its observations"))
    VgtkIO.with_caller(() -> VgtkIO.save_correspondences(_python_pixel_frame(convention), out, obs, rigs...), BlobBoards)
    return String(out)
end

# The (width, height) of a run's camera (`camera_mocap.json`, a `vgio/cameras` store of one
# camera), read through IO's camera reader: the Python side never parses a camera body.
function _image_size_python(run_dir::AbstractString)
    e = VgtkCore.extent(VgtkIO.load(VgtkCore.BoundedCamera, joinpath(run_dir, "camera_mocap.json")))
    return (Int(e.width), Int(e.height))
end

# An OpenCV fit made on the Python side, written natively in `out`: the camera is IO's
# `opencv_camera` of OpenCV's `K` (row-major, 9 numbers, OpenCV's pixel frame) and `dist`;
# each pose (`rvec`, `tvec` in millimetres, 3 numbers per image, flattened) is
# `target → camera`. IO's one writer of the OpenCV shape (`save_opencv_calibration`)
# stages the export, and IO's converter (`convert_opencv_calibration`) turns it into
# `<stem>_cameras.json` + `<stem>_poses.json` — no OpenCV file is written by hand.
function _write_opencv_python(
        out::AbstractString, stem::AbstractString, K, dist, rvecs, tvecs, images, rms::Real,
        width::Integer, height::Integer, target::AbstractString,
    )
    k, r, t, names = collect(Float64, K), collect(Float64, rvecs), collect(Float64, tvecs), String.(collect(images))
    length(k) == 9 || throw(ArgumentError("_write_opencv_python: K is 3 × 3, row-major (9 numbers); got $(length(k))"))
    (length(r) == length(t) == 3 * length(names)) || throw(
        ArgumentError("_write_opencv_python: one rvec and one tvec (3 numbers each) per image; $(length(names)) images, $(length(r)) + $(length(t)) numbers")
    )
    camera = VgtkIO.opencv_camera(permutedims(reshape(k, 3, 3)), collect(Float64, dist))
    pose(i) = VgtkCore.EuclideanMap(
        Rotations.RotMatrix{3, Float64}(Rotations.RotationVec(r[3i - 2], r[3i - 1], r[3i])),
        SVector{3, Float64}(t[3i - 2], t[3i - 1], t[3i]) .* VgtkCore.mm,
    )
    res = mktempdir() do tmp
        path = joinpath(tmp, "$(stem).json")   # the converter names its files after the export's stem
        VgtkIO.with_caller(BlobBoards) do
            VgtkIO.save_opencv_calibration(path, camera, [pose(i) for i in eachindex(names)]; rms, to_unit = VgtkCore.mm, images = names)
            VgtkIO.convert_opencv_calibration(path; images = names, image_size = (Int(width), Int(height)), target = String(target), out = String(out))
        end
    end
    return (String(res.cameras), String(res.poses))
end
