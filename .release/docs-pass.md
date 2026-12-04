docs-pass: 3711fd1
landing: blobboards/blobboards.github.io (no hand edit: the site is the Docs workflow's build of docs/src; the push rebuilds it)

# BlobBoards 0.8.2, the Julia 1.13.4 floor — at 3711fd1

[x] API diff since 0.8.1: none (no file under src/, ext/ or python/ changed).
[x] Every statement of the required Julia version says 1.13.4: README.md, docs/src/index.md, overview.md and the guides
    getting-started.md, install.md and python.md. bmvc2026/ is pinned and outside this review.
[x] CHANGELOG 0.8.2: the floor and its reason.
[x] The four board TIFFs re-pinned at 0.8.2 (3711fd1), as at every version.
[x] Docs build: green in the fresh-clone gate on Julia 1.13.4 (vcai job 17497).

---

docs-pass: 07d2005
landing: blobboards/blobboards.github.io 7f768e9 (no hand edit: the site is the Docs workflow's build of docs/src, its name carrying pkgversion; the push rebuilds it)

# BlobBoards 0.8.1, rebased on VisualGeometryToolkitCore 0.14.1 / VisualGeometryToolkitIO 0.12.1 — at 07d2005

[x] API diff since 5d85681 (git diff 5d85681 07d2005 -- src ext python README.md docs): no public name added, removed or
    re-signatured. `RulerTick`'s supertype is Core's `ParametricFieldVector{2, T}` (still a `FieldVector{2, T}`); its
    docstring says so. The `similar_type` pair it carried is deleted (Core's one method serves it).
[x] CHANGELOG 0.8.1: the Core 0.14.1 / IO 0.12.1 floors, RulerTick, the identity pins' `same_record`, and the three
    duplication findings the owner accepted as false positives, each with its one-line reason.
[x] Gate (vcai Slurm): the suite (CPU items, Python interface, GPU items), pytest, argorder_check with no allow-list, the
    docs build, upstream duplication (outside vs inside bmvc2026/), the floor check, against Core 0.14.1 / IO 0.12.1 from
    a gate-local registry (see the release report).

# (previous record) docs-pass: 0e8522a + this commit (the 0.8.1 patch)
landing: blobboards/blobboards.github.io 7f768e9 (no hand edit: the site is the Docs workflow's build of docs/src, its name carrying pkgversion; the push rebuilds it)

# BlobBoards 0.8.1 docs pass (julia-docs-pass) — what 0e8522a touched

[x] API diff since 0.8.0 (git diff 8eac6d9 -- src ext python README.md docs): no public Julia name added, removed or
    re-signatured (`_convert_opencv_python` → `_write_opencv_python` and the new `_image_size_python` are the Python
    package's private bridge). Python: `blobboards.correspondences` drops the constants `CAMERAS_MAJOR` and
    `OPENCV_COEFFICIENTS` (neither in `__all__`, neither named by any page, test or bmvc2026); function signatures and
    returned files unchanged. Python package 0.2.1 → 0.2.2.
[x] Docstrings: the module docstring, `image_size` and `write_native_calibration` (0e8522a) state IO as the one reader
    and writer of the camera; `write_opencv_calibration` claimed a `calibration_opencv_<model>.json` in `out_dir`, which
    was only ever staged: now names the two native files. The `_image_size_python` / `_write_opencv_python` comments
    state what they do.
[x] Guides and READMEs (docs/src, README.md, python/README.md): none names the correspondences module's functions, the
    deleted constants or dev/convert_legacy_cameras.jl (checked by search). CLAUDE.md's dev/ description no longer lists
    "converters" (the one converter was deleted).
[x] CHANGELOG: the 0.8.1 section (the patch justified; the IO refusals, including an image posed twice, by IO's
    converter).
[x] Gate (vcai Slurm, from General alone): the suite with the Python interface and the GPU items, python/tests (pytest),
    argorder_check with no allow-list, the docs build.

# (previous record) docs-pass: 952dd93
landing: blobboards/blobboards.github.io 2cbc795 (no hand edit: the site is the Docs workflow's build of docs/src; the release rebuilds it)

# BlobBoards 0.8.0 on the Core 0.14 stack — at 952dd93 (the [sources] removed and the floors raised since 2a0c03c: Project.toml and the CHANGELOG's solve-branch note only)

The pages and docstrings follow the port and audits 3–5 (`board_ransac_from_toml(P, d; defaults, section)`, the class
`P`; the Python find's arm through the arm's reader); gated green: the docs build (b10 job 14125) and the suite's `docs`,
`readme`, `naming`, `agent docs` and argument-order items (b10 job 14115). bmvc2026 is pinned and outside this pass.

# (previous record) docs-pass: c2c51c7
landing: blobboards/blobboards.github.io 2cbc795 (no hand edit: the site is the Docs workflow's build of docs/src; the release rebuilds it)

# 0.7.4 docs review (the Julia docs skill), on VisualGeometryToolkitCore 0.13.3 / Features 0.9.11 / LODR 0.7.3

[x] API diff since 0.7.3 (git diff v0.7.3 -- src ext python README.md docs): no name added or removed. `DetectConfig`
    gains `nb_scales` and `nb_octaves` and `upsample` becomes a count (Int); its docstring states the three with their
    defaults and Features' octave rule; `configs/default.toml` and the loader (`config_toml.jl`) carry them.
[x] Docstrings: `FindBoardsConfig`'s override example set `upsample = false` (a Bool for the old flag): now `= 2` with a
    comment. The source comments in `detect_config.jl` and `configs/default.toml` describe the count, not the old flag.
    References to the retired `detection_thresholds_cv.jl` (pipeline.jl, config_toml.jl, default.toml) name
    `bmvc2026/scripts/detection_cv.jl`.
[x] Guides, README, Python README: none names the detector's ladder knobs or a stack version (checked by search); the
    one docs/src change of the cycle (index.md, the artifact store) is current.
[x] The suite's `docs` item and docs/make.jl (strict) run in the release gate.

# 0.7.2 docs review (the Julia docs skill), on VisualGeometryToolkitCore 0.11 / Estimation 0.12 / IO 0.10.6 / Features 0.9.7 / LODR 0.7.1

[x] API diff since 0.7.1: none (git diff c97dc39..ca7823e -- src ext python README.md is empty; docs/ moves its
    Features compat only).
[x] Docstrings and guides: no page describes a host-LM verdict; the detector's `retcode`/`stop_rule` (its IRLS,
    Estimation's `irls_termination`) are unchanged. The suite's `docs` item and docs/make.jl (strict) run in the gate.
[x] README and install lines: no stack version named; the readme rows resolve the install lines in the gate (the GPU
    row with the test environment's GPUCompiler/LLVM bounds).
[x] The TIFF byte pins re-pinned at 0.7.2 (test/suites/boards.jl); the CHANGELOG says an authored board names its version.
[x] bmvc2026 needs its held Eval 0.9 / IO 0.10 port (port-eval09); the CHANGELOG says so.

---

docs-pass: a535d08 + this commit (the 0.7.1 patch)
landing: blobboards/blobboards.github.io a5776d8 (no hand edit: the site is the Docs workflow's build of docs/src; the 0.7.1 change is one paragraph of the Python guide, which the next Docs deploy publishes)

# 0.7.1 docs pass (julia-docs-pass) — Julia 1.13

BlobBoards 0.7.1 is a patch (GitHub CI run 43529713233, main a535d08): the `blobboards` Python package (0.2.1),
imported from Julia through PythonCall, ran `import Pkg` and activated authoring/ in the host session; under
`Pkg.test` that is "Package Pkg not found in current path". With Julia the host it now only loads BlobBoards from the
host's environment.
[x] API diff since 0.7.0: none (no Julia or Python name added, removed or re-signatured; `_init` is internal).
[x] Docstrings: none describe the environment handling (no change).
[x] Guides: docs/src/guide/python.md "Manual setup" now states the Julia-host case (the session's environment, which
    must hold BlobBoards and PythonCall; nothing activated). README and python/README: no environment text (no change).
[x] CHANGELOG: the 0.7.1 section, dated, names the failure and the fix; blobboards (Python) 0.2.1.
[x] Docs build: docs/make.jl (strict) in the release gate.

---

docs-pass: 17ce292
landing: blobboards/blobboards.github.io a5776d8 (no hand edit: the site is the Docs workflow's build of docs/src; it shows 0.7.0 once main's Docs job deploys it)

# 0.7.0 docs pass at the release (julia-docs-pass), resolved from General alone

The release tree: w10-bb a225dad (the wave work, gated green as w10-bb-tmp 3b2730df on up-v13) with GitHub main 0.6.3 merged
(2d2f25b: its CHANGELOG section kept below 0.7.0; its adapt fix already on the wave branch, src/adapt_ka.jl:391 `_solved_theta`,
:552, :639, :872, test/suites/adapt_converged.jl:102), no temporary [sources] (only the members' own path to the repository),
bmvc2026's reproduce.sh regenerated with the registered Eval 0.8.0's generator (d9232ed), the CHANGELOG dated (458ad2a), the
standing toml_field [[similar]] entry restored in DUPLICATION.toml (be86fc5, owner ruling), and the registry resolve's floor
raise (17ce292). Resolved from General alone (job 15277): Core 0.10.0, IO 0.10.0, Features 0.9.0, Estimation 0.11.1,
Eval 0.8.0, LocalOptimizationDoneRight 0.7.0 (registered). floor_compat --raise: Estimation "0.11.1" (package, test,
bmvc2026); --latest: 0.
[x] API diff, docstrings, guides: as in the wave pass below; the 0.6.3 docs (adapt's model by sample count, detection.md
    "Blob outcomes") are the wave's text, unchanged by the merge.
[x] README / install lines: no other registry and no "until registered" note; the README rows resolve the install lines
    from the registry in the release gate (the known pre-registration failures of every -tmp gate).
[x] CHANGELOG: 0.7.0 dated and naming the Estimation 0.11.1 floor; 0.6.3 below it.
[x] Docs build: docs/make.jl (strict) in the release gate.

---

docs-pass: 856802a
landing: blobboards/blobboards.github.io a5776d8 (no hand edit: the site is the Docs workflow's build of docs/src; the 0.6.3 change is in the detection guide, which the next Docs deploy publishes)

# 0.6.3 docs pass (julia-docs-pass) — Julia 1.13

BlobBoards 0.6.3 is a patch (review BB#1): a blob of 10–19 samples fits the isotropic paraboloid instead of being
refused at its seed.
- API diff since 0.6.2: none (no public name added, removed or re-signatured; `_solved_theta` is internal).
- Docstrings: `adapt` now states how the model follows the sample count (6 parameters from 20 samples, the isotropic
  4 from 10 to 19, fewer dropped); `count_rejected`/`BlobDetection` unchanged and still true.
- Guides: docs/src/guide/detection.md "Blob outcomes" states the same; README and landing: nothing about the
  adaptation model (no change).
- CHANGELOG: the 0.6.3 section names the result change; 0.6.2's header dated.
- Docs build and the `docs`/`readme` items: run by the fresh-clone gate on Julia 1.13.3 against the registered stack.
- Re-recorded after the compat floors were raised to Core 0.9.6, IO 0.9.4, Features 0.8.3, Estimation 0.10.2, Eval 0.7.3
  (Project.toml [compat] and the CHANGELOG only; the README/guide install lines name no version: no docs change).
- Re-recorded after DUPLICATION.toml gained six `[[similar]]` entries and the duplication test the owner's 0.6.3 exception (the quality allow-list and its test only; no docs change).

---

# 0.7.0 docs pass (julia-docs-pass) — the wave-10 stack

API diff since 0.6.2, and where the docs say it:
- Terminology (correspondence, observation; `load_correspondence_sets`, `BoardObservation`, Python `n_correspondences`): every
  docstring, guide and README example renamed (the result's fourth element is `scored` in the examples: Core's `Correspondences`);
  docs/src/api/more.md lists `load_correspondence_sets`; CLAUDE.md's nomenclature section is the stack's taxonomy.
- Board v7.0 / pattern v5.0 (IO 0.10's envelope): docs/src/guide/reference.md's board JSON shows the envelope and the units object; the
  migration paragraph says old files load through their steps.
- The posed-camera transfer (`_world_to_image`, Core's `plane_map`): internal; guided_search's docstring states the three transfers.
- adapt's isotropic 10–19-sample model: the `adapt` docstring and docs/src/guide/detection.md ("Blob outcomes", from the 0.6.3 patch).
- find_boards' cap: FindBoardsConfig's `max_detections` docstring says it is detect_blobs' (`spread_strongest`).
- One TIFF codec: docs/src/guide/boards.md names IO's codec; `BlobBoards.write_tiff` is gone from docs/src/api/more.md.
- Python: blobboards.correspondences' module docstring and functions describe IO's export and converter.
- CHANGELOG `## 0.7.0` lists every breaking change.
Docstrings build in the suite's `docs` item (strict) and the gate's docs task.
