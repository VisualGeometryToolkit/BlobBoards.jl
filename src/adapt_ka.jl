# =============================================================================
# Backend-generic blob adaptation — log-space posterior IRLS on any KA device
# =============================================================================
#
# Port of the CUDA implementation (formerly ext/adapt_cuda.jl) to pure
# KernelAbstractions, so `adapt` runs on CPU, CUDA, Metal, or ROCm.
#
# Design (each point audited against the legacy kernels, 2026-08-10):
#
# - ONE implementation on every backend: the per-blob kernels below run on
#   the CPU too (`KA.CPU()`), a blob one workgroup (`_adapt_exec`, Core's
#   `OnBackend`) of work items — 256 on a GPU, one on the CPU, where the work item walks its
#   blob's pixels in scan order (see "The per-blob kernels"). The threaded
#   host twin of the same math (`_adapt_cpu`) that the CPU used to run is
#   deleted (2026-11, the 0.9 duplication audit).
#
# - Accumulation precision `Ta` dispatches on `KA.supports_float64(device)`:
#   Float64 on CUDA/CPU (arithmetic identical to the legacy kernels),
#   Float32 on Metal (which has no Float64 at all — a DISTINCT numeric
#   regime, never claimed as parity). Per-pixel storage stays
#   Float32 staging (the deleted config field `store`'s only value) exactly as before.
#
# - ONE lgamma on every backend: Core's `lgamma_lanczos` (device-safe; the
#   owner's ruling of 2026-11-11 retired SpecialFunctions' `loggamma` on the CPU
#   and CUDA's `__nv_lgamma`, which made the same kernel give different numbers
#   per backend).
#
# - ONE 6×6 normal-equation solve on every backend: the per-blob register LU
#   with partial pivoting (`_lu6_kernel!`; the same ruling retired CUDA's cuBLAS
#   getrf/getrs override).
#
# - The legacy fused kernel's thread-1 `break` past a barrier (formally UB
#   on CUDA, a deadlock elsewhere) is replaced by a shared-memory stop flag
#   all threads read — identical iteration counts and ν values.
#
# - The write-only f_hat/r buffers of the legacy kernels are gone (~2×
#   total_pixels of allocation + 2 stores/pixel/iteration); every consumer
#   reads r², which is kept.
#
# - Pixel slots are assigned by an atomic counter, so the flat-buffer pixel
#   ORDER is scheduler-dependent on a GPU — exactly as on legacy CUDA, whose
#   output already differs in final ulps between identical runs. Parity
#   testing is therefore frame-level with tolerances, never bitwise. On the
#   CPU (one work item per blob) the order is the scan order, run to run.
# =============================================================================

using KernelAbstractions: @kernel, @Const, @index, @groupsize,
    @localmem, @private, @synchronize, @uniform, @context   # @context: the kernel context Core's tree_sum! takes

# The per-blob scan samples a canonical (2·31 + 1)² = 3969-point grid, which
# is what `_SORT_PADDED` (the next power of two) sizes the sweep's bitonic
# sort for: 32 KB of Float64 group-shared memory on CUDA, 16 KB of Float32 on
# Metal (whose threadgroup cap is exactly 32 KB).
#
# `_PATCH_HALFWIDTH` is the grid halfwidth in SAMPLES, not in pixels. A blob
# whose support fits within it is sampled one sample per pixel (`spacing == 1`,
# bit-identical to a plain pixel scan); a bigger blob keeps the same sample
# count and widens the spacing instead — see `_scan_grid`.
#
# It was formerly `_SORT_HW_CAP`, a hard CLAMP on the pixel halfwidth named
# after the sort that motivated it. That silently fitted every blob with
# σ > 31/cutoff on a crop of its own core: at σ ≈ 96 px the window covered
# 0.4σ and the fit returned ~0.4× the true scale, unstable run to run. The
# sort bound is real, but it bounds the SAMPLE COUNT, never the extent.
const _SORT_PADDED = Int32(4096)
const _PATCH_HALFWIDTH = Int32(31)

"""
    _scan_grid(R) -> (halfwidth, spacing)

Sample geometry for a blob whose fitting support is `±R` pixels: a
`(2·halfwidth + 1)²` grid with `spacing` pixels between samples, always covering
`±R` and never exceeding `_SORT_PADDED` samples.

`R ≤ _PATCH_HALFWIDTH` gives `spacing == 1` — integer pixel positions, the exact
scan this replaced. Beyond that the grid stops growing and the spacing opens
up, so per-blob cost is constant in σ rather than quadratic. A blob that big
is oversampled by ~15 samples per σ even at the widest spacing, far above
Nyquist for a Gaussian, and decimating (rather than area-averaging) keeps the
samples effectively independent — which the sweep's Jeffreys score assumes.
"""
@inline function _scan_grid(R::Real)
    hwc = Int(_PATCH_HALFWIDTH)
    R <= hwc && return (clamp(ceil(Int, R), _MIN_REGION_HALFWIDTH, hwc), 1.0)
    return (hwc, Float64(R) / hwc)
end

# The clamped bilinear sample, the device-safe lgamma/digamma/trigamma series
# and the in-register 6×6 LU are VisualGeometryToolkitCore's since 0.21.1
# (hoisted verbatim from here — same op sequences), and so is the one upload
# to a device (`ka_upload`). The workgroup SUMS are Core's `tree_sum!` (a
# barrier inside a helper does not run on KA's CPU backend, but the CPU group is
# one work item, for which it returns at once); the two MAX reductions stay
# inline (see "The per-blob kernels").
using VisualGeometryToolkitCore: bilinear_sample_clamped, lgamma_lanczos, digamma_stirling,
    trigamma_stirling, lu_solve!, ka_upload, on_device, tree_sum!
# The E-step is Core's Student-t + uniform mixture, built in the kernel's float
# type with the kernels' lgamma (one per blob per iteration: ν and ŝ² change per
# blob); the apply-time shape gate is Core's closed-form 2×2 peak and aspect test.
using VisualGeometryToolkitCore: StudentTMixture, inlier_posterior, posterior_weight, is_peak, is_valid_shape
# The ν M-step is Core's: a point's Q-derivative terms and the safeguarded Newton
# update from the reduced sums (Newton only where Q is concave).
using VisualGeometryToolkitCore: nu_point_terms, next_nu_from_sums
# The sweep is VisualGeometryToolkitCore's one prefix sweep (its per-partition score,
# `partition_score`, inside), log Γ from Core's table.
using VisualGeometryToolkitCore: IGPrior, prefix_sweep, log_gamma_table
const _JEFFREYS = IGPrior()


# =============================================================================
# The per-blob 6×6 solve
# =============================================================================

# The per-blob 6×6 solve, on every backend: θ_new replaces `AtWz[:, 1, blob]`;
# `info[blob] ≠ 0` flags a singular system (the apply/check step invalidates
# those blobs). One work item per blob (invalid/converged blobs skipped: the
# apply step ignores them).
@kernel inbounds = true unsafe_indices = true function _lu6_kernel!(
        AtWA, AtWz, info, @Const(valid), @Const(converged)
    )
    blob = @index(Global, Linear)
    if blob <= length(info) && valid[blob] && converged[blob] == Int32(0)
        Ta = eltype(AtWA)
        A = StaticArrays.MMatrix{6, 6, Ta}(undef)
        b = StaticArrays.MVector{6, Ta}(undef)
        for j in 1:6, i in 1:6
            A[i, j] = AtWA[i, j, blob]
        end
        for i in 1:6
            b[i] = AtWz[i, 1, blob]
        end
        inf = lu_solve!(A, b)
        info[blob] = inf
        if inf == Int32(0)
            for i in 1:6
                AtWz[i, 1, blob] = b[i]
            end
        end
    end
end

# =============================================================================
# The per-blob kernels — one workgroup per blob, on every backend
# =============================================================================
#
# ONE implementation: the same kernels run on the CPU (`KA.CPU()`) and on any
# GPU backend. A blob is one workgroup (`_adapt_exec(backend)`) of work
# items: 256 on a GPU (the pixel loops strided over the group, group-shared
# reductions and a bitonic sort), ONE on the CPU, where the workgroup is a
# single work item that walks its blob's pixels in scan order and the
# reductions are the identity (KA's CPU backend spreads the blobs over the
# threads). The group size 1 makes the CPU path's pixel order, sums and sort
# sequential, as the threaded host loops it replaced had them.
#
# What KA's CPU transform requires of a kernel with barriers, and every kernel
# below keeps:
# - every `@synchronize` at the kernel body's top level or inside a loop whose
#   bounds are `@uniform` (the reduction strides, the sort's stages, the
#   ν-Newton steps) — never inside a branch on a work item's own value. A blob
#   that is invalid (or converged) runs the barriers with no work, and each
#   segment between barriers re-reads what it needs (`_blob_span`);
# - a `@uniform` loop counter is updated at the START of its loop body (the
#   CPU transform drops a `@uniform` statement left after the body's last
#   barrier);
# - a value a work item carries across a barrier is `@private` (the 27
#   normal-equation accumulators) or re-read from memory.
#
# The reductions guard `tid + s ≤ nt`, so a group smaller than the 256-slot
# shared buffers reads no slot nobody wrote.

# The launch policy of the adaptation kernels on `backend`, Core's `OnBackend`: a workgroup of 256 work items per
# blob on a GPU, one on the host (`host_workgroupsize`). Each launch's ndrange is that group size times the blob
# count, read back from the policy (`exec.workgroupsize`), so the size is stated once. (The per-blob-thread kernels,
# `_lu6_kernel!` and `_apply_check_ka!`, one work item per blob, still launch at a group of 256 of their own.)
_adapt_exec(backend::KA.Backend) = VgtkCore.OnBackend(backend; workgroupsize = 256, host_workgroupsize = 1)

# A blob's pixel count and flat-buffer base; no pixels for a blob that is
# not live (invalid, or — where `converged` is given — converged).
@inline _blob_span(cnt, valid, offsets, blob) =
    (valid[blob] ? cnt[blob] : Int32(0), offsets[blob])
@inline _blob_span(cnt, valid, converged, offsets, blob) =
    (valid[blob] && converged[blob] == Int32(0) ? cnt[blob] : Int32(0), offsets[blob])

# The canonical scan grid of a blob: its anchor (the integer pixel the pixel
# scan used, so `st == 1` lands exactly on those pixels), its sample spacing,
# halfwidth and side, and the image position of grid point `i`.
@inline function _scan_layout(::Type{Ta}, cx, cy, hw, spacing, blob) where {Ta}
    bhw = hw[blob]
    side = Int32(2) * bhw + Int32(1)
    return floor(cx[blob]), floor(cy[blob]), Ta(spacing[blob]), bhw, side
end
@inline function _grid_point(::Type{Ta}, i, ax, ay, st, bhw, side) where {Ta}
    gx = (i - Int32(1)) % side
    gy = (i - Int32(1)) ÷ side
    return ax + Ta(gx - bhw) * st, ay + Ta(gy - bhw) * st
end

# Stage 1: per-blob background (max unsaturated intensity, shared-memory max
# reduction). Stage 2: collect valid pixels into the flat buffers, slots
# assigned by an atomic counter (order scheduler-dependent on a GPU, as on
# legacy; the scan order on the CPU).
@kernel inbounds = true unsafe_indices = true function _scan_ka!(
        A, f_obs, v, cnt, bg,
        @Const(img), @Const(cx), @Const(cy), @Const(hw), @Const(spacing), @Const(valid),
        @Const(offsets), H::Int32, W::Int32, sat_lo, sat_hi, min_int
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(bg)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    smem = @localmem eltype(bg) (256,)

    local_max = typemin(Ta)
    if valid[blob]
        ax, ay, st, bhw, side = _scan_layout(Ta, cx, cy, hw, spacing, blob)
        i = Int32(tid)
        while i <= side * side
            xf, yf = _grid_point(Ta, i, ax, ay, st, bhw, side)
            ok, val = bilinear_sample_clamped(Ta, img, yf, xf, H, W)
            if ok && val >= sat_lo && val <= sat_hi && val > local_max
                local_max = val
            end
            i += nt
        end
    end
    smem[tid] = local_max
    @synchronize()
    @uniform s = Int32(256)
    while s > Int32(1)
        @uniform s = s >> Int32(1)
        if tid <= s && tid + s <= nt
            smem[tid] = max(smem[tid], smem[tid + s])
        end
        @synchronize()
    end
    if tid == 1 && valid[blob]
        bg[blob] = smem[1]
        cnt[blob] = Int32(0)
    end
    @synchronize()

    background = smem[1]
    if valid[blob] && background > zero(Ta)
        ax, ay, st, bhw, side = _scan_layout(Ta, cx, cy, hw, spacing, blob)
        base = offsets[blob]
        bx = cx[blob]
        by = cy[blob]
        i = Int32(tid)
        while i <= side * side
            xf, yf = _grid_point(Ta, i, ax, ay, st, bhw, side)
            ok, val = bilinear_sample_clamped(Ta, img, yf, xf, H, W)
            if ok && val >= sat_lo && val <= sat_hi
                f = background - val
                if f > min_int
                    slot = KA.@atomic cnt[blob] += Int32(1)
                    flat = base + slot
                    # Offsets stay in IMAGE pixels regardless of `st`, so
                    # θ, r² and outlier_halfwidth need no rescale downstream.
                    dx = xf - Ta(0.5) - bx
                    dy = yf - Ta(0.5) - by
                    f_obs[flat] = f
                    v[flat] = val
                    A[flat, 1] = one(Ta)
                    A[flat, 2] = dx
                    A[flat, 3] = dy
                    A[flat, 4] = dx * dx
                    A[flat, 5] = Ta(2.0) * dx * dy
                    A[flat, 6] = dy * dy
                end
            end
            i += nt
        end
    end
end

# Per-blob max(f_obs) — strided shared-memory reduction, one group per blob.
@kernel inbounds = true unsafe_indices = true function _segmented_maxf_ka!(
        maxf, @Const(f_obs), @Const(cnt), @Const(valid), @Const(offsets)
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(maxf)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    smem = @localmem eltype(maxf) (256,)

    n, base = _blob_span(cnt, valid, offsets, blob)
    m = typemin(Ta)
    j = Int32(tid)
    while j <= n
        fv = Ta(f_obs[base + j])
        fv > m && (m = fv)
        j += nt
    end
    smem[tid] = m
    @synchronize()
    @uniform s = Int32(256)
    while s > Int32(1)
        @uniform s = s >> Int32(1)
        if tid <= s && tid + s <= nt
            smem[tid] = max(smem[tid], smem[tid + s])
        end
        @synchronize()
    end
    tid == 1 && (maxf[blob] = valid[blob] ? smem[1] : zero(Ta))
end

# =============================================================================
# Shared scalar core — the per-element algebra of the Student-t/uniform mixture
# =============================================================================
#
# The per-pixel and per-blob algebra the kernels below call, each piece once.
#
# EXPRESSION TREES ARE LOAD-BEARING. The device path is compared against the
# legacy CUDA trajectory — do not re-associate, do not introduce muladd/fma,
# do not "simplify". `Ta` is the accumulation type (Float64 on CPU/CUDA,
# Float32 on Metal); `lgamma_f` is the kernels' loggamma
# (Core's `lgamma_lanczos` on every backend).

# Squared log-space residual of one pixel: r = (log f − z_pred)·f, guarded for
# non-positive inverted intensity.
@inline function _adapt_r2(fi::Ta, z_pred::Ta) where {Ta}
    if fi > Ta(1.0e-10)
        ri = (log(fi) - z_pred) * fi
        return ri * ri
    else
        return zero(Ta)
    end
end

# The paraboloid's log-intensity at flat pixel `gid`: z = A[gid, :]·θ[:, blob].
@inline _z_pred(::Type{Ta}, A, theta, gid, blob) where {Ta} =
    Ta(A[gid, 1]) * theta[1, blob] + Ta(A[gid, 2]) * theta[2, blob] +
    Ta(A[gid, 3]) * theta[3, blob] + Ta(A[gid, 4]) * theta[4, blob] +
    Ta(A[gid, 5]) * theta[5, blob] + Ta(A[gid, 6]) * theta[6, blob]

# The E-step of one pixel: its responsibility `pin[gid]` and IRLS weight
# `w[gid]` under Core's Student-t + uniform mixture `mix`, the weight times the
# spatial factor exp(θ₄a₄ + θ₅a₅ + θ₆a₆) when `spatial`.
@inline function _soft_weight!(w, pin, ::Type{Ta}, mix, r2, A, theta, gid, blob, spatial::Bool) where {Ta}
    r2i = Ta(r2[gid])
    p_in = inlier_posterior(mix, r2i)
    wi = posterior_weight(mix, r2i)
    pin[gid] = p_in
    if spatial
        q = theta[4, blob] * Ta(A[gid, 4]) +
            theta[5, blob] * Ta(A[gid, 5]) +
            theta[6, blob] * Ta(A[gid, 6])
        wi *= exp(q)
    end
    w[gid] = wi
    return nothing
end

# The E-step is Core's mixture at (ν, ŝ²) for a d_g = 1 residual, π = ½:
# `StudentTMixture{Ta}(ν, s2, log(2·outlier_halfwidth), 1; lgamma)`, whose
# `inlier_posterior` and `posterior_weight` are a pixel's responsibility and
# IRLS weight (the spatial factor is `_soft_weight!`'s — it reads the θ layout).
@inline _blob_mixture(::Type{Ta}, nu, s_hat_sq, outlier_halfwidth, blob, lgamma_f) where {Ta} =
    StudentTMixture{Ta}(nu[blob], max(s_hat_sq[blob], Ta(1.0e-30)), log(Ta(2.0) * outlier_halfwidth[blob]), 1; lgamma = lgamma_f)

# The ν-Newton step's special functions at ν (the digammas Core's
# `nu_point_terms` reads, the trigammas its `next_nu_from_sums` reads).
@inline function _nu_terms(ν::Ta) where {Ta}
    ψ_half_νp1 = digamma_stirling((ν + Ta(1.0)) / Ta(2.0))
    ψ_half_ν = digamma_stirling(ν / Ta(2.0))
    ψ1_half_νp1 = trigamma_stirling((ν + Ta(1.0)) / Ta(2.0))
    ψ1_half_ν = trigamma_stirling(ν / Ta(2.0))
    return ψ_half_νp1, ψ_half_ν, ψ1_half_νp1, ψ1_half_ν
end

# The apply-time shape gate on (θ₄, θ₅, θ₆), the quadratic form
# C = [θ₄ θ₅; θ₅ θ₆]: the update is acceptable when C is a peak (`is_peak(C)`,
# a concave paraboloid) whose shape `-C` is within the aspect cap
# (`is_valid_shape`). Returns the blob state the refusal records (device
# side), or 0 when the update is acceptable.
@inline function _shape_gate_state(θ4::Ta, θ5::Ta, θ6::Ta, max_aspect_ratio) where {Ta}
    C = SMatrix{2, 2, Ta, 4}(θ4, θ5, θ5, θ6)
    is_peak(C) || return _ADAPT_NOT_PEAK
    is_valid_shape(-C; max_aspect_ratio) || return _ADAPT_ASPECT_RATIO
    return Int32(0)
end

# The model a blob's IRLS solved, from its parameter count `np`, in the 6-parameter
# layout [a₀, bx, by, Cxx, Cxy, Cyy] the kernels hold: the anisotropic model (6: the
# columns 1, dx, dy, dx², 2·dx·dy, dy²) as solved; the isotropic one (4: a₀, bx, by, c
# over the columns 1, dx, dy, dx² + dy²) is Core's `Paraboloid3D{T,4}` (C = c·I),
# whose 6-parameter coefficients `coeffs` gives.
@inline function _solved_theta(AtWz, blob, np)
    T = eltype(AtWz)
    np == Int32(4) || return SVector{6, T}(ntuple(j -> AtWz[j, 1, blob], Val(6)))
    iso = Paraboloid3D(SVector{4, T}(ntuple(j -> AtWz[j, 1, blob], Val(4))))
    return coeffs(Paraboloid3D{T, 6}(iso))
end

# The gate's verdict by name (host side, and the tests): `:none` (acceptable),
# `:not_peak` or `:aspect_ratio`.
_shape_refusal(θ4, θ5, θ6, max_aspect_ratio) =
    _REJECTION[_shape_gate_state(promote(float(θ4), float(θ5), float(θ6))..., max_aspect_ratio)]

# The (row, column) of the normal matrix's upper triangle entry `kk` (1–21,
# row-major: (1,1), (1,2), …, (1,6), (2,2), …, (6,6)).
@inline function _upper_entry(kk::Integer)
    k = 0
    for jj in 1:6, jj2 in jj:6
        k += 1
        k == kk && return jj, jj2
    end
    return 6, 6
end

# Log-space whitened residuals r² = ((log(bg−v) − Aθ)·(bg−v))².
@kernel inbounds = true unsafe_indices = true function _residuals_ka!(
        r2, @Const(A), @Const(v), @Const(theta), @Const(bg),
        @Const(cnt), @Const(valid), @Const(offsets)
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(theta)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    n, base = _blob_span(cnt, valid, offsets, blob)
    i = Int32(tid)
    while i <= n
        gid = base + i
        r2[gid] = eltype(r2)(_adapt_r2(bg[blob] - Ta(v[gid]), _z_pred(Ta, A, theta, gid, blob)))
        i += nt
    end
end

# Per-blob bitonic sort of r² in shared memory → outlier_halfwidth = √median(r²) →
# the stack's one prefix sweep (Core's device-callable `prefix_sweep`, at the
# Jeffreys prior, log Γ from `lg_table` = Core's `log_gamma_table`) → ν, ŝ².
@kernel inbounds = true unsafe_indices = true function _sort_sweep_ka!(
        nu, s_hat_sq, outlier_halfwidth, @Const(r2), @Const(np),
        @Const(cnt), @Const(valid), @Const(offsets), @Const(lg_table)
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(nu)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    smem = @localmem eltype(nu) (4096,)

    n, base = _blob_span(cnt, valid, offsets, blob)
    i = Int32(tid)
    while i <= _SORT_PADDED
        smem[i] = (i <= n) ? Ta(r2[base + i]) : typemax(Ta)
        i += nt
    end
    @synchronize()

    @uniform k = Int32(1)
    while k < _SORT_PADDED
        @uniform k = k << Int32(1)
        @uniform j = k
        while j > Int32(1)
            @uniform j = j >> Int32(1)
            idx = Int32(tid) - Int32(1)
            while idx < _SORT_PADDED
                ixj = idx ⊻ j
                if ixj > idx
                    asc = (idx & k) == Int32(0)
                    a = smem[idx + Int32(1)]
                    b = smem[ixj + Int32(1)]
                    if asc ? a > b : a < b
                        smem[idx + Int32(1)] = b
                        smem[ixj + Int32(1)] = a
                    end
                end
                idx += nt
            end
            @synchronize()
        end
    end

    if tid == 1 && valid[blob]
        n = cnt[blob]
        mid = cld(n, Int32(2))
        blob_outlier_halfwidth = max(sqrt(smem[mid]), Ta(1.0e-30))
        outlier_halfwidth[blob] = blob_outlier_halfwidth

        m = Int32(np[blob]) + Int32(1)
        log_two_outlier_halfwidth = log(Ta(2.0) * blob_outlier_halfwidth)

        _, k_best = prefix_sweep(Ta, smem, 0, n, lg_table, m, 1, _JEFFREYS, log_two_outlier_halfwidth, nothing, nothing)
        best_k = max(Int32(k_best), m + Int32(1))   # no partition above -Inf (n <= m): the smallest model, as before

        ν = max(Ta(best_k - m), Ta(2.0))
        RSS_k = zero(Ta)
        kk = Int32(1)
        while kk <= best_k
            RSS_k += smem[kk]
            kk += Int32(1)
        end
        nu[blob] = ν
        s_hat_sq[blob] = max(RSS_k / ν, Ta(1.0e-30))
    end
end

# Soft posterior weights + optional spatial factor (the initial weights; the
# per-iteration update is phase 4 of `_fused_ka!`, the same `_soft_weight!`).
@kernel inbounds = true unsafe_indices = true function _soft_weights_ka!(
        w, pin, @Const(r2), @Const(A), @Const(theta), @Const(nu),
        @Const(s_hat_sq), @Const(outlier_halfwidth),
        @Const(cnt), @Const(valid), @Const(offsets), spatial::Bool, lgamma_f
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(theta)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    n, base = _blob_span(cnt, valid, offsets, blob)
    if n > Int32(0)
        mix = _blob_mixture(Ta, nu, s_hat_sq, outlier_halfwidth, blob, lgamma_f)
        i = Int32(tid)
        while i <= n
            _soft_weight!(w, pin, Ta, mix, r2, A, theta, base + i, blob, spatial)
            i += nt
        end
    end
end

# 6×6 A'WA / A'Wz accumulate with W = w·f² — 27 work-item accumulators + the
# shared-memory tree reduction, np-masked write with identity padding on
# inactive params. Arithmetic mirrors legacy exactly.
@kernel inbounds = true unsafe_indices = true function _accumulate_ka!(
        AtWA, AtWz, @Const(A), @Const(v), @Const(w), @Const(bg),
        @Const(cnt), @Const(valid), @Const(offsets), @Const(np),
        @Const(converged)
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(AtWA)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    smem = @localmem eltype(AtWA) (256,)
    acc = @private eltype(AtWA) (27,)

    for kk in 1:27
        acc[kk] = zero(Ta)
    end
    n, base = _blob_span(cnt, valid, converged, offsets, blob)
    i = Int32(tid)
    while i <= n
        gid = base + i
        fi = bg[blob] - Ta(v[gid])
        if fi >= Ta(1.0e-10)
            zi = log(fi)
            wi = Ta(w[gid]) * fi * fi
            a1 = Ta(A[gid, 1]); a2 = Ta(A[gid, 2]); a3 = Ta(A[gid, 3])
            a4 = Ta(A[gid, 4]); a5 = Ta(A[gid, 5]); a6 = Ta(A[gid, 6])
            # the isotropic model's column 4 is dx² + dy² (`_solved_theta`)
            np[blob] == Int32(4) && (a4 += a6)
            acc[1] += wi * a1 * a1; acc[2] += wi * a1 * a2; acc[3] += wi * a1 * a3
            acc[4] += wi * a1 * a4; acc[5] += wi * a1 * a5; acc[6] += wi * a1 * a6
            acc[7] += wi * a2 * a2; acc[8] += wi * a2 * a3; acc[9] += wi * a2 * a4
            acc[10] += wi * a2 * a5; acc[11] += wi * a2 * a6; acc[12] += wi * a3 * a3
            acc[13] += wi * a3 * a4; acc[14] += wi * a3 * a5; acc[15] += wi * a3 * a6
            acc[16] += wi * a4 * a4; acc[17] += wi * a4 * a5; acc[18] += wi * a4 * a6
            acc[19] += wi * a5 * a5; acc[20] += wi * a5 * a6; acc[21] += wi * a6 * a6
            wz = wi * zi
            acc[22] += wz * a1; acc[23] += wz * a2; acc[24] += wz * a3
            acc[25] += wz * a4; acc[26] += wz * a5; acc[27] += wz * a6
        end
        i += nt
    end

    # Each entry reduced over the group, then written by the first work item:
    # the upper triangle mirrored (rows and columns ≤ np only), then A'Wz.
    for kk in 1:27
        smem[tid] = acc[kk]
        @synchronize()
        tree_sum!(@context, smem, tid, nt)
        if tid == 1 && valid[blob] && converged[blob] == Int32(0)
            m = Int(np[blob])
            if kk <= 21
                jj, jj2 = _upper_entry(kk)
                if jj <= m && jj2 <= m
                    AtWA[jj, jj2, blob] = smem[1]
                    AtWA[jj2, jj, blob] = smem[1]
                end
            elseif kk - 21 <= m
                AtWz[kk - 21, 1, blob] = smem[1]
            end
        end
        @synchronize()
    end

    if tid == 1 && valid[blob] && converged[blob] == Int32(0)
        for jj in (Int(np[blob]) + 1):6
            AtWA[jj, jj, blob] = one(Ta)
        end
    end
end

# A blob's IRLS state in `d_converged` (Int32): 0 live, `_ADAPT_STOPPED`
# when the solve's `stops` ended it (its record in `d_code`/`d_rule`: Core's
# `StopWhenIncrementLess(rtol)` converged it, or its `StopAfterIteration`
# budget capped it), `_ADAPT_NOT_PEAK` / `_ADAPT_ASPECT_RATIO` when the shape
# gate refused the step (the blob keeps its previous iterate). Every kernel
# reads "live" as `== 0`, so each stop ends the blob's iterations. A blob
# still live when no iteration ran (a budget of 0) was capped.
# The owner's §14 rulings for BlobBoards (2026-11-11): every returned frame
# records its outcome (`_blob_outcome`); a capped blob is UNCONVERGED, a
# refused one REJECTED, and neither is silently valid.
const _ADAPT_STOPPED = Int32(1)
const _ADAPT_NOT_PEAK = Int32(2)
const _ADAPT_ASPECT_RATIO = Int32(3)
const _REJECTION = Dict(Int32(0) => :none, _ADAPT_NOT_PEAK => :not_peak, _ADAPT_ASPECT_RATIO => :aspect_ratio)

# The outcome record of one fitted blob, in VisualGeometryToolkitCore's
# termination vocabulary (§14): the record the solve's `stops` gave it
# (`(Success, IncrementSize)` converged, `(MaxIters, IterationCap)` capped), the
# budget's when no iteration ran. A singular solve only invalidates its blob
# (no frame). Refused by the shape gate is BlobBoards' own (no stack form):
# Failure / ShapeGate, or InitialFailure when the very first step from the seed
# was refused; `rejection` names the gate that refused.
function _blob_outcome(state::Int32, code::VgtkCore.ReturnCode.T, rule::VgtkCore.StopRule, initial::Bool)
    RC = VgtkCore.ReturnCode
    state == _ADAPT_STOPPED && return (; retcode = code, stop_rule = rule, rejection = :none)
    state == Int32(0) && return (; retcode = RC.MaxIters, stop_rule = VgtkCore.IterationCap, rejection = :none)
    return (; retcode = initial ? RC.InitialFailure : RC.Failure, stop_rule = VgtkCore.ShapeGate, rejection = _REJECTION[state])
end

# Apply solution + convergence/validity check — one thread per blob.
# Mirrors legacy: LU failure invalidates; !is_peak or aspect violation
# reverts to θ_old and stops; otherwise apply + the solve's `stops` (isbits,
# its tolerances at the accumulation precision) on the blob's model parameters
# after iteration `iter`, its record in `code`/`rule`. `nsteps` counts the
# blob's iterations.
@kernel inbounds = true unsafe_indices = true function _apply_check_ka!(
        theta, @Const(theta_old), @Const(AtWz), @Const(info), valid, converged, code, rule, nsteps,
        @Const(np), stops, iter, max_aspect_ratio
    )
    blob = @index(Global, Linear)
    if blob <= size(theta, 2) && valid[blob] && converged[blob] == Int32(0)
        nsteps[blob] += Int32(1)
        if info[blob] != Int32(0)
            valid[blob] = false
        else
            m = np[blob]
            θ = _solved_theta(AtWz, blob, m)
            refused = _shape_gate_state(θ[4], θ[5], θ[6], max_aspect_ratio)
            if refused != Int32(0)
                for j in 1:6
                    theta[j, blob] = theta_old[j, blob]
                end
                # Stopped, NOT converged: the shape gate refused the step (why).
                converged[blob] = refused
            else
                for j in 1:6
                    theta[j, blob] = θ[j]
                end
                # Core's criteria on the blob's m model parameters (no state, method or problem read)
                rr = VgtkCore.stop_reason(stops, nothing, nothing, nothing, view(theta, 1:Int(m), blob),
                                          view(theta_old, 1:Int(m), blob), iter)
                if rr !== VgtkCore.CONTINUE
                    converged[blob] = _ADAPT_STOPPED
                    code[blob], rule[blob] = rr
                end
            end
        end
    end
end

# Fused per-iteration update: residuals → weighted scale ŝ² → Newton ν
# (at most 5 steps, E-step weights from pin) → soft weights. The legacy
# thread-1 `break` past the barrier is the `sflag` broadcast the ν loop's
# condition reads — identical stop conditions, identical ν, well-defined
# barriers on every backend. A blob that is not live sets the flag at once.
@kernel inbounds = true unsafe_indices = true function _fused_ka!(
        r2, w, pin, s_hat_sq, nu,
        @Const(A), @Const(v), @Const(theta), @Const(bg), @Const(outlier_halfwidth),
        @Const(cnt), @Const(valid), @Const(offsets), spatial::Bool,
        @Const(converged), lgamma_f
    )
    @uniform nt = Int32(@groupsize()[1])
    @uniform Ta = eltype(theta)
    blob = @index(Group, Linear)
    tid = @index(Local, Linear)
    smem_a = @localmem eltype(theta) (256,)
    smem_b = @localmem eltype(theta) (256,)
    smem_c = @localmem eltype(theta) (256,)
    sflag = @localmem Int32 (1,)

    # --- Phase 1: residuals ---
    n, base = _blob_span(cnt, valid, converged, offsets, blob)
    i = Int32(tid)
    while i <= n
        gid = base + i
        r2[gid] = eltype(r2)(_adapt_r2(bg[blob] - Ta(v[gid]), _z_pred(Ta, A, theta, gid, blob)))
        i += nt
    end
    @synchronize()

    # --- Phase 2: weighted scale ŝ² ---
    n, base = _blob_span(cnt, valid, converged, offsets, blob)
    local_wr2 = zero(Ta)
    local_w = zero(Ta)
    i = Int32(tid)
    while i <= n
        gid = base + i
        # Product in STORAGE precision, then widen — legacy parity: the
        # CUDA kernel multiplied w*r2 as stored (Float32 by default)
        # before accumulating in Ta. Widening the factors first changes
        # the rounding and drifts ŝ² off the legacy trajectory.
        local_wr2 += Ta(w[gid] * r2[gid])
        local_w += Ta(w[gid])
        i += nt
    end
    smem_a[tid] = local_wr2
    smem_b[tid] = local_w
    @synchronize()
    tree_sum!(@context, smem_a, tid, nt)
    tree_sum!(@context, smem_b, tid, nt)
    if tid == 1
        live = valid[blob] && converged[blob] == Int32(0)
        live && (s_hat_sq[blob] = max(smem_a[1] / max(smem_b[1], Ta(1.0e-30)), Ta(1.0e-30)))
        sflag[1] = live ? Int32(0) : Int32(1)
    end
    @synchronize()

    # --- Phase 3: Newton ν (≤ 5 steps, fixed E-step weights from pin) ---
    @uniform iter = Int32(0)
    while iter < Int32(5) && sflag[1] == Int32(0)
        @uniform iter = iter + Int32(1)
        n, base = _blob_span(cnt, valid, converged, offsets, blob)
        ν = nu[blob]
        s2 = max(s_hat_sq[blob], Ta(1.0e-30))
        ψ_half_νp1, ψ_half_ν, _, _ = _nu_terms(ν)
        local_dQ = zero(Ta)
        local_d2Q = zero(Ta)
        local_w = zero(Ta)
        i = Int32(tid)
        while i <= n
            gid = base + i
            wi = Ta(pin[gid])
            if wi >= Ta(1.0e-15)
                dq_i, d2q_data_i = nu_point_terms(Ta(r2[gid]) / (ν * s2), ν, ψ_half_νp1, ψ_half_ν)
                local_dQ += wi * dq_i
                local_w += wi
                local_d2Q += wi * d2q_data_i
            end
            i += nt
        end
        smem_a[tid] = local_dQ
        smem_b[tid] = local_d2Q
        smem_c[tid] = local_w
        @synchronize()
        tree_sum!(@context, smem_a, tid, nt)
        tree_sum!(@context, smem_b, tid, nt)
        tree_sum!(@context, smem_c, tid, nt)
        if tid == 1
            ν = nu[blob]
            _, _, ψ1_half_νp1, ψ1_half_ν = _nu_terms(ν)
            ν_new, stop_b = next_nu_from_sums(ν, smem_a[1], smem_b[1], smem_c[1], ψ1_half_νp1, ψ1_half_ν)
            ν_new != ν && (nu[blob] = ν_new)
            sflag[1] = stop_b ? Int32(1) : Int32(0)
        end
        @synchronize()
    end

    # --- Phase 4: soft weights + spatial (stores pin for next ν M-step) ---
    n, base = _blob_span(cnt, valid, converged, offsets, blob)
    if n > Int32(0)
        mix = _blob_mixture(Ta, nu, s_hat_sq, outlier_halfwidth, blob, lgamma_f)
        i = Int32(tid)
        while i <= n
            _soft_weight!(w, pin, Ta, mix, r2, A, theta, base + i, blob, spatial)
            i += nt
        end
    end
end

# =============================================================================
# Driver — every backend
# =============================================================================

function _adapt_ka(
        img, sites::AbstractVector{S}, cfg::BlobAdaptation, stops::VgtkCore.StoppingCriterion,
        device::KA.Backend
    ) where {S <: Union{Disc, EllipticFrame}}
    N = length(sites)
    max_iter = iteration_budget(stops)   # the stops' budget (Core's one reading; no budget is its ArgumentError)
    N == 0 && return _unfitted(N)

    # Accumulation/solve precision by backend capability: Float64 on
    # CUDA/CPU (identical to the legacy kernels), Float32 on Metal.
    Ta = KA.supports_float64(device) ? Float64 : Float32
    lgamma_f = lgamma_lanczos
    exec = _adapt_exec(device)
    gs = exec.workgroupsize

    cutoff = cfg.cutoff
    spatial_weighting = _spatial(cfg.weighting)

    # The kernels promote per-pixel loads to Ta. The image is on `device`
    # through Core's one upload, on every backend: an array already there in
    # Float32 (the pipeline's) is used as it is; a Gray{Float64} image is read
    # at Ta (the legacy precision), anything else at Float32, an 8-bit or
    # 16-bit one converted on the device (`_device_image`).
    d_img = eltype(img) <: Gray{Float64} ? on_device(Ta, device, img) : _device_image(device, img)
    H, W = size(d_img)
    sat = saturation_bounds(Float64)   # float regime — same (1e-6, 1-1e-6) as legacy

    # --- Host: per-blob metadata (identical to legacy) ---
    hw_vec = Vector{Int32}(undef, N)
    spacing_vec = Vector{Float64}(undef, N)
    cx_vec = Vector{Float64}(undef, N)
    cy_vec = Vector{Float64}(undef, N)
    σ_vec = Vector{Float64}(undef, N)
    valid = trues(N)
    max_scale_px = _max_scale_px(cfg, W, H)
    image_rect = Rect(Size2(img))   # the clip rule is filter_blobs': the exact uncovered fraction of the blob's region

    for i in 1:N
        cx, cy = Float64.(centroid(sites[i]))
        σ = characteristic_scale(sites[i])
        hw_i, spacing_i = _scan_grid(cutoff * cfg.scan_padding * σ)
        hw = Int32(hw_i)
        cx_vec[i] = cx; cy_vec[i] = cy; hw_vec[i] = hw
        spacing_vec[i] = spacing_i; σ_vec[i] = σ

        σ > max_scale_px && (valid[i] = false; continue)

        (1.0 - coverage(region(sites[i], cutoff), image_rect)) > cfg.max_clip_ratio && (valid[i] = false)
    end
    for i in 1:N
        valid[i] || (hw_vec[i] = Int32(0))
    end

    # --- Flat-packed buffer layout ---
    n_alloc = [valid[i] ? Int32((2 * hw_vec[i] + 1)^2) : Int32(0) for i in 1:N]
    offsets = Vector{Int32}(undef, N + 1)
    offsets[1] = Int32(0)
    for i in 1:N
        offsets[i + 1] = offsets[i] + n_alloc[i]
    end
    total_pixels = Int(offsets[N + 1])
    total_pixels == 0 && return _unfitted(N)


    d_cx = ka_upload(Ta, device, cx_vec)
    d_cy = ka_upload(Ta, device, cy_vec)
    d_hw = ka_upload(Int32, device, hw_vec)
    d_spacing = ka_upload(Ta, device, spacing_vec)
    d_valid = ka_upload(Bool, device, collect(valid))
    d_offsets = ka_upload(Int32, device, offsets)

    # Per-pixel staging at Float32 — the only value the config field `store` ever
    # took before its 2026-09 deletion; kernels promote to Ta on every read.
    d_A = KA.zeros(device, Float32, total_pixels, 6)
    d_v = KA.zeros(device, Float32, total_pixels)
    d_f_obs = KA.zeros(device, Float32, total_pixels)
    d_cnt = KA.zeros(device, Int32, N)
    d_bg = KA.zeros(device, Ta, N)
    KA.synchronize(device)

    exec(_scan_ka!)(
        d_A, d_f_obs, d_v, d_cnt, d_bg,
        d_img, d_cx, d_cy, d_hw, d_spacing, d_valid, d_offsets,
        Int32(H), Int32(W), Ta(sat[1]), Ta(sat[2]), Ta(cfg.min_intensity);
        ndrange = gs * N
    )
    KA.synchronize(device)

    # --- n_params per blob ---
    counts_h = Array(d_cnt)
    np_vec = zeros(Int32, N)
    for i in 1:N
        valid[i] || continue
        n = Int(counts_h[i])
        n < _MIN_POINTS_ISOTROPIC && (valid[i] = false; continue)
        np_vec[i] = Int32(n < _MIN_POINTS_ANISOTROPIC ? 4 : 6)   # isotropic (θ₄ = θ₆, θ₅ = 0) or the full quadratic
    end
    d_np = ka_upload(Int32, device, np_vec)
    d_valid_live = ka_upload(Bool, device, collect(valid))

    # --- θ₀ seed (host, cheap); per-blob max(f_obs) reduced on device ---
    d_maxf = KA.zeros(device, Ta, N)
    exec(_segmented_maxf_ka!)(
        d_maxf, d_f_obs, d_cnt, d_valid_live, d_offsets; ndrange = gs * N
    )
    KA.synchronize(device)
    maxf_h = Array(d_maxf)
    theta_h = zeros(Ta, 6, N)
    for i in 1:N
        valid[i] || continue
        max_f = Float64(maxf_h[i])
        z_max = max_f > 0 ? log(max_f) : 0.0
        c = coeffs(_site_seed6(sites[i], z_max))
        for j in 1:6
            theta_h[j, i] = Ta(c[j])
        end
    end
    d_theta = ka_upload(Ta, device, theta_h)
    KA.synchronize(device)

    # --- IRLS buffers (NB no f_hat/r — write-only in the legacy kernels) ---
    d_r2 = KA.zeros(device, Float32, total_pixels)
    d_w = KA.allocate(device, Float32, total_pixels); fill!(d_w, one(Float32))
    d_pin = KA.allocate(device, Float32, total_pixels); fill!(d_pin, one(Float32))

    d_nu = KA.allocate(device, Ta, N); fill!(d_nu, Ta(4.0))
    d_s_hat_sq = KA.zeros(device, Ta, N)
    d_ohw = KA.zeros(device, Ta, N)

    d_AtWA = KA.zeros(device, Ta, 6, 6, N)
    d_AtWz = KA.zeros(device, Ta, 6, 1, N)
    d_info = KA.zeros(device, Int32, N)
    d_theta_old = KA.zeros(device, Ta, 6, N)
    d_converged = KA.zeros(device, Int32, N)
    d_code = KA.allocate(device, VgtkCore.ReturnCode.T, N); fill!(d_code, VgtkCore.ReturnCode.Default)
    d_rule = KA.allocate(device, VgtkCore.StopRule, N); fill!(d_rule, VgtkCore.NoRule)
    d_iterations = KA.zeros(device, Int32, N)
    kernel_stops = _stops_at(Ta, stops)
    KA.synchronize(device)

    # --- Initial residuals + fused sort/median/sweep + initial weights ---
    exec(_residuals_ka!)(
        d_r2, d_A, d_v, d_theta, d_bg, d_cnt, d_valid_live, d_offsets;
        ndrange = gs * N
    )
    exec(_sort_sweep_ka!)(
        d_nu, d_s_hat_sq, d_ohw, d_r2, d_np, d_cnt, d_valid_live, d_offsets,
        on_device(device, Ta.(log_gamma_table(Int(_SORT_PADDED), 1; alpha0 = 0.0))); ndrange = gs * N
    )
    exec(_soft_weights_ka!)(
        d_w, d_pin, d_r2, d_A, d_theta, d_nu, d_s_hat_sq, d_ohw,
        d_cnt, d_valid_live, d_offsets, spatial_weighting, lgamma_f;
        ndrange = gs * N
    )
    KA.synchronize(device)

    # --- IRLS loop ---
    initial = falses(N)    # refused at the first step from the seed (InitialFailure)
    for iter in 1:max_iter
        copyto!(d_theta_old, d_theta)

        d_AtWA .= zero(Ta)
        d_AtWz .= zero(Ta)
        exec(_accumulate_ka!)(
            d_AtWA, d_AtWz, d_A, d_v, d_w, d_bg,
            d_cnt, d_valid_live, d_offsets, d_np, d_converged;
            ndrange = gs * N
        )

        _lu6_kernel!(device, 256)(
            d_AtWA, d_AtWz, d_info, d_valid_live, d_converged;
            ndrange = 256 * cld(N, 256)
        )

        _apply_check_ka!(device, 256)(
            d_theta, d_theta_old, d_AtWz, d_info, d_valid_live, d_converged, d_code, d_rule, d_iterations,
            d_np, kernel_stops, iter, Ta(cfg.max_aspect_ratio);
            ndrange = 256 * cld(N, 256)
        )

        exec(_fused_ka!)(
            d_r2, d_w, d_pin, d_s_hat_sq, d_nu,
            d_A, d_v, d_theta, d_bg, d_ohw,
            d_cnt, d_valid_live, d_offsets, spatial_weighting,
            d_converged, lgamma_f;
            ndrange = gs * N
        )

        # A refusal of the very first step is told apart (one N-Int32 download).
        iter == 1 && (initial .= Array(d_converged) .>= _ADAPT_NOT_PEAK)

        # All-converged early exit (two tiny device reductions).
        n_active = Int(sum(d_valid_live .& (d_converged .== Int32(0))))
        n_active <= 0 && break
    end
    KA.synchronize(device)

    # --- Download + convert ---
    valid_live = Array(d_valid_live)
    theta_out = Array(d_theta)
    state = Array(d_converged)
    codes = Array(d_code); rules = Array(d_rule); nsteps = Int.(Array(d_iterations))
    code_out = fill(VgtkCore.ReturnCode.InitialFailure, N)    # never fitted: oversize, clipped, too few samples
    rule_out = fill(VgtkCore.NoRule, N)
    for i in 1:N
        valid[i] || continue
        if valid_live[i]
            o = _blob_outcome(state[i], codes[i], rules[i], initial[i])
            code_out[i], rule_out[i] = o.retcode, o.stop_rule
        else                                                  # a singular solve
            valid[i] = false
            code_out[i], rule_out[i] = VgtkCore.ReturnCode.Failure, VgtkCore.NonFinite
        end
    end
    u = _finalize_frames(sites, valid, state, codes, rules, initial, theta_out, σ_vec, cfg)
    for i in 1:N   # the frame gates dropped a fitted blob
        valid[i] && u[i] === nothing && ((code_out[i], rule_out[i]) = (VgtkCore.ReturnCode.Failure, VgtkCore.ShapeGate))
    end
    @debug "adapt: blob IRLS outcomes" n_blobs = N n_frames = count(!isnothing, u) n_capped = count(i -> valid[i] && code_out[i] == VgtkCore.ReturnCode.MaxIters, 1:N) n_not_peak = count(i -> valid[i] && state[i] == _ADAPT_NOT_PEAK, 1:N) n_aspect_ratio = count(i -> valid[i] && state[i] == _ADAPT_ASPECT_RATIO, 1:N) n_initial = count(i -> valid[i] && initial[i], 1:N) max_iter
    return EnsembleResult(u, code_out, rule_out, nsteps, fill(NaN, N))
end

# The result of an ensemble no blob of which was fitted (no detection, or no pixel to scan).
_unfitted(N) = EnsembleResult(Union{Nothing, BlobDetection{Float64}}[nothing for _ in 1:N], fill(VgtkCore.ReturnCode.InitialFailure, N),
                              fill(VgtkCore.NoRule, N), zeros(Int, N), fill(NaN, N))

# Shared finalize: θ → Paraboloid3D → EllipticFrame with the legacy gates, one entry per blob (`nothing`: dropped).
function _finalize_frames(sites, valid, state, codes, rules, initial, theta_out::AbstractMatrix, σ_vec, cfg::BlobAdaptation)
    frames = Vector{Union{Nothing, BlobDetection{Float64}}}(nothing, length(sites))
    for i in eachindex(sites)
        valid[i] || continue
        θ = SVector{6, Float64}(Float64(theta_out[j, i]) for j in 1:6)
        p = Paraboloid3D(θ)
        is_peak(p) || continue
        Σ = shape_matrix(p)
        is_valid_shape(Symmetric(Σ); cfg.max_aspect_ratio) || continue   # the kernel gate's bound (cfg), not Core's default

        cx, cy = Float64.(centroid(sites[i]))
        σ = σ_vec[i]
        frame = EllipticFrame(Point2(cx, cy), p)
        sr = characteristic_scale(frame) / σ
        (sr > cfg.max_scale_ratio || sr < 1 / cfg.max_scale_ratio) && continue
        frames[i] = Detection(frame, (; id = i, _blob_outcome(state[i], codes[i], rules[i], initial[i])...))
    end
    return frames
end
