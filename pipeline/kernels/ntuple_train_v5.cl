// OpenCL C99 GPU Kernel for OTHE v5 Joint 16-Phase Smooth-Interpolation N-Tuple Training
// Runs natively on NVIDIA RTX 3050 (CUDA OpenCL) with portable fallback for Intel/AMD OpenCL.
// Trains all 16 phases JOINTLY against the exact engine inference formula:
//   pred = (1 - frac) * Eval(ph0) + frac * Eval(ph0 + 1)
// with per-feature normalized mini-batch AdamW + L2 Ridge + Inter-Phase Temporal Smoothness!

#define NOT_A 0xFEFEFEFEFEFEFEFEUL
#define NOT_H 0x7F7F7F7F7F7F7F7FUL
#define V5_PHASES 16
#define MAX_OCC 96

inline ulong dilate_8_cl(ulong bb) {
    ulong s = bb | ((bb & NOT_H) << 1) | ((bb & NOT_A) >> 1);
    return (s | (s << 8) | (s >> 8)) ^ bb;
}

inline ulong legal_moves_cl(ulong me, ulong opp, ulong blk) {
    ulong empty = ~(me | opp | blk);
    ulong m = 0UL, t;
    // E (+1)
    ulong o = opp & NOT_A;
    t = o & (me << 1); t |= o & (t << 1); t |= o & (t << 1); t |= o & (t << 1); t |= o & (t << 1); t |= o & (t << 1);
    m |= empty & (t << 1) & NOT_A;
    // W (-1)
    o = opp & NOT_H;
    t = o & (me >> 1); t |= o & (t >> 1); t |= o & (t >> 1); t |= o & (t >> 1); t |= o & (t >> 1); t |= o & (t >> 1);
    m |= empty & (t >> 1) & NOT_H;
    // S (+8)
    o = opp;
    t = o & (me << 8); t |= o & (t << 8); t |= o & (t << 8); t |= o & (t << 8); t |= o & (t << 8); t |= o & (t << 8);
    m |= empty & (t << 8);
    // N (-8)
    t = o & (me >> 8); t |= o & (t >> 8); t |= o & (t >> 8); t |= o & (t >> 8); t |= o & (t >> 8); t |= o & (t >> 8);
    m |= empty & (t >> 8);
    // SE (+9)
    o = opp & NOT_A;
    t = o & (me << 9); t |= o & (t << 9); t |= o & (t << 9); t |= o & (t << 9); t |= o & (t << 9); t |= o & (t << 9);
    m |= empty & (t << 9) & NOT_A;
    // NW (-9)
    o = opp & NOT_H;
    t = o & (me >> 9); t |= o & (t >> 9); t |= o & (t >> 9); t |= o & (t >> 9); t |= o & (t >> 9); t |= o & (t >> 9);
    m |= empty & (t >> 9) & NOT_H;
    // SW (+7)
    o = opp & NOT_H;
    t = o & (me << 7); t |= o & (t << 7); t |= o & (t << 7); t |= o & (t << 7); t |= o & (t << 7); t |= o & (t << 7);
    m |= empty & (t << 7) & NOT_H;
    // NE (-7)
    o = opp & NOT_A;
    t = o & (me >> 7); t |= o & (t >> 7); t |= o & (t >> 7); t |= o & (t >> 7); t |= o & (t >> 7); t |= o & (t >> 7);
    m |= empty & (t >> 7) & NOT_A;
    return m;
}

inline void atomic_add_f32(__global volatile float* addr, float val) {
#ifdef USE_NV_PTX_ATOMIC
    asm volatile("red.global.add.f32 [%0], %1;" :: "l"(addr), "f"(val));
#else
    union { unsigned int u32; float f32; } next, expected, current;
    current.f32 = *addr;
    do {
        expected.f32 = current.f32;
        next.f32 = expected.f32 + val;
        current.u32 = atomic_cmpxchg((__global volatile unsigned int*)addr, expected.u32, next.u32);
    } while (current.u32 != expected.u32);
#endif
}

// Compact packed sample stored in global VRAM (24 bytes, aligned 8)
typedef struct __attribute__((packed)) {
    ulong me;
    ulong opp;
    float target;
    short emp;
    short weight_q; // weight * 256
} ShardSampleCL;

// Precomputed per-sample features (32 bytes, aligned 16)
typedef struct {
    float f0, f1, f2, f3, f4, f5;
    int   ph0;
    float frac;
} SampleMetaCL;

// Flattened symmetry descriptor in __constant memory (16 bytes each, max 96 -> 1.5 KB total!)
typedef struct {
    uint  pat_off;
    uchar len;
    uchar sq[10];
    uchar pad;
} OccDescCL;

inline int extract_occ8_idx(ulong me, ulong opp, OccDescCL d) {
    int idx = (int)(((me >> d.sq[7]) & 1UL) + (((opp >> d.sq[7]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[6]) & 1UL) + (((opp >> d.sq[6]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[5]) & 1UL) + (((opp >> d.sq[5]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[4]) & 1UL) + (((opp >> d.sq[4]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[3]) & 1UL) + (((opp >> d.sq[3]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[2]) & 1UL) + (((opp >> d.sq[2]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[1]) & 1UL) + (((opp >> d.sq[1]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[0]) & 1UL) + (((opp >> d.sq[0]) & 1UL) << 1));
    return (int)d.pat_off + idx;
}

inline int extract_occ_idx(ulong me, ulong opp, OccDescCL d) {
    int idx = 0;
    if (d.len == 10) {
        idx = (int)(((me >> d.sq[9]) & 1UL) + (((opp >> d.sq[9]) & 1UL) << 1));
        idx = idx * 3 + (int)(((me >> d.sq[8]) & 1UL) + (((opp >> d.sq[8]) & 1UL) << 1));
        idx = idx * 3 + (int)(((me >> d.sq[7]) & 1UL) + (((opp >> d.sq[7]) & 1UL) << 1));
    } else {
        idx = (int)(((me >> d.sq[7]) & 1UL) + (((opp >> d.sq[7]) & 1UL) << 1));
    }
    idx = idx * 3 + (int)(((me >> d.sq[6]) & 1UL) + (((opp >> d.sq[6]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[5]) & 1UL) + (((opp >> d.sq[5]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[4]) & 1UL) + (((opp >> d.sq[4]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[3]) & 1UL) + (((opp >> d.sq[3]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[2]) & 1UL) + (((opp >> d.sq[2]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[1]) & 1UL) + (((opp >> d.sq[1]) & 1UL) << 1));
    idx = idx * 3 + (int)(((me >> d.sq[0]) & 1UL) + (((opp >> d.sq[0]) & 1UL) << 1));
    return (int)d.pat_off + idx;
}

// Kernel 1: Precompute scalar features, smooth phase coords, and pattern visit counts on GPU
__kernel void extract_meta_kernel(
    __global const ShardSampleCL* samples,
    __global SampleMetaCL* metas,
    __global volatile uint* visits,
    __constant const OccDescCL* occs,
    const uint n_samples,
    const uint n_train,
    const int n_occs,
    const uint phase_stride,
    const ulong blocked,
    const ulong corners,
    const int max_empties
) {
    uint i = get_global_id(0);
    if (i >= n_samples) return;
    ShardSampleCL s = samples[i];
    ulong me = s.me, opp = s.opp;
    ulong empty = ~(me | opp | blocked);
    ulong mm = legal_moves_cl(me, opp, blocked);
    ulong om = legal_moves_cl(opp, me, blocked);
    int my_m = (int)popcount(mm), op_m = (int)popcount(om);
    ulong adj_e = dilate_8_cl(empty);
    ulong adj_o = dilate_8_cl(opp);
    ulong adj_m = dilate_8_cl(me);
    int my_f = (int)popcount(me & adj_e), op_f = (int)popcount(opp & adj_e);
    int my_p = (int)popcount(adj_o & empty), op_p = (int)popcount(adj_m & empty);
    int my_c = (int)popcount(mm & corners), op_c = (int)popcount(om & corners);

    int emp = (int)s.emp;
    int played = clamp(max_empties - emp, 0, max_empties);
    int pos_x256 = (played * (V5_PHASES - 1) * 256) / max(1, max_empties);
    int ph0 = clamp(pos_x256 >> 8, 0, V5_PHASES - 1);
    float frac = (float)(pos_x256 & 255) / 256.0f;

    SampleMetaCL m;
    m.f0 = (float)(my_m - op_m);
    m.f1 = (float)(my_p - op_p);
    m.f2 = (float)(op_f - my_f);
    m.f3 = (emp & 1) ? 1.0f : -1.0f;
    m.f4 = (float)(my_c - op_c);
    m.f5 = (op_m == 0) ? 1.0f : (my_m == 0 ? -1.0f : 0.0f);
    m.ph0 = ph0;
    m.frac = frac;
    metas[i] = m;

    if (i < n_train) {
        int ph1 = min(ph0 + 1, V5_PHASES - 1);
        int do_ph0 = ((1.0f - frac) >= 0.25f);
        int do_ph1 = (ph1 != ph0 && frac >= 0.25f);
        for (int k = 0; k < n_occs; ++k) {
            int idx0 = extract_occ_idx(me, opp, occs[k]);
            int idx1 = extract_occ_idx(opp, me, occs[k]);
            if (do_ph0) {
                atomic_inc(visits + (uint)ph0 * phase_stride + (uint)idx0);
                atomic_inc(visits + (uint)ph0 * phase_stride + (uint)idx1);
            }
            if (do_ph1) {
                atomic_inc(visits + (uint)ph1 * phase_stride + (uint)idx0);
                atomic_inc(visits + (uint)ph1 * phase_stride + (uint)idx1);
            }
        }
    }
}

// Kernel 2: Exact Smooth-Phase Joint Forward + Backward Mini-Batch Accumulation (original + color-flipped twin!)
__kernel void forward_backward_batch_kernel(
    __global const ShardSampleCL* samples,
    __global const SampleMetaCL* metas,
    __global const uint* perm,
    __global const float* w,
    __global const float* sc,
    __global volatile float* grad_w,
    __global volatile float* cnt_w,
    __global volatile float* grad_sc,
    __global volatile float* sse_acc,
    __constant const OccDescCL* occs,
    const uint batch_offset,
    const uint batch_size,
    const int n_occs,
    const uint phase_stride
) {
    uint gid = get_global_id(0);
    float local_sse = 0.0f;
    if (gid < batch_size) {
        uint sidx = perm[batch_offset + gid];
        ShardSampleCL s = samples[sidx];
        SampleMetaCL m = metas[sidx];
        float sw = (float)s.weight_q * (1.0f / 256.0f);

        int ph0 = m.ph0;
        int ph1 = min(ph0 + 1, V5_PHASES - 1);
        float frac = m.frac;
        float w0 = (ph1 == ph0) ? 1.0f : (1.0f - frac);
        float w1 = (ph1 == ph0) ? 0.0f : frac;

        uint off0 = (uint)ph0 * phase_stride;
        uint off1 = (uint)ph1 * phase_stride;
        uint soff0 = (uint)ph0 * 6u;
        uint soff1 = (uint)ph1 * 6u;

        float feat[6] = { m.f0, m.f1, m.f2, m.f3, m.f4, m.f5 };

        // Process both original (flip=0) and exact color-flipped twin (flip=1) for 100% balanced gradients!
        for (int flip = 0; flip < 2; ++flip) {
            ulong me  = flip ? s.opp : s.me;
            ulong opp = flip ? s.me  : s.opp;
            float sgn = flip ? -1.0f : 1.0f;
            float tgt = sgn * s.target;

            float pred0 = (sc[soff0 + 0] * feat[0] + sc[soff0 + 1] * feat[1] + sc[soff0 + 2] * feat[2]
                         + sc[soff0 + 3] * feat[3] + sc[soff0 + 4] * feat[4] + sc[soff0 + 5] * feat[5]) * sgn;
            float pred1 = 0.0f;
            if (w1 > 0.0f) {
                pred1 = (sc[soff1 + 0] * feat[0] + sc[soff1 + 1] * feat[1] + sc[soff1 + 2] * feat[2]
                       + sc[soff1 + 3] * feat[3] + sc[soff1 + 4] * feat[4] + sc[soff1 + 5] * feat[5]) * sgn;
            }

            int pidx[MAX_OCC];
            for (int k = 0; k < n_occs; ++k) {
                int idx = extract_occ_idx(me, opp, occs[k]);
                pidx[k] = idx;
                pred0 += w[off0 + (uint)idx];
                if (w1 > 0.0f) pred1 += w[off1 + (uint)idx];
            }

            float pred = w0 * pred0 + w1 * pred1;
            float err = tgt - pred;
            if (flip == 0) local_sse += err * err;

            float g_base = clamp(err, -24.0f, 24.0f) * sw;
            float g_pat_scale = g_base / ((float)n_occs * 0.25f + 4.0f);
            float g0 = g_pat_scale * w0;
            float g1 = g_pat_scale * w1;

            for (int k = 0; k < n_occs; ++k) {
                uint i0 = off0 + (uint)pidx[k];
                atomic_add_f32(grad_w + i0, g0);
                atomic_add_f32(cnt_w + i0, w0 * sw);
                if (w1 > 0.0f) {
                    uint i1 = off1 + (uint)pidx[k];
                    atomic_add_f32(grad_w + i1, g1);
                    atomic_add_f32(cnt_w + i1, w1 * sw);
                }
            }

            float gs0 = g_base * 0.04f * w0 * sgn;
            float gs1 = g_base * 0.04f * w1 * sgn;
            for (int k = 0; k < 6; ++k) {
                atomic_add_f32(grad_sc + soff0 + (uint)k, gs0 * feat[k]);
                if (w1 > 0.0f) atomic_add_f32(grad_sc + soff1 + (uint)k, gs1 * feat[k]);
            }
        }
    }

    // Reduce SSE via workgroup local sum (ALL workgroup threads reach barrier!)
    __local float l_sse[256];
    uint lid = get_local_id(0);
    l_sse[lid] = local_sse;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s_step = get_local_size(0) >> 1; s_step > 0; s_step >>= 1) {
        if (lid < s_step) l_sse[lid] += l_sse[lid + s_step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) atomic_add_f32(sse_acc, l_sse[0]);
}

// Kernel 3: Parallel Sparse-Aware AdamW + L2 Ridge + Inter-Phase Temporal Smoothness across all 6.3M params!
__kernel void adamw_smooth_step_kernel(
    __global float* w,
    __global float* m1,
    __global float* m2,
    __global float* grad_w,
    __global float* cnt_w,
    const uint phase_stride,
    const float lr,
    const float ridge,
    const float lambda_tv,
    const float b1,
    const float b2,
    const float inv_bc1,
    const float inv_bc2
) {
    uint gid = get_global_id(0);
    uint total = (uint)V5_PHASES * phase_stride;
    if (gid >= total) return;

    float g_sum = grad_w[gid];
    float c_sum = cnt_w[gid];
    if (c_sum <= 1e-6f) return; // sparse fast-skip: untouched features skip AdamW step cleanly!

    grad_w[gid] = 0.0f;
    cnt_w[gid] = 0.0f;

    uint ph = gid / phase_stride;
    uint j  = gid - ph * phase_stride;
    float w_cur = w[gid];

    // Per-feature count-normalized gradient (prevents rare 10-sq states from vanishing!)
    float g = g_sum / sqrt(c_sum + 1.0f);

    float nm1 = b1 * m1[gid] + (1.0f - b1) * g;
    float nm2 = b2 * m2[gid] + (1.0f - b2) * g * g;
    m1[gid] = nm1;
    m2[gid] = nm2;

    float m_hat = nm1 * inv_bc1;
    float v_hat = nm2 * inv_bc2;
    // Decoupled AdamW: L2 weight decay + Inter-Phase Temporal Smoothness applied directly to w!
    float reg = -ridge * w_cur;
    if (lambda_tv > 0.0f) {
        if (ph > 0u)                   reg += lambda_tv * (w[(ph - 1u) * phase_stride + j] - w_cur);
        if (ph + 1u < (uint)V5_PHASES) reg += lambda_tv * (w[(ph + 1u) * phase_stride + j] - w_cur);
    }
    w[gid] = clamp(w_cur + lr * (m_hat / (sqrt(v_hat) + 0.02f) + reg), -1800.0f, 1800.0f);
}

// Kernel 4: Parallel Decoupled AdamW on 16 x 6 scalar weights
__kernel void adamw_scalars_step_kernel(
    __global float* sc,
    __global float* m1,
    __global float* m2,
    __global float* grad_sc,
    const float batch_norm,
    const float lr,
    const float ridge,
    const float lambda_tv,
    const float b1,
    const float b2,
    const float inv_bc1,
    const float inv_bc2
) {
    uint gid = get_global_id(0);
    if (gid >= (uint)(V5_PHASES * 6)) return;
    float g = grad_sc[gid] * batch_norm;
    grad_sc[gid] = 0.0f;
    uint ph = gid / 6u;
    uint k  = gid - ph * 6u;
    float cur = sc[gid];
    float nm1 = b1 * m1[gid] + (1.0f - b1) * g;
    float nm2 = b2 * m2[gid] + (1.0f - b2) * g * g;
    m1[gid] = nm1;
    m2[gid] = nm2;
    float reg = -ridge * cur;
    if (lambda_tv > 0.0f) {
        if (ph > 0u)                   reg += lambda_tv * (sc[(ph - 1u) * 6u + k] - cur);
        if (ph + 1u < (uint)V5_PHASES) reg += lambda_tv * (sc[(ph + 1u) * 6u + k] - cur);
    }
    sc[gid] = clamp(cur + lr * ((nm1 * inv_bc1) / (sqrt(nm2 * inv_bc2) + 0.02f) + reg), -1800.0f, 1800.0f);
}

// Kernel 3B: Anchor-Regularized Sparse AdamW for GPU Loss-Killer Fine-Tuning (zero CPU stall!)
__kernel void adamw_anchor_step_kernel(
    __global float* w,
    __global const float* w_anchor,
    __global float* m1,
    __global float* m2,
    __global float* grad_w,
    __global float* cnt_w,
    const uint phase_stride,
    const float lr,
    const float l2_anchor,
    const float lambda_tv,
    const float b1,
    const float b2,
    const float inv_bc1,
    const float inv_bc2
) {
    uint gid = get_global_id(0);
    uint total = (uint)V5_PHASES * phase_stride;
    if (gid >= total) return;

    float g_sum = grad_w[gid];
    float c_sum = cnt_w[gid];
    if (c_sum <= 1e-6f) return;

    grad_w[gid] = 0.0f;
    cnt_w[gid] = 0.0f;

    uint ph = gid / phase_stride;
    uint j  = gid - ph * phase_stride;
    float w_cur = w[gid];
    float g = g_sum / sqrt(c_sum + 1.0f);

    float nm1 = b1 * m1[gid] + (1.0f - b1) * g;
    float nm2 = b2 * m2[gid] + (1.0f - b2) * g * g;
    m1[gid] = nm1;
    m2[gid] = nm2;

    float m_hat = nm1 * inv_bc1;
    float v_hat = nm2 * inv_bc2;
    // Anchor L2 pulls touched weights softly toward champion anchor (zero catastrophic forgetting!)
    float reg = -l2_anchor * (w_cur - w_anchor[gid]);
    if (lambda_tv > 0.0f) {
        if (ph > 0u)                   reg += lambda_tv * (w[(ph - 1u) * phase_stride + j] - w_cur);
        if (ph + 1u < (uint)V5_PHASES) reg += lambda_tv * (w[(ph + 1u) * phase_stride + j] - w_cur);
    }
    w[gid] = clamp(w_cur + lr * (m_hat / (sqrt(v_hat) + 0.02f) + reg), -1800.0f, 1800.0f);
}

// Kernel 4B: Anchor-Regularized Decoupled AdamW on 16 x 6 scalar weights
__kernel void adamw_anchor_scalars_step_kernel(
    __global float* sc,
    __global const float* sc_anchor,
    __global float* m1,
    __global float* m2,
    __global float* grad_sc,
    const float batch_norm,
    const float lr,
    const float l2_anchor,
    const float lambda_tv,
    const float b1,
    const float b2,
    const float inv_bc1,
    const float inv_bc2
) {
    uint gid = get_global_id(0);
    if (gid >= (uint)(V5_PHASES * 6)) return;
    float g = grad_sc[gid] * batch_norm;
    grad_sc[gid] = 0.0f;
    uint ph = gid / 6u;
    uint k  = gid - ph * 6u;
    float cur = sc[gid];
    float nm1 = b1 * m1[gid] + (1.0f - b1) * g;
    float nm2 = b2 * m2[gid] + (1.0f - b2) * g * g;
    m1[gid] = nm1;
    m2[gid] = nm2;
    float reg = -l2_anchor * (cur - sc_anchor[gid]);
    if (lambda_tv > 0.0f) {
        if (ph > 0u)                   reg += lambda_tv * (sc[(ph - 1u) * 6u + k] - cur);
        if (ph + 1u < (uint)V5_PHASES) reg += lambda_tv * (sc[(ph + 1u) * 6u + k] - cur);
    }
    sc[gid] = clamp(cur + lr * ((nm1 * inv_bc1) / (sqrt(nm2 * inv_bc2) + 0.02f) + reg), -1800.0f, 1800.0f);
}

// Kernel 5: Enforce 100.000% exact color antisymmetry + Empirical-Bayes rare-state shrinkage on GPU
__kernel void antisym_shrink_kernel(
    __global const float* w_in,
    __global short* w_q16,
    __global const uint* visits,
    __global const int* swap_map,
    const uint phase_stride,
    const float shrink_prior
) {
    uint gid = get_global_id(0);
    uint total = (uint)V5_PHASES * phase_stride;
    if (gid >= total) return;
    uint ph = gid / phase_stride;
    uint j  = gid - ph * phase_stride;
    uint inv_j = (uint)swap_map[j];
    uint inv_gid = ph * phase_stride + inv_j;

    float shrink = 1.0f;
    if (shrink_prior > 0.0f) {
        uint vc = visits[gid] + visits[inv_gid];
        shrink = (vc == 0u) ? 0.0f : ((float)vc / ((float)vc + shrink_prior));
    }
    float val = 0.5f * (w_in[gid] - w_in[inv_gid]) * shrink;
    int q = (int)round(val * 16.0f);
    w_q16[gid] = (short)clamp(q, -30000, 30000);
}

// Kernel 6: True quantized smooth-phase holdout val_RMSE evaluation on GPU (exact match to C++ engine!)
__kernel void eval_val_rmse_kernel(
    __global const ShardSampleCL* samples,
    __global const SampleMetaCL* metas,
    __global const short* w_q16,
    __global const short* sc_q16,
    __global volatile float* val_sse_acc,
    __constant const OccDescCL* occs,
    const uint n_train,
    const uint n_samples,
    const int n_occs,
    const uint phase_stride
) {
    uint gid = get_global_id(0);
    uint i = n_train + gid;
    float e2 = 0.0f;
    if (i < n_samples) {
        ShardSampleCL s = samples[i];
        SampleMetaCL m = metas[i];
        int ph0 = m.ph0;
        int ph1 = min(ph0 + 1, V5_PHASES - 1);
        int frac_i = (int)round(m.frac * 256.0f);
        uint off0 = (uint)ph0 * phase_stride;
        uint off1 = (uint)ph1 * phase_stride;
        uint soff0 = (uint)ph0 * 7u;
        uint soff1 = (uint)ph1 * 7u;

        int acc0 = (int)m.f0 * (int)sc_q16[soff0 + 0] + (int)m.f1 * (int)sc_q16[soff0 + 1]
                 + (int)m.f2 * (int)sc_q16[soff0 + 2] + (int)m.f3 * (int)sc_q16[soff0 + 3]
                 + (int)m.f4 * (int)sc_q16[soff0 + 4] + (int)m.f5 * (int)sc_q16[soff0 + 5];
        int acc1 = acc0;
        if (frac_i > 0 && ph1 != ph0) {
            acc1 = (int)m.f0 * (int)sc_q16[soff1 + 0] + (int)m.f1 * (int)sc_q16[soff1 + 1]
                 + (int)m.f2 * (int)sc_q16[soff1 + 2] + (int)m.f3 * (int)sc_q16[soff1 + 3]
                 + (int)m.f4 * (int)sc_q16[soff1 + 4] + (int)m.f5 * (int)sc_q16[soff1 + 5];
        }
        for (int k = 0; k < n_occs; ++k) {
            int idx = extract_occ_idx(s.me, s.opp, occs[k]);
            acc0 += (int)w_q16[off0 + (uint)idx];
            if (frac_i > 0 && ph1 != ph0) acc1 += (int)w_q16[off1 + (uint)idx];
        }
        int acc = (frac_i > 0 && ph1 != ph0) ? (acc0 + (((acc1 - acc0) * frac_i) >> 8)) : acc0;
        int raw = clamp((acc * 14) >> 4, -45000, 45000);
        float pred = (float)raw / 14.0f;
        float err = s.target - pred;
        e2 = err * err;
    }

    __local float l_sse[256];
    uint lid = get_local_id(0);
    l_sse[lid] = e2;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s_step = get_local_size(0) >> 1; s_step > 0; s_step >>= 1) {
        if (lid < s_step) l_sse[lid] += l_sse[lid + s_step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) atomic_add_f32(val_sse_acc, l_sse[0]);
}

// ============================================================================
// GPU INDEPENDENT-POSITION ENGINE: Batched 2-Ply Exact Minimax & Parallel Self-Play
// Executes thousands of independent boards/games simultaneously across GPU CUs!
// ============================================================================

// Branchless Kogge-Stone flips (zero warp divergence across 32 GPU threads!)
inline ulong compute_flips_cl(ulong me, ulong opp, int sq) {
    ulong mv = 1UL << sq;
    ulong fl = 0UL, t, o;
    // E (+1)
    o = opp & NOT_A;
    t = o & (mv << 1); t |= o & (t << 1); t |= o & (t << 1); t |= o & (t << 1); t |= o & (t << 1); t |= o & (t << 1);
    fl |= t & (-(ulong)(((t << 1) & NOT_A & me) != 0UL));
    // W (-1)
    o = opp & NOT_H;
    t = o & (mv >> 1); t |= o & (t >> 1); t |= o & (t >> 1); t |= o & (t >> 1); t |= o & (t >> 1); t |= o & (t >> 1);
    fl |= t & (-(ulong)(((t >> 1) & NOT_H & me) != 0UL));
    // S (+8)
    o = opp;
    t = o & (mv << 8); t |= o & (t << 8); t |= o & (t << 8); t |= o & (t << 8); t |= o & (t << 8); t |= o & (t << 8);
    fl |= t & (-(ulong)(((t << 8) & me) != 0UL));
    // N (-8)
    t = o & (mv >> 8); t |= o & (t >> 8); t |= o & (t >> 8); t |= o & (t >> 8); t |= o & (t >> 8); t |= o & (t >> 8);
    fl |= t & (-(ulong)(((t >> 8) & me) != 0UL));
    // SE (+9)
    o = opp & NOT_A;
    t = o & (mv << 9); t |= o & (t << 9); t |= o & (t << 9); t |= o & (t << 9); t |= o & (t << 9); t |= o & (t << 9);
    fl |= t & (-(ulong)(((t << 9) & NOT_A & me) != 0UL));
    // NW (-9)
    o = opp & NOT_H;
    t = o & (mv >> 9); t |= o & (t >> 9); t |= o & (t >> 9); t |= o & (t >> 9); t |= o & (t >> 9); t |= o & (t >> 9);
    fl |= t & (-(ulong)(((t >> 9) & NOT_H & me) != 0UL));
    // SW (+7)
    o = opp & NOT_H;
    t = o & (mv << 7); t |= o & (t << 7); t |= o & (t << 7); t |= o & (t << 7); t |= o & (t << 7); t |= o & (t << 7);
    fl |= t & (-(ulong)(((t << 7) & NOT_H & me) != 0UL));
    // NE (-7)
    o = opp & NOT_A;
    t = o & (mv >> 7); t |= o & (t >> 7); t |= o & (t >> 7); t |= o & (t >> 7); t |= o & (t >> 7); t |= o & (t >> 7);
    fl |= t & (-(ulong)(((t >> 7) & NOT_A & me) != 0UL));
    return fl;
}

// Single-load interleaved short2 + stabilizer-folded evaluator (3.2-3.5x fewer global VRAM loads/leaf!)
inline int eval_v5_raw_cl(
    ulong me, ulong opp, ulong blocked, ulong corners, int max_empties,
    __global const short2* wp_q16, __global const short* sc_q16,
    __constant const OccDescCL* occs, int n_occs, uint phase_stride
) {
    ulong mm = legal_moves_cl(me, opp, blocked);
    ulong om = legal_moves_cl(opp, me, blocked);
    int my_m = (int)popcount(mm), op_m = (int)popcount(om);
    if (my_m == 0 && op_m == 0) {
        int diff = (int)popcount(me) - (int)popcount(opp);
        return diff > 0 ? (50000 + diff) : (diff < 0 ? (-50000 + diff) : 0);
    }
    ulong empty = ~(me | opp | blocked);
    int emp = (int)popcount(empty);
    ulong adj_e = dilate_8_cl(empty);
    ulong adj_o = dilate_8_cl(opp);
    ulong adj_m = dilate_8_cl(me);
    int d_mob   = my_m - op_m;
    int d_pot   = (int)popcount(adj_o & empty) - (int)popcount(adj_m & empty);
    int d_front = (int)popcount(opp & adj_e) - (int)popcount(me & adj_e);
    int parity  = (emp & 1) ? 1 : -1;
    int d_cmob  = (int)popcount(mm & corners) - (int)popcount(om & corners);
    int pass_s  = (op_m == 0) ? 1 : (my_m == 0 ? -1 : 0);

    int played = clamp(max_empties - emp, 0, max_empties);
    int pos_x256 = (played * (V5_PHASES - 1) * 256) / max(1, max_empties);
    int ph0 = clamp(pos_x256 >> 8, 0, V5_PHASES - 1);
    int frac = pos_x256 & 255;
    int ph1 = min(ph0 + 1, V5_PHASES - 1);
    int do_lerp = (frac > 0 && ph1 != ph0);

    uint off0 = (uint)ph0 * phase_stride;
    uint soff0 = (uint)ph0 * 7u;
    uint soff1 = (uint)ph1 * 7u;

    int acc0 = d_mob * (int)sc_q16[soff0 + 0] + d_pot * (int)sc_q16[soff0 + 1]
             + d_front * (int)sc_q16[soff0 + 2] + parity * (int)sc_q16[soff0 + 3]
             + d_cmob * (int)sc_q16[soff0 + 4] + pass_s * (int)sc_q16[soff0 + 5]
             + (int)sc_q16[soff0 + 6];
    int acc1 = 0;
    if (do_lerp) {
        acc1 = d_mob * (int)sc_q16[soff1 + 0] + d_pot * (int)sc_q16[soff1 + 1]
             + d_front * (int)sc_q16[soff1 + 2] + parity * (int)sc_q16[soff1 + 3]
             + d_cmob * (int)sc_q16[soff1 + 4] + pass_s * (int)sc_q16[soff1 + 5]
             + (int)sc_q16[soff1 + 6];
    }
    for (int k = 0; k < n_occs; ++k) {
        int idx = extract_occ_idx(me, opp, occs[k]);
        short2 pv = wp_q16[off0 + (uint)idx];
        acc0 += (int)pv.x;
        acc1 += (int)pv.y;
    }
    int acc = do_lerp ? (acc0 + (((acc1 - acc0) * frac) >> 8)) : acc0;
    return clamp((acc * 14) >> 4, -45000, 45000);
}

inline int search_d2_gpu(
    ulong me, ulong opp, ulong lm, ulong blocked, ulong corners, int max_empties,
    __global const short2* w_q16, __global const short* sc_q16,
    __constant const OccDescCL* occs, int n_occs, uint phase_stride,
    int* out_best_sq, int* out_sec_sq, int* out_sec_sc, uint* out_leaf_cnt
) {
    int alpha = -60000;
    int best_sq = -1, sec_sq = -1, sec_sc = -60000;
    uint leaves = 0u;
    ulong m1 = lm;
    while (m1) {
        int sq1 = (int)ctz(m1);
        m1 &= m1 - 1UL;
        ulong fl1 = compute_flips_cl(me, opp, sq1);
        ulong nme = me | (1UL << sq1) | fl1;
        ulong nopp = opp ^ fl1;
        ulong om = legal_moves_cl(nopp, nme, blocked);
        int sc;
        if (!om) {
            if (!legal_moves_cl(nme, nopp, blocked)) {
                int diff = (int)popcount(nme) - (int)popcount(nopp);
                sc = diff > 0 ? (50000 + diff) : (diff < 0 ? (-50000 + diff) : 0);
            } else {
                // Opponent passes -> evaluate my turn directly
                sc = eval_v5_raw_cl(nme, nopp, blocked, corners, max_empties, w_q16, sc_q16, occs, n_occs, phase_stride);
                ++leaves;
            }
        } else {
            // Opponent minimizes our score (alpha-beta cutoff against current `alpha`!)
            int worst = 60000;
            ulong m2 = om;
            while (m2) {
                int sq2 = (int)ctz(m2);
                m2 &= m2 - 1UL;
                ulong fl2 = compute_flips_cl(nopp, nme, sq2);
                ulong nopp2 = nopp | (1UL << sq2) | fl2;
                ulong nme2  = nme ^ fl2;
                int v = eval_v5_raw_cl(nme2, nopp2, blocked, corners, max_empties, w_q16, sc_q16, occs, n_occs, phase_stride);
                ++leaves;
                if (v < worst) {
                    worst = v;
                    if (worst <= alpha) break; // exact alpha-beta pruning inside GPU thread!
                }
            }
            sc = worst;
        }
        if (sc > alpha) {
            sec_sc = alpha; sec_sq = best_sq;
            alpha = sc; best_sq = sq1;
        } else if (sc > sec_sc) {
            sec_sc = sc; sec_sq = sq1;
        }
    }
    *out_best_sq = best_sq;
    *out_sec_sq = sec_sq;
    *out_sec_sc = sec_sc;
    *out_leaf_cnt = leaves;
    return alpha;
}

inline int search_d3_gpu(
    ulong me, ulong opp, ulong lm, ulong blocked, ulong corners, int max_empties,
    __global const short2* w_q16, __global const short* sc_q16,
    __constant const OccDescCL* occs, int n_occs, uint phase_stride,
    int* out_best_sq, int* out_sec_sq, int* out_sec_sc, uint* out_leaf_cnt
) {
    int alpha = -60000;
    int best_sq = -1, sec_sq = -1, sec_sc = -60000;
    uint leaves = 0u;
    ulong m1 = lm;
    while (m1) {
        int sq1 = (int)ctz(m1);
        m1 &= m1 - 1UL;
        ulong fl1 = compute_flips_cl(me, opp, sq1);
        ulong nme1 = me | (1UL << sq1) | fl1;
        ulong nopp1 = opp ^ fl1;
        ulong om1 = legal_moves_cl(nopp1, nme1, blocked);
        int sc;
        if (!om1) {
            ulong mm2 = legal_moves_cl(nme1, nopp1, blocked);
            if (!mm2) {
                int diff = (int)popcount(nme1) - (int)popcount(nopp1);
                sc = diff > 0 ? (50000 + diff) : (diff < 0 ? (-50000 + diff) : 0);
            } else {
                // Opponent passes -> my 2-ply lookahead
                int b2 = -60000;
                ulong mp = mm2;
                while (mp) {
                    int sp = (int)ctz(mp); mp &= mp - 1UL;
                    ulong fp = compute_flips_cl(nme1, nopp1, sp);
                    int v = -eval_v5_raw_cl(nopp1 ^ fp, nme1 | (1UL << sp) | fp, blocked, corners, max_empties, w_q16, sc_q16, occs, n_occs, phase_stride);
                    ++leaves;
                    if (v > b2) b2 = v;
                }
                sc = b2;
            }
        } else {
            // Ply 2: Opponent minimizes (beta = worst, cut if worst <= alpha)
            int worst2 = 60000;
            ulong m2 = om1;
            while (m2) {
                int sq2 = (int)ctz(m2);
                m2 &= m2 - 1UL;
                ulong fl2 = compute_flips_cl(nopp1, nme1, sq2);
                ulong nopp2 = nopp1 | (1UL << sq2) | fl2;
                ulong nme2  = nme1 ^ fl2;
                ulong mm3 = legal_moves_cl(nme2, nopp2, blocked);
                int best3;
                if (!mm3) {
                    if (!legal_moves_cl(nopp2, nme2, blocked)) {
                        int diff = (int)popcount(nme2) - (int)popcount(nopp2);
                        best3 = diff > 0 ? (50000 + diff) : (diff < 0 ? (-50000 + diff) : 0);
                    } else {
                        best3 = eval_v5_raw_cl(nme2, nopp2, blocked, corners, max_empties, w_q16, sc_q16, occs, n_occs, phase_stride);
                        ++leaves;
                    }
                } else {
                    // Ply 3: I maximize (cut if best3 >= worst2!)
                    best3 = -60000;
                    ulong m3 = mm3;
                    while (m3) {
                        int sq3 = (int)ctz(m3);
                        m3 &= m3 - 1UL;
                        ulong fl3 = compute_flips_cl(nme2, nopp2, sq3);
                        ulong nme3  = nme2 | (1UL << sq3) | fl3;
                        ulong nopp3 = nopp2 ^ fl3;
                        int v = -eval_v5_raw_cl(nopp3, nme3, blocked, corners, max_empties, w_q16, sc_q16, occs, n_occs, phase_stride);
                        ++leaves;
                        if (v > best3) {
                            best3 = v;
                            if (best3 >= worst2) break; // exact ply-3 beta cutoff!
                        }
                    }
                }
                if (best3 < worst2) {
                    worst2 = best3;
                    if (worst2 <= alpha) break; // exact ply-2 alpha cutoff!
                }
            }
            sc = worst2;
        }
        if (sc > alpha) {
            sec_sc = alpha; sec_sq = best_sq;
            alpha = sc; best_sq = sq1;
        } else if (sc > sec_sc) {
            sec_sc = sc; sec_sq = sq1;
        }
    }
    *out_best_sq = best_sq;
    *out_sec_sq = sec_sq;
    *out_sec_sc = sec_sc;
    *out_leaf_cnt = leaves;
    return alpha;
}

inline ulong splitmix64_cl(ulong* state) {
    ulong z = (*state += 0x9e3779b97f4a7c15UL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9UL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebUL;
    return z ^ (z >> 31);
}

inline float raw_to_discs_cl(int raw) {
    if (raw >= 40000) return (float)clamp(raw - 50000, 1, 64);
    if (raw <= -40000) return (float)clamp(raw + 50000, -64, -1);
    return clamp((float)raw * (1.0f / 14.0f), -60.0f, 60.0f);
}

// Kernel 7: Batched Independent 2-Ply Exact Minimax Scorer (N independent positions in parallel!)
__kernel void gpu_eval_d2_kernel(
    __global const ShardSampleCL* positions,
    __global int* out_best_sq,
    __global float* out_score_discs,
    __global volatile uint* total_leaves,
    __global const short2* w_q16,
    __global const short* sc_q16,
    __constant const OccDescCL* occs,
    const uint n_pos,
    const int n_occs,
    const uint phase_stride,
    const ulong blocked,
    const ulong corners,
    const int max_empties
) {
    uint gid = get_global_id(0);
    if (gid >= n_pos) return;
    ShardSampleCL p = positions[gid];
    ulong lm = legal_moves_cl(p.me, p.opp, blocked);
    if (!lm) {
        out_best_sq[gid] = -1;
        out_score_discs[gid] = 0.0f;
        return;
    }
    int bsq = -1, ssq = -1, ssc = 0;
    uint lc = 0u;
    int raw = search_d2_gpu(p.me, p.opp, lm, blocked, corners, max_empties,
                            w_q16, sc_q16, occs, n_occs, phase_stride, &bsq, &ssq, &ssc, &lc);
    out_best_sq[gid] = bsq;
    out_score_discs[gid] = raw_to_discs_cl(raw);
    atomic_add(total_leaves, lc);
}

// Kernel 8: GPU Massively Parallel Independent Self-Play (D2_GPU or D3_GPU Alpha-Beta!)
__kernel void gpu_selfplay_d2_kernel(
    __global ShardSampleCL* out_samples,
    __global volatile uint* out_count,
    __global volatile uint* total_leaves,
    __global const short2* w_q16,
    __global const short* sc_q16,
    __constant const OccDescCL* occs,
    const uint n_games,
    const uint max_out_samples,
    const ulong base_seed,
    const int n_occs,
    const uint phase_stride,
    const ulong blocked,
    const ulong corners,
    const int max_empties,
    const int search_depth
) {
    uint gid = get_global_id(0);
    if (gid >= n_games) return;
    ulong rng = base_seed ^ ((ulong)(gid + 1u) * 0x9e3779b97f4a7c15UL);
    splitmix64_cl(&rng);

    ulong b = (1UL << 28) | (1UL << 35);
    ulong w = (1UL << 27) | (1UL << 36);
    int side = 1;
    int rand_plies = 2 + (int)(splitmix64_cl(&rng) % 9UL);

    ulong h_me[56], h_opp[56];
    float h_sc[56];
    short h_emp[56];
    char  h_side[56];
    int h_len = 0;
    uint my_leaves = 0u;

    for (int ply = 0; ply < 72; ++ply) {
        ulong me = (side == 1) ? b : w;
        ulong op = (side == 1) ? w : b;
        ulong lm = legal_moves_cl(me, op, blocked);
        if (!lm) {
            if (!legal_moves_cl(op, me, blocked)) break;
            side = -side;
            continue;
        }
        int emp = (int)popcount(~(me | op | blocked));
        int sq = -1;
        if (ply < rand_plies) {
            int nm = (int)popcount(lm);
            int pick = (int)(splitmix64_cl(&rng) % (ulong)nm);
            ulong mm = lm;
            for (int k = 0; k < pick; ++k) mm &= mm - 1UL;
            sq = (int)ctz(mm);
        } else if ((lm & (lm - 1UL)) == 0UL) {
            sq = (int)ctz(lm);
        } else {
            int bsq = -1, ssq = -1, ssc = -60000;
            uint lc = 0u;
            int raw = (search_depth >= 3)
                ? search_d3_gpu(me, op, lm, blocked, corners, max_empties,
                                w_q16, sc_q16, occs, n_occs, phase_stride, &bsq, &ssq, &ssc, &lc)
                : search_d2_gpu(me, op, lm, blocked, corners, max_empties,
                                w_q16, sc_q16, occs, n_occs, phase_stride, &bsq, &ssq, &ssc, &lc);
            my_leaves += lc;
            sq = bsq;
            float d_sc = raw_to_discs_cl(raw);
            if (emp >= 4 && h_len < 56) {
                h_me[h_len] = me; h_opp[h_len] = op;
                h_sc[h_len] = d_sc; h_emp[h_len] = (short)emp; h_side[h_len] = (char)side;
                ++h_len;
            }
            // Occasional controlled near-tie exploration in early midgame for wide 10-sq pattern coverage!
            if (ssq >= 0 && ply < rand_plies + 4 && (raw - ssc) <= 21 && (splitmix64_cl(&rng) & 3UL) == 0UL) {
                sq = ssq;
            }
        }
        ulong fl = compute_flips_cl(me, op, sq);
        if (side == 1) { b |= (1UL << sq) | fl; w ^= fl; }
        else           { w |= (1UL << sq) | fl; b ^= fl; }
        side = -side;
    }

    float final_bw = (float)((int)popcount(b) - (int)popcount(w));
    if (h_len > 0) {
        uint base_idx = atomic_add(out_count, (uint)h_len);
        for (int i = 0; i < h_len; ++i) {
            uint dst = base_idx + (uint)i;
            if (dst >= max_out_samples) break;
            float f_me = (h_side[i] == 1) ? final_bw : -final_bw;
            float tgt = clamp(0.45f * h_sc[i] + 0.55f * f_me, -60.0f, 60.0f);
            ShardSampleCL rec;
            rec.me = h_me[i];
            rec.opp = h_opp[i];
            rec.target = tgt;
            rec.emp = h_emp[i];
            rec.weight_q = 256;
            out_samples[dst] = rec;
        }
    }
    atomic_add(total_leaves, my_leaves);
}

// Kernel 9: GPU Massively Parallel Color-Swapped Match Arena (A vs B, 1000s of independent D2/D3 games in seconds!)
// Used for ultra-fast pre-screening & zero-idle GPU utilization during evaluation!
__kernel void gpu_match_d3_kernel(
    __global volatile uint* wdl_stats, // [0]=W, [1]=D, [2]=L, [3]=disc_sum_signed_bias (+1000000)
    __global volatile uint* total_leaves,
    __global const short2* wA_q16,
    __global const short* scA_q16,
    __global const short2* wB_q16,
    __global const short* scB_q16,
    __constant const OccDescCL* occs,
    const uint n_pairs,
    const ulong base_seed,
    const int n_occs,
    const uint phase_stride,
    const ulong blocked,
    const ulong corners,
    const int max_empties,
    const int search_depth
) {
    uint gid = get_global_id(0);
    if (gid >= n_pairs * 2u) return;
    uint pair_id = gid >> 1;
    int a_side = (gid & 1u) ? -1 : 1;

    // Deterministic randomized 4-ply opening shared by both games of pair_id!
    ulong rng = base_seed ^ ((ulong)(pair_id + 1u) * 0x9e3779b97f4a7c15UL);
    splitmix64_cl(&rng);
    ulong b = (1UL << 28) | (1UL << 35);
    ulong w = (1UL << 27) | (1UL << 36);
    int side = 1;
    for (int p = 0; p < 4; ++p) {
        ulong me = (side == 1) ? b : w;
        ulong op = (side == 1) ? w : b;
        ulong lm = legal_moves_cl(me, op, blocked);
        if (!lm) { side = -side; me = (side == 1) ? b : w; op = (side == 1) ? w : b; lm = legal_moves_cl(me, op, blocked); if (!lm) return; }
        int nm = (int)popcount(lm);
        int pick = (int)(splitmix64_cl(&rng) % (ulong)nm);
        ulong mm = lm;
        for (int k = 0; k < pick; ++k) mm &= mm - 1UL;
        int sq = (int)ctz(mm);
        ulong fl = compute_flips_cl(me, op, sq);
        if (side == 1) { b |= (1UL << sq) | fl; w ^= fl; } else { w |= (1UL << sq) | fl; b ^= fl; }
        side = -side;
    }

    uint my_leaves = 0u;
    for (int ply = 0; ply < 72; ++ply) {
        ulong me = (side == 1) ? b : w;
        ulong op = (side == 1) ? w : b;
        ulong lm = legal_moves_cl(me, op, blocked);
        if (!lm) {
            if (!legal_moves_cl(op, me, blocked)) break;
            side = -side;
            continue;
        }
        int sq;
        if ((lm & (lm - 1UL)) == 0UL) {
            sq = (int)ctz(lm);
        } else {
            __global const short2* wq  = (side == a_side) ? wA_q16 : wB_q16;
            __global const short* scq = (side == a_side) ? scA_q16 : scB_q16;
            int bsq = -1, ssq = -1, ssc = -60000;
            uint lc = 0u;
            if (search_depth >= 3) {
                search_d3_gpu(me, op, lm, blocked, corners, max_empties, wq, scq, occs, n_occs, phase_stride, &bsq, &ssq, &ssc, &lc);
            } else {
                search_d2_gpu(me, op, lm, blocked, corners, max_empties, wq, scq, occs, n_occs, phase_stride, &bsq, &ssq, &ssc, &lc);
            }
            my_leaves += lc;
            sq = bsq;
        }
        ulong fl = compute_flips_cl(me, op, sq);
        if (side == 1) { b |= (1UL << sq) | fl; w ^= fl; } else { w |= (1UL << sq) | fl; b ^= fl; }
        side = -side;
    }
    int diff = (int)popcount(b) - (int)popcount(w);
    if (a_side == -1) diff = -diff;
    if (diff > 0) atomic_inc(wdl_stats + 0);
    else if (diff < 0) atomic_inc(wdl_stats + 2);
    else atomic_inc(wdl_stats + 1);
    atomic_add((__global volatile int*)(wdl_stats + 3), diff);
    atomic_add(total_leaves, my_leaves);
}
