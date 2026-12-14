#ifndef FASTLIGHT_NEURAL_NIRC_KERNELS_CUH
#define FASTLIGHT_NEURAL_NIRC_KERNELS_CUH

#include <cuda_fp16.h>
#ifdef __CUDACC__
#include <mma.h>
#endif

#ifndef FL_DEVICE
#ifdef __CUDACC__
#define FL_DEVICE __device__ __forceinline__
#define FL_HD __host__ __device__ __forceinline__
#else
#define FL_DEVICE inline
#define FL_HD inline
#endif
#endif

#ifndef FL_PI
#define FL_PI 3.14159265358979323846f
#endif

// Pinned M2/M3 NIRC hyperparameters
#define FL_NIRC_LEVELS 8
#define FL_NIRC_FEATURES 2
#define FL_NIRC_TABLE_SIZE 65536
#define FL_NIRC_TABLE_MASK 65535u
#define FL_NIRC_MIN_RES 16
#define FL_NIRC_MAX_RES 2048
#define FL_NIRC_IN_DIM 32
#define FL_NIRC_HIDDEN_DIM 64
#define FL_NIRC_OUT_DIM 64
#define FL_NIRC_NUM_CELLS 16

struct FLNircCell {
    half r, g, b, logit;
};

struct FLNircBounds {
    float min_x, min_y, min_z, inv_x;
    float inv_y, inv_z, pad0, pad1;
};

FL_HD float fl_nirc_clampf(float x, float lo, float hi) {
    return fminf(fmaxf(x, lo), hi);
}

FL_HD float fl_nirc_log1p_signed(float x) {
    return copysignf(log1pf(fabsf(x)), x);
}

FL_HD float fl_nirc_expm1_signed(float x) {
    float ax = fl_nirc_clampf(fabsf(x), 0.0f, 10.5f);
    return copysignf(expm1f(ax), x);
}

FL_HD float3 fl_nirc_cell_to_linear(FLNircCell c) {
    float rx = fl_nirc_expm1_signed(__half2float(c.r));
    float gx = fl_nirc_expm1_signed(__half2float(c.g));
    float bx = fl_nirc_expm1_signed(__half2float(c.b));
    return make_float3(fmaxf(rx, 0.0f), fmaxf(gx, 0.0f), fmaxf(bx, 0.0f));
}

FL_DEVICE unsigned int fl_nirc_hash3(unsigned int x, unsigned int y, unsigned int z) {
    return ((x * 1u) ^ (y * 2654435761u) ^ (z * 805459861u)) & FL_NIRC_TABLE_MASK;
}

FL_DEVICE int fl_nirc_dir_to_cell(float3 d, float3 T, float3 B, float3 N) {
    float cos_t = fl_nirc_clampf(d.x * N.x + d.y * N.y + d.z * N.z, 0.0f, 1.0f);
    float u = fl_nirc_clampf(cos_t * cos_t, 0.0f, 0.999999f);
    float dx = d.x * T.x + d.y * T.y + d.z * T.z;
    float dy = d.x * B.x + d.y * B.y + d.z * B.z;
    float phi = atan2f(dy, dx);
    if (phi < 0.0f) phi += 2.0f * FL_PI;
    float v = fl_nirc_clampf(phi * (1.0f / (2.0f * FL_PI)), 0.0f, 0.999999f);
    int bu = min((int)(u * 4.0f), 3);
    int bv = min((int)(v * 4.0f), 3);
    return (bu << 2) | bv;
}

FL_DEVICE float3 fl_nirc_cell_to_dir(int b, float3 T, float3 B, float3 N) {
    int bu = b >> 2;
    int bv = b & 3;
    float u = ((float)bu + 0.5f) * 0.25f;
    float v = ((float)bv + 0.5f) * 0.25f;
    float cos_t = sqrtf(fl_nirc_clampf(u, 0.0f, 1.0f));
    float sin_t = sqrtf(fmaxf(0.0f, 1.0f - u));
    float phi = 2.0f * FL_PI * v;
    float lx = sin_t * cosf(phi);
    float ly = sin_t * sinf(phi);
    float3 d = make_float3(
        T.x * lx + B.x * ly + N.x * cos_t,
        T.y * lx + B.y * ly + N.y * cos_t,
        T.z * lx + B.z * ly + N.z * cos_t
    );
    float len2 = d.x * d.x + d.y * d.y + d.z * d.z;
    float inv = (len2 > 1e-24f) ? rsqrtf(len2) : 1.0f;
    return make_float3(d.x * inv, d.y * inv, d.z * inv);
}

FL_DEVICE void fl_nirc_encode_hash_range(
    float px, float py, float pz,
    int l_start, int l_end,
    const half* __restrict__ hash_table, // [8, 65536, 2]
    half* __restrict__ out_feat_base     // writes at [l * 2 + 0..1]
) {
    for (int l = l_start; l < l_end; ++l) {
        unsigned int res = (unsigned int)(FL_NIRC_MIN_RES << l);
        float scale = (float)(res - 1u);
        float gx = px * scale;
        float gy = py * scale;
        float gz = pz * scale;

        unsigned int ix0 = min((unsigned int)floorf(gx), res - 2u);
        unsigned int iy0 = min((unsigned int)floorf(gy), res - 2u);
        unsigned int iz0 = min((unsigned int)floorf(gz), res - 2u);
        unsigned int ix1 = ix0 + 1u;
        unsigned int iy1 = iy0 + 1u;
        unsigned int iz1 = iz0 + 1u;

        float fx = gx - (float)ix0;
        float fy = gy - (float)iy0;
        float fz = gz - (float)iz0;

        float wx0 = 1.0f - fx, wx1 = fx;
        float wy0 = 1.0f - fy, wy1 = fy;
        float wz0 = 1.0f - fz, wz1 = fz;

        const half2* lvl_tbl = (const half2*)(hash_table + ((size_t)l * FL_NIRC_TABLE_SIZE * FL_NIRC_FEATURES));

        float acc0 = 0.0f;
        float acc1 = 0.0f;

        #define FL_ACC_H2(cx, cy, cz, w) do { \
            unsigned int h_idx = fl_nirc_hash3((cx), (cy), (cz)); \
            half2 v = __ldg(lvl_tbl + h_idx); \
            float2 fv = __half22float2(v); \
            acc0 += (w) * fv.x; \
            acc1 += (w) * fv.y; \
        } while (0)

        FL_ACC_H2(ix0, iy0, iz0, wx0 * wy0 * wz0);
        FL_ACC_H2(ix1, iy0, iz0, wx1 * wy0 * wz0);
        FL_ACC_H2(ix0, iy1, iz0, wx0 * wy1 * wz0);
        FL_ACC_H2(ix1, iy1, iz0, wx1 * wy1 * wz0);
        FL_ACC_H2(ix0, iy0, iz1, wx0 * wy0 * wz1);
        FL_ACC_H2(ix1, iy0, iz1, wx1 * wy0 * wz1);
        FL_ACC_H2(ix0, iy1, iz1, wx0 * wy1 * wz1);
        FL_ACC_H2(ix1, iy1, iz1, wx1 * wy1 * wz1);

        #undef FL_ACC_H2

        out_feat_base[l * 2 + 0] = __float2half(acc0);
        out_feat_base[l * 2 + 1] = __float2half(acc1);
    }
}

FL_DEVICE void fl_nirc_encode_dir_geom(
    float3 wo,
    float3 ns,
    float roughness,
    half* __restrict__ out_feat // [32] (writes 16..31)
) {
    out_feat[16] = __float2half(0.28209479f);
    out_feat[17] = __float2half(0.48860251f * wo.y);
    out_feat[18] = __float2half(0.48860251f * wo.z);
    out_feat[19] = __float2half(0.48860251f * wo.x);
    out_feat[20] = __float2half(1.09254843f * wo.x * wo.y);
    out_feat[21] = __float2half(1.09254843f * wo.y * wo.z);
    out_feat[22] = __float2half(0.31539157f * (3.0f * wo.z * wo.z - 1.0f));
    out_feat[23] = __float2half(1.09254843f * wo.x * wo.z);
    out_feat[24] = __float2half(0.54627422f * (wo.x * wo.x - wo.y * wo.y));
    out_feat[25] = __float2half(ns.x);
    out_feat[26] = __float2half(ns.y);
    out_feat[27] = __float2half(ns.z);
    out_feat[28] = __float2half(roughness);
    out_feat[29] = __float2half(0.0f);
    out_feat[30] = __float2half(0.0f);
    out_feat[31] = __float2half(0.0f);
}

FL_DEVICE void fl_nirc_encode_point(
    float3 pos,
    float3 wo,
    float3 ns,
    float roughness,
    const FLNircBounds& bounds,
    const half* __restrict__ hash_table,
    half* __restrict__ out_feat
) {
    float px = fl_nirc_clampf((pos.x - bounds.min_x) * bounds.inv_x, 0.0f, 1.0f);
    float py = fl_nirc_clampf((pos.y - bounds.min_y) * bounds.inv_y, 0.0f, 1.0f);
    float pz = fl_nirc_clampf((pos.z - bounds.min_z) * bounds.inv_z, 0.0f, 1.0f);
    fl_nirc_encode_hash_range(px, py, pz, 0, FL_NIRC_LEVELS, hash_table, out_feat);
    fl_nirc_encode_dir_geom(wo, ns, roughness, out_feat);
}

#ifdef __CUDACC__

template <int K, bool RELU>
FL_DEVICE void fl_wmma_linear64_warp(
    const half* __restrict__ s_x,
    const half* __restrict__ w,
    half* __restrict__ s_y,
    int layout_mode
) {
    using namespace nvcuda;
    using A = wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major>;
    using B = wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major>;
    using C = wmma::fragment<wmma::accumulator, 16, 16, 16, half>;

    const int k_tiles = K >> 4;
    // Load the 16-row input tile once; every output column block reuses it.
    // s_x and s_y must not alias (callers ping-pong between two buffers).
    A a_frag[K / 16];
    #pragma unroll
    for (int k = 0; k < K; k += 16) {
        wmma::load_matrix_sync(a_frag[k >> 4], s_x + k, K);
    }
    #pragma unroll
    for (int j = 0; j < 64; j += 16) {
        C acc;
        wmma::fill_fragment(acc, __float2half(0.0f));
        #pragma unroll
        for (int k = 0; k < K; k += 16) {
            const A& a = a_frag[k >> 4];
            B b;
            if (layout_mode == 0) {
                wmma::load_matrix_sync(b, w + j * K + k, K);
            } else {
                const int tile_idx = (j >> 4) * k_tiles + (k >> 4);
                wmma::load_matrix_sync(b, w + tile_idx * 256, 16);
            }
            wmma::mma_sync(acc, a, b, acc);
        }
        if (RELU) {
            half z = __float2half(0.0f);
            #pragma unroll
            for (int i = 0; i < acc.num_elements; ++i) {
                acc.x[i] = __hmax(acc.x[i], z);
            }
        }
        wmma::store_matrix_sync(s_y + j, acc, 64, wmma::mem_row_major);
    }
    __syncwarp();
}

extern "C" __global__ void fl_nirc_wmma_mlp_kernel(
    int n_valid,
    const half* __restrict__ x_in,
    const half* __restrict__ w1,
    const half* __restrict__ w2,
    const half* __restrict__ w3,
    half* __restrict__ y_out,
    int layout_mode
) {
    // 4 warps/block = 128 threads; preload all 20 KB of weights into SMEM once per block!
    __shared__ __align__(32) half s_w1[64 * 32];
    __shared__ __align__(32) half s_w2[64 * 64];
    __shared__ __align__(32) half s_w3[64 * 64];
    __shared__ __align__(32) half smem[4][2048];

    // Cooperative uint4 (128-bit = 8 halfs) weight preload across 128 threads:
    // s_w1 = 256 uint4s (2/thread), s_w2 = 512 uint4s (4/thread), s_w3 = 512 uint4s (4/thread)
    const uint4* w1_u4 = (const uint4*)w1;
    const uint4* w2_u4 = (const uint4*)w2;
    const uint4* w3_u4 = (const uint4*)w3;
    uint4* sw1_u4 = (uint4*)s_w1;
    uint4* sw2_u4 = (uint4*)s_w2;
    uint4* sw3_u4 = (uint4*)s_w3;
    for (int i = threadIdx.x; i < 256; i += 128) sw1_u4[i] = w1_u4[i];
    for (int i = threadIdx.x; i < 512; i += 128) sw2_u4[i] = w2_u4[i];
    for (int i = threadIdx.x; i < 512; i += 128) sw3_u4[i] = w3_u4[i];
    __syncthreads();

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int base = (blockIdx.x * 4 + warp_id) * 16;
    if (base >= n_valid) return;

    half* buf_a = smem[warp_id];
    half* buf_b = buf_a + 1024;

    // Cooperative uint4 load (16 pixels x 32 halfs = 64 uint4s -> 2 uint4s per lane)
    int row = lane >> 2;         // 0..7
    int col_u4 = lane & 3;       // 0..3 (each uint4 = 8 halfs -> 32 halfs)
    #pragma unroll
    for (int r_step = 0; r_step < 16; r_step += 8) {
        int r = row + r_step;
        int pix = base + r;
        uint4* dst_u4 = (uint4*)(buf_a + r * 32) + col_u4;
        if (pix < n_valid) {
            *dst_u4 = *((const uint4*)(x_in + (size_t)pix * 32) + col_u4);
        } else {
            *dst_u4 = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncwarp();

    fl_wmma_linear64_warp<32, true>(buf_a, s_w1, buf_b, layout_mode);
    fl_wmma_linear64_warp<64, true>(buf_b, s_w2, buf_a, layout_mode);
    fl_wmma_linear64_warp<64, false>(buf_a, s_w3, buf_b, layout_mode);

    // Cooperative uint4 store (16 pixels x 64 halfs = 128 uint4s -> 4 uint4s per lane)
    int orow = lane >> 3;        // 0..3
    int ocol_u4 = lane & 7;      // 0..7 (8 uint4s = 64 halfs)
    #pragma unroll
    for (int r_step = 0; r_step < 16; r_step += 4) {
        int r = orow + r_step;
        int out_pix = base + r;
        if (out_pix < n_valid) {
            const uint4* src_u4 = (const uint4*)(buf_b + r * 64) + ocol_u4;
            uint4* dst_u4 = (uint4*)(y_out + (size_t)out_pix * 64) + ocol_u4;
            *dst_u4 = *src_u4;
        }
    }
}

extern "C" __global__ void fl_nirc_encode_kernel(
    int n_valid,
    const float* __restrict__ pos_xyz,
    int pos_stride_floats,
    const float* __restrict__ wo_xyz,
    int wo_stride_floats,
    const float* __restrict__ ns_rough,
    FLNircBounds bounds,
    const half* __restrict__ hash_table,
    half* __restrict__ out_feat
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pad = (n_valid + 15) & ~15;
    if (i >= n_pad) return;
    half* dst = out_feat + (size_t)i * 32;
    if (i >= n_valid) {
        #pragma unroll
        for (int k = 0; k < 32; ++k) dst[k] = __float2half(0.0f);
        return;
    }
    const float* p = pos_xyz + (size_t)i * pos_stride_floats;
    const float* w = wo_xyz + (size_t)i * wo_stride_floats;
    const float* nr = ns_rough + (size_t)i * 4;
    fl_nirc_encode_point(
        make_float3(p[0], p[1], p[2]),
        make_float3(w[0], w[1], w[2]),
        make_float3(nr[0], nr[1], nr[2]),
        nr[3],
        bounds,
        hash_table,
        dst
    );
}

// Fast FP32 encode + backward kernels for PyTorch online training (< 0.3 ms/frame)
extern "C" __global__ void fl_nirc_encode_fwd_f32_kernel(
    int n_valid,
    const float* __restrict__ pos_xyz,
    const float* __restrict__ wo_xyz,
    const float* __restrict__ ns_xyz,
    const float* __restrict__ roughness,
    FLNircBounds bounds,
    const float* __restrict__ hash_table_f32, // [8, 65536, 2]
    float* __restrict__ out_feat_f32          // [n_valid, 32]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_valid) return;
    float* dst = out_feat_f32 + (size_t)i * 32;
    float px = fl_nirc_clampf((pos_xyz[i * 3 + 0] - bounds.min_x) * bounds.inv_x, 0.0f, 1.0f);
    float py = fl_nirc_clampf((pos_xyz[i * 3 + 1] - bounds.min_y) * bounds.inv_y, 0.0f, 1.0f);
    float pz = fl_nirc_clampf((pos_xyz[i * 3 + 2] - bounds.min_z) * bounds.inv_z, 0.0f, 1.0f);

    for (int l = 0; l < FL_NIRC_LEVELS; ++l) {
        unsigned int res = (unsigned int)(FL_NIRC_MIN_RES << l);
        float scale = (float)(res - 1u);
        float gx = px * scale, gy = py * scale, gz = pz * scale;
        unsigned int ix0 = min((unsigned int)floorf(gx), res - 2u);
        unsigned int iy0 = min((unsigned int)floorf(gy), res - 2u);
        unsigned int iz0 = min((unsigned int)floorf(gz), res - 2u);
        unsigned int ix1 = ix0 + 1u, iy1 = iy0 + 1u, iz1 = iz0 + 1u;
        float fx = gx - (float)ix0, fy = gy - (float)iy0, fz = gz - (float)iz0;
        float wx0 = 1.0f - fx, wx1 = fx, wy0 = 1.0f - fy, wy1 = fy, wz0 = 1.0f - fz, wz1 = fz;
        const float2* tbl = (const float2*)(hash_table_f32 + ((size_t)l * FL_NIRC_TABLE_SIZE * 2));
        float a0 = 0.0f, a1 = 0.0f;
        #define FL_ACC_F2(cx, cy, cz, w) do { \
            float2 v = __ldg(tbl + fl_nirc_hash3((cx), (cy), (cz))); \
            a0 += (w) * v.x; a1 += (w) * v.y; \
        } while (0)
        FL_ACC_F2(ix0, iy0, iz0, wx0 * wy0 * wz0);
        FL_ACC_F2(ix1, iy0, iz0, wx1 * wy0 * wz0);
        FL_ACC_F2(ix0, iy1, iz0, wx0 * wy1 * wz0);
        FL_ACC_F2(ix1, iy1, iz0, wx1 * wy1 * wz0);
        FL_ACC_F2(ix0, iy0, iz1, wx0 * wy0 * wz1);
        FL_ACC_F2(ix1, iy0, iz1, wx1 * wy0 * wz1);
        FL_ACC_F2(ix0, iy1, iz1, wx0 * wy1 * wz1);
        FL_ACC_F2(ix1, iy1, iz1, wx1 * wy1 * wz1);
        #undef FL_ACC_F2
        dst[l * 2 + 0] = a0;
        dst[l * 2 + 1] = a1;
    }
    float wx = wo_xyz[i * 3 + 0], wy = wo_xyz[i * 3 + 1], wz = wo_xyz[i * 3 + 2];
    dst[16] = 0.28209479f;
    dst[17] = 0.48860251f * wy;
    dst[18] = 0.48860251f * wz;
    dst[19] = 0.48860251f * wx;
    dst[20] = 1.09254843f * wx * wy;
    dst[21] = 1.09254843f * wy * wz;
    dst[22] = 0.31539157f * (3.0f * wz * wz - 1.0f);
    dst[23] = 1.09254843f * wx * wz;
    dst[24] = 0.54627422f * (wx * wx - wy * wy);
    dst[25] = ns_xyz[i * 3 + 0];
    dst[26] = ns_xyz[i * 3 + 1];
    dst[27] = ns_xyz[i * 3 + 2];
    dst[28] = roughness[i];
    dst[29] = 0.0f; dst[30] = 0.0f; dst[31] = 0.0f;
}

extern "C" __global__ void fl_nirc_encode_bwd_f32_kernel(
    int n_valid,
    const float* __restrict__ pos_xyz,
    FLNircBounds bounds,
    const float* __restrict__ grad_out_f32,    // [n_valid, 32]
    float* __restrict__ grad_hash_table_f32   // [8, 65536, 2]
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n_valid) return;
    const float* g = grad_out_f32 + (size_t)i * 32;
    float px = fl_nirc_clampf((pos_xyz[i * 3 + 0] - bounds.min_x) * bounds.inv_x, 0.0f, 1.0f);
    float py = fl_nirc_clampf((pos_xyz[i * 3 + 1] - bounds.min_y) * bounds.inv_y, 0.0f, 1.0f);
    float pz = fl_nirc_clampf((pos_xyz[i * 3 + 2] - bounds.min_z) * bounds.inv_z, 0.0f, 1.0f);

    for (int l = 0; l < FL_NIRC_LEVELS; ++l) {
        float g0 = g[l * 2 + 0], g1 = g[l * 2 + 1];
        if (g0 == 0.0f && g1 == 0.0f) continue;
        unsigned int res = (unsigned int)(FL_NIRC_MIN_RES << l);
        float scale = (float)(res - 1u);
        float gx = px * scale, gy = py * scale, gz = pz * scale;
        unsigned int ix0 = min((unsigned int)floorf(gx), res - 2u);
        unsigned int iy0 = min((unsigned int)floorf(gy), res - 2u);
        unsigned int iz0 = min((unsigned int)floorf(gz), res - 2u);
        unsigned int ix1 = ix0 + 1u, iy1 = iy0 + 1u, iz1 = iz0 + 1u;
        float fx = gx - (float)ix0, fy = gy - (float)iy0, fz = gz - (float)iz0;
        float wx0 = 1.0f - fx, wx1 = fx, wy0 = 1.0f - fy, wy1 = fy, wz0 = 1.0f - fz, wz1 = fz;
        float* g_tbl = grad_hash_table_f32 + ((size_t)l * FL_NIRC_TABLE_SIZE * 2);
        #define FL_BWD_F2(cx, cy, cz, w) do { \
            unsigned int idx = fl_nirc_hash3((cx), (cy), (cz)) * 2u; \
            atomicAdd(&g_tbl[idx + 0], (w) * g0); \
            atomicAdd(&g_tbl[idx + 1], (w) * g1); \
        } while (0)
        FL_BWD_F2(ix0, iy0, iz0, wx0 * wy0 * wz0);
        FL_BWD_F2(ix1, iy0, iz0, wx1 * wy0 * wz0);
        FL_BWD_F2(ix0, iy1, iz0, wx0 * wy1 * wz0);
        FL_BWD_F2(ix1, iy1, iz0, wx1 * wy1 * wz0);
        FL_BWD_F2(ix0, iy0, iz1, wx0 * wy0 * wz1);
        FL_BWD_F2(ix1, iy0, iz1, wx1 * wy0 * wz1);
        FL_BWD_F2(ix0, iy1, iz1, wx0 * wy1 * wz1);
        FL_BWD_F2(ix1, iy1, iz1, wx1 * wy1 * wz1);
        #undef FL_BWD_F2
    }
}

// Warp-parallel Fused Encode + WMMA MLP kernel (all 32 warp lanes active!)
// Lanes 0..15 encode levels 0..3 for their pixel; lanes 16..31 encode levels 4..7 + SH/geom!
#define FL_NIRC_INFER_WEIGHT_BYTES ((64 * 32 + 64 * 64 + 64 * 64) * 2)
#define FL_NIRC_INFER_WARP_BYTES (2048 * 2)

// Fused hash-grid encode + 3-layer WMMA MLP over 16-pixel tiles. After the last
// layer each warp holds its tile's 16 x 64 half outputs (16 cells x RGBA per
// pixel) in shared memory and hands them to `epilogue(rows, base, lane, n_valid)`,
// which every lane of the warp must call (it may use warp shuffles).
template <typename Epilogue>
__device__ __forceinline__ void fl_nirc_fused_infer_tiles(
    int n_valid,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ snorm_rough,
    const float4* __restrict__ wo_or_null,
    float3 cam_pos,
    int use_cam_wo,
    FLNircBounds bounds,
    const half* __restrict__ hash_table,
    const half* __restrict__ w1,
    const half* __restrict__ w2,
    const half* __restrict__ w3,
    int layout_mode,
    const Epilogue& epilogue
) {
    // Dynamic shared memory: FL_NIRC_INFER_WEIGHT_BYTES of weights shared by every
    // warp in the block, then FL_NIRC_INFER_WARP_BYTES of activations per warp.
    // Warps walk 16-pixel tiles grid-stride, so weights load once per block and
    // many warps per SM can hide the latency of the hash-table gathers.
    extern __shared__ __align__(32) half fl_nirc_infer_smem[];
    half* s_w1 = fl_nirc_infer_smem;
    half* s_w2 = s_w1 + 64 * 32;
    half* s_w3 = s_w2 + 64 * 64;

    const uint4* w1_u4 = (const uint4*)w1;
    const uint4* w2_u4 = (const uint4*)w2;
    const uint4* w3_u4 = (const uint4*)w3;
    uint4* sw1_u4 = (uint4*)s_w1;
    uint4* sw2_u4 = (uint4*)s_w2;
    uint4* sw3_u4 = (uint4*)s_w3;
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sw1_u4[i] = w1_u4[i];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sw2_u4[i] = w2_u4[i];
    for (int i = threadIdx.x; i < 512; i += blockDim.x) sw3_u4[i] = w3_u4[i];
    __syncthreads();

    const int warp_id = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps_per_block = blockDim.x >> 5;
    half* buf_a = s_w3 + 64 * 64 + warp_id * 2048;
    half* buf_b = buf_a + 1024;
    const int n_tiles = (n_valid + 15) >> 4;

    for (int tile = blockIdx.x * warps_per_block + warp_id; tile < n_tiles; tile += gridDim.x * warps_per_block) {
        const int base = tile * 16;
        int local_pix = lane & 15;
        int half_group = lane >> 4;
        int pix = base + local_pix;
        half* dst = buf_a + local_pix * 32;

        bool valid = (pix < n_valid);
        float4 pd = valid ? __ldg(pos_depth + pix) : make_float4(0.0f, 0.0f, 0.0f, -1.0f);
        if (valid && pd.w > 0.0f && pd.w < 1e5f) {
            float px = fl_nirc_clampf((pd.x - bounds.min_x) * bounds.inv_x, 0.0f, 1.0f);
            float py = fl_nirc_clampf((pd.y - bounds.min_y) * bounds.inv_y, 0.0f, 1.0f);
            float pz = fl_nirc_clampf((pd.z - bounds.min_z) * bounds.inv_z, 0.0f, 1.0f);
            if (half_group == 0) {
                fl_nirc_encode_hash_range(px, py, pz, 0, 4, hash_table, dst);
            } else {
                fl_nirc_encode_hash_range(px, py, pz, 4, 8, hash_table, dst);
                float4 nr = __ldg(snorm_rough + pix);
                float3 wo;
                if (use_cam_wo) {
                    float3 d = make_float3(cam_pos.x - pd.x, cam_pos.y - pd.y, cam_pos.z - pd.z);
                    float l2 = d.x * d.x + d.y * d.y + d.z * d.z;
                    float inv = (l2 > 1e-24f) ? rsqrtf(l2) : 1.0f;
                    wo = make_float3(d.x * inv, d.y * inv, d.z * inv);
                } else {
                    float4 w4 = __ldg(wo_or_null + pix);
                    wo = make_float3(w4.x, w4.y, w4.z);
                }
                fl_nirc_encode_dir_geom(wo, make_float3(nr.x, nr.y, nr.z), nr.w, dst);
            }
        } else {
            int c_start = half_group * 16;
            #pragma unroll
            for (int k = 0; k < 16; ++k) dst[c_start + k] = __float2half(0.0f);
        }
        __syncwarp();

        fl_wmma_linear64_warp<32, true>(buf_a, s_w1, buf_b, layout_mode);
        fl_wmma_linear64_warp<64, true>(buf_b, s_w2, buf_a, layout_mode);
        fl_wmma_linear64_warp<64, false>(buf_a, s_w3, buf_b, layout_mode);

        epilogue(buf_b, base, lane, n_valid);
        __syncwarp();  // Every lane has read buf_b before the next tile reuses it.
    }
}

// Epilogue that stores the raw 64 half outputs per pixel.
struct FLNircStoreCells {
    half* __restrict__ out_cells;

    __device__ __forceinline__ void operator()(const half* rows, int base, int lane, int n_valid) const {
        // Vectorized uint4 store (4 stores/lane instead of 32 scalar half stores)
        int orow = lane >> 3;
        int ocol_u4 = lane & 7;
        #pragma unroll
        for (int r_step = 0; r_step < 16; r_step += 4) {
            int r = orow + r_step;
            int out_pix = base + r;
            if (out_pix < n_valid) {
                const uint4* src_u4 = (const uint4*)(rows + r * 64) + ocol_u4;
                uint4* dst_u4 = (uint4*)(out_cells + (size_t)out_pix * 64) + ocol_u4;
                *dst_u4 = *src_u4;
            }
        }
    }
};

extern "C" __global__ void fl_nirc_fused_infer_kernel(
    int n_valid,
    const float4* __restrict__ pos_depth,
    const float4* __restrict__ snorm_rough,
    const float4* __restrict__ wo_or_null,
    float3 cam_pos,
    int use_cam_wo,
    const float* __restrict__ hit_mask_or_null,
    FLNircBounds bounds,
    const half* __restrict__ hash_table,
    const half* __restrict__ w1,
    const half* __restrict__ w2,
    const half* __restrict__ w3,
    half* __restrict__ out_cells,
    int layout_mode
) {
    fl_nirc_fused_infer_tiles(
        n_valid, pos_depth, snorm_rough, wo_or_null, cam_pos, use_cam_wo, bounds,
        hash_table, w1, w2, w3, layout_mode, FLNircStoreCells{out_cells});
}


#endif // __CUDACC__
#endif // FASTLIGHT_NEURAL_NIRC_KERNELS_CUH
