#ifndef FASTLIGHT_RT_BVH_KERNELS_CUH
#define FASTLIGHT_RT_BVH_KERNELS_CUH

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

#ifndef FL_MATH_HELPERS_DEFINED
#define FL_MATH_HELPERS_DEFINED
#endif

struct FLBVHNode {
    float bmin_x, bmin_y, bmin_z;
    int left_or_start;
    float bmax_x, bmax_y, bmax_z;
    int right_or_neg_child; // > 0 => leaf (tri_id = left_or_start, count = right_or_neg_child); <= 0 => internal (left = left_or_start, right = -right_or_neg_child)
};

struct FLTexInfo {
    int offset_texels;
    int width;
    int height;
    int pad;
};

struct FLCamera {
    float pos_x, pos_y, pos_z, fov_y_rad;
    float fwd_x, fwd_y, fwd_z, aspect;
    float rgt_x, rgt_y, rgt_z, exposure;
    float up_x, up_y, up_z, near_z;
    int width, height;
    float far_z, pad;
};

struct FLHit {
    float t, u, v;
    int tri_id;
    float geom_nx, geom_ny, geom_nz;
    int hit;
};

struct FLRNG {
    unsigned long long state;
    FL_DEVICE FLRNG(unsigned long long seed, unsigned long long id) {
        state = seed ^ (id * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
        if (state == 0ULL) state = 0x9E3779B97F4A7C15ULL;
    }
    FL_DEVICE float next_f() {
        unsigned long long z = (state += 0x9E3779B97F4A7C15ULL);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z = z ^ (z >> 31);
        return ((float)(z >> 40) + 0.5f) * (1.0f / 16777216.0f);
    }
};

FL_HD float3 fl_cross3(float3 a, float3 b) {
    return make_float3(
        a.y * b.z - a.z * b.y,
        a.z * b.x - a.x * b.z,
        a.x * b.y - a.y * b.x
    );
}

FL_HD float fl_len3(float3 a) {
    return sqrtf(a.x * a.x + a.y * a.y + a.z * a.z);
}

FL_HD float3 fl_safe_norm3(float3 a) {
    float d2 = a.x * a.x + a.y * a.y + a.z * a.z;
    if (d2 <= 1e-24f) return make_float3(0.0f, 0.0f, 1.0f);
    float inv = rsqrtf(d2);
    return make_float3(a.x * inv, a.y * inv, a.z * inv);
}

FL_HD void fl_onb(float3 n, float3& t, float3& b) {
    float sign = (n.z >= 0.0f) ? 1.0f : -1.0f;
    float a = -1.0f / (sign + n.z);
    float b_xy = n.x * n.y * a;
    t = make_float3(1.0f + sign * n.x * n.x * a, sign * b_xy, -sign * n.x);
    b = make_float3(b_xy, sign + n.y * n.y * a, -n.y);
}

FL_DEVICE unsigned int fl_expand_bits_10(unsigned int v) {
    v = (v * 0x00010001u) & 0xFF0000FFu;
    v = (v * 0x00000101u) & 0x0F00F00Fu;
    v = (v * 0x00000011u) & 0xC30C30C3u;
    v = (v * 0x00000005u) & 0x49249249u;
    return v;
}

FL_DEVICE unsigned int fl_morton30(float x, float y, float z) {
    float cx = fminf(fmaxf(x * 1024.0f, 0.0f), 1023.0f);
    float cy = fminf(fmaxf(y * 1024.0f, 0.0f), 1023.0f);
    float cz = fminf(fmaxf(z * 1024.0f, 0.0f), 1023.0f);
    unsigned int xx = fl_expand_bits_10((unsigned int)cx);
    unsigned int yy = fl_expand_bits_10((unsigned int)cy);
    unsigned int zz = fl_expand_bits_10((unsigned int)cz);
    return (xx << 2) | (yy << 1) | zz;
}

#ifdef __CUDACC__

extern "C" __global__ void fl_lbvh_mortons_kernel(
    int num_tris,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    float min_x, float min_y, float min_z,
    float inv_x, float inv_y, float inv_z,
    unsigned long long* __restrict__ morton_keys
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tris) return;
    unsigned int i0 = indices[tid * 3 + 0];
    unsigned int i1 = indices[tid * 3 + 1];
    unsigned int i2 = indices[tid * 3 + 2];
    float cx = (positions[i0 * 3 + 0] + positions[i1 * 3 + 0] + positions[i2 * 3 + 0]) * (1.0f / 3.0f);
    float cy = (positions[i0 * 3 + 1] + positions[i1 * 3 + 1] + positions[i2 * 3 + 1]) * (1.0f / 3.0f);
    float cz = (positions[i0 * 3 + 2] + positions[i1 * 3 + 2] + positions[i2 * 3 + 2]) * (1.0f / 3.0f);
    unsigned int m = fl_morton30((cx - min_x) * inv_x, (cy - min_y) * inv_y, (cz - min_z) * inv_z);
    morton_keys[tid] = (((unsigned long long)m) << 32) | (unsigned long long)(unsigned int)tid;
}

extern "C" __global__ void fl_lbvh_init_leaves_kernel(
    int num_tris,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    const unsigned long long* __restrict__ sorted_keys,
    FLBVHNode* __restrict__ nodes,
    int* __restrict__ parent_ids,
    int* __restrict__ visited
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tris) return;
    if (tid < num_tris - 1) {
        visited[tid] = 0;
    }
    int leaf_idx = (num_tris - 1) + tid;
    unsigned int tri_id = (unsigned int)(sorted_keys[tid] & 0xFFFFFFFFULL);
    unsigned int i0 = indices[tri_id * 3 + 0];
    unsigned int i1 = indices[tri_id * 3 + 1];
    unsigned int i2 = indices[tri_id * 3 + 2];

    float x0 = positions[i0 * 3 + 0], y0 = positions[i0 * 3 + 1], z0 = positions[i0 * 3 + 2];
    float x1 = positions[i1 * 3 + 0], y1 = positions[i1 * 3 + 1], z1 = positions[i1 * 3 + 2];
    float x2 = positions[i2 * 3 + 0], y2 = positions[i2 * 3 + 1], z2 = positions[i2 * 3 + 2];

    float eps = 1e-5f;
    FLBVHNode leaf;
    leaf.bmin_x = fminf(x0, fminf(x1, x2)) - eps;
    leaf.bmin_y = fminf(y0, fminf(y1, y2)) - eps;
    leaf.bmin_z = fminf(z0, fminf(z1, z2)) - eps;
    leaf.left_or_start = (int)tri_id;
    leaf.bmax_x = fmaxf(x0, fmaxf(x1, x2)) + eps;
    leaf.bmax_y = fmaxf(y0, fmaxf(y1, y2)) + eps;
    leaf.bmax_z = fmaxf(z0, fmaxf(z1, z2)) + eps;
    leaf.right_or_neg_child = 1;
    nodes[leaf_idx] = leaf;

    if (num_tris == 1) {
        parent_ids[0] = -1;
    }
}

FL_DEVICE int fl_karras_delta(int num_tris, const unsigned long long* keys, int i, int j) {
    if (j < 0 || j >= num_tris) return -1;
    return __clzll(keys[i] ^ keys[j]);
}

extern "C" __global__ void fl_lbvh_build_karras_kernel(
    int num_tris,
    const unsigned long long* __restrict__ sorted_keys,
    FLBVHNode* __restrict__ nodes,
    int* __restrict__ parent_ids
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= num_tris - 1) return;
    if (i == 0) {
        parent_ids[0] = -1;
    }

    int d_pos = fl_karras_delta(num_tris, sorted_keys, i, i + 1);
    int d_neg = fl_karras_delta(num_tris, sorted_keys, i, i - 1);
    int d = (d_pos > d_neg) ? 1 : -1;
    int delta_min = fl_karras_delta(num_tris, sorted_keys, i, i - d);

    int l_max = 2;
    while (fl_karras_delta(num_tris, sorted_keys, i, i + l_max * d) > delta_min) {
        l_max *= 2;
    }

    int l = 0;
    for (int t = l_max >> 1; t >= 1; t >>= 1) {
        if (fl_karras_delta(num_tris, sorted_keys, i, i + (l + t) * d) > delta_min) {
            l += t;
        }
    }
    int j = i + l * d;
    int delta_node = fl_karras_delta(num_tris, sorted_keys, i, j);

    int s = 0;
    int t = l;
    do {
        t = (t + 1) >> 1;
        if (fl_karras_delta(num_tris, sorted_keys, i, i + (s + t) * d) > delta_node) {
            s += t;
        }
    } while (t > 1);

    int gamma = i + s * d + (d < 0 ? d : 0);
    int mn = (i < j) ? i : j;
    int mx = (i > j) ? i : j;
    int left = (mn == gamma) ? ((num_tris - 1) + gamma) : gamma;
    int right = (mx == gamma + 1) ? ((num_tris - 1) + gamma + 1) : (gamma + 1);

    nodes[i].left_or_start = left;
    nodes[i].right_or_neg_child = -right;
    parent_ids[left] = i;
    parent_ids[right] = i;
}

extern "C" __global__ void fl_lbvh_refit_kernel(
    int num_tris,
    volatile FLBVHNode* nodes,
    const int* __restrict__ parent_ids,
    int* __restrict__ visited
) {
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid >= num_tris || num_tris <= 1) return;

    int node = parent_ids[(num_tris - 1) + tid];
    while (node >= 0) {
        __threadfence();
        int old = atomicAdd(&visited[node], 1);
        if (old == 0) {
            return;
        }
        int left = nodes[node].left_or_start;
        int right = -nodes[node].right_or_neg_child;

        float bmin_x = fminf(nodes[left].bmin_x, nodes[right].bmin_x);
        float bmin_y = fminf(nodes[left].bmin_y, nodes[right].bmin_y);
        float bmin_z = fminf(nodes[left].bmin_z, nodes[right].bmin_z);
        float bmax_x = fmaxf(nodes[left].bmax_x, nodes[right].bmax_x);
        float bmax_y = fmaxf(nodes[left].bmax_y, nodes[right].bmax_y);
        float bmax_z = fmaxf(nodes[left].bmax_z, nodes[right].bmax_z);

        nodes[node].bmin_x = bmin_x;
        nodes[node].bmin_y = bmin_y;
        nodes[node].bmin_z = bmin_z;
        nodes[node].bmax_x = bmax_x;
        nodes[node].bmax_y = bmax_y;
        nodes[node].bmax_z = bmax_z;

        node = parent_ids[node];
    }
}

#endif // __CUDACC__

FL_DEVICE bool fl_ray_aabb(
    float3 orig, float3 inv_dir,
    float bmin_x, float bmin_y, float bmin_z,
    float bmax_x, float bmax_y, float bmax_z,
    float t_min, float t_max,
    float& out_tmin
) {
    float tx0 = (bmin_x - orig.x) * inv_dir.x;
    float tx1 = (bmax_x - orig.x) * inv_dir.x;
    float tmin = fminf(tx0, tx1);
    float tmax = fmaxf(tx0, tx1);

    float ty0 = (bmin_y - orig.y) * inv_dir.y;
    float ty1 = (bmax_y - orig.y) * inv_dir.y;
    tmin = fmaxf(tmin, fminf(ty0, ty1));
    tmax = fminf(tmax, fmaxf(ty0, ty1));

    float tz0 = (bmin_z - orig.z) * inv_dir.z;
    float tz1 = (bmax_z - orig.z) * inv_dir.z;
    tmin = fmaxf(tmin, fminf(tz0, tz1));
    tmax = fminf(tmax, fmaxf(tz0, tz1));

    tmin = fmaxf(tmin, t_min);
    tmax = fminf(tmax, t_max);
    out_tmin = tmin;
    return tmin <= tmax;
}

FL_DEVICE bool fl_intersect_tri(
    float3 orig, float3 dir,
    float3 v0, float3 v1, float3 v2,
    float t_min, float t_max,
    float& out_t, float& out_u, float& out_v, float3& out_ng
) {
    float3 e1 = make_float3(v1.x - v0.x, v1.y - v0.y, v1.z - v0.z);
    float3 e2 = make_float3(v2.x - v0.x, v2.y - v0.y, v2.z - v0.z);
    float3 pvec = fl_cross3(dir, e2);
    float det = e1.x * pvec.x + e1.y * pvec.y + e1.z * pvec.z;
    if (fabsf(det) < 1e-12f) return false;
    float inv_det = 1.0f / det;

    float3 tvec = make_float3(orig.x - v0.x, orig.y - v0.y, orig.z - v0.z);
    float u = (tvec.x * pvec.x + tvec.y * pvec.y + tvec.z * pvec.z) * inv_det;
    if (u < -1e-6f || u > 1.0f + 1e-6f) return false;

    float3 qvec = fl_cross3(tvec, e1);
    float v = (dir.x * qvec.x + dir.y * qvec.y + dir.z * qvec.z) * inv_det;
    if (v < -1e-6f || u + v > 1.0f + 1e-6f) return false;

    float t = (e2.x * qvec.x + e2.y * qvec.y + e2.z * qvec.z) * inv_det;
    if (t <= t_min || t >= t_max) return false;

    out_t = t;
    out_u = fminf(fmaxf(u, 0.0f), 1.0f);
    out_v = fminf(fmaxf(v, 0.0f), 1.0f - out_u);
    out_ng = fl_safe_norm3(fl_cross3(e1, e2));
    return true;
}

FL_DEVICE FLHit fl_bvh_closest_hit(
    int num_tris,
    const FLBVHNode* __restrict__ nodes,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    float3 orig, float3 dir,
    float t_min, float t_max
) {
    FLHit best;
    best.t = t_max;
    best.u = 0.0f;
    best.v = 0.0f;
    best.tri_id = -1;
    best.geom_nx = 0.0f;
    best.geom_ny = 0.0f;
    best.geom_nz = 1.0f;
    best.hit = 0;

    if (num_tris <= 0 || !nodes) return best;

    float3 inv_dir = make_float3(
        fabsf(dir.x) > 1e-12f ? (1.0f / dir.x) : copysignf(1e12f, dir.x),
        fabsf(dir.y) > 1e-12f ? (1.0f / dir.y) : copysignf(1e12f, dir.y),
        fabsf(dir.z) > 1e-12f ? (1.0f / dir.z) : copysignf(1e12f, dir.z)
    );

    float root_t;
    const FLBVHNode root = nodes[0];
    if (!fl_ray_aabb(orig, inv_dir, root.bmin_x, root.bmin_y, root.bmin_z, root.bmax_x, root.bmax_y, root.bmax_z, t_min, best.t, root_t)) {
        return best;
    }

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int node_idx = stack[--sp];
        const FLBVHNode node = nodes[node_idx];

        if (node.right_or_neg_child > 0) {
            int tri_id = node.left_or_start;
            unsigned int i0 = indices[tri_id * 3 + 0];
            unsigned int i1 = indices[tri_id * 3 + 1];
            unsigned int i2 = indices[tri_id * 3 + 2];
            float3 v0 = make_float3(positions[i0 * 3 + 0], positions[i0 * 3 + 1], positions[i0 * 3 + 2]);
            float3 v1 = make_float3(positions[i1 * 3 + 0], positions[i1 * 3 + 1], positions[i1 * 3 + 2]);
            float3 v2 = make_float3(positions[i2 * 3 + 0], positions[i2 * 3 + 1], positions[i2 * 3 + 2]);
            float ht, hu, hv;
            float3 ng;
            if (fl_intersect_tri(orig, dir, v0, v1, v2, t_min, best.t, ht, hu, hv, ng)) {
                best.t = ht;
                best.u = hu;
                best.v = hv;
                best.tri_id = tri_id;
                best.geom_nx = ng.x;
                best.geom_ny = ng.y;
                best.geom_nz = ng.z;
                best.hit = 1;
            }
        } else {
            int left = node.left_or_start;
            int right = -node.right_or_neg_child;
            const FLBVHNode nl = nodes[left];
            const FLBVHNode nr = nodes[right];
            float tl = 0.0f, tr = 0.0f;
            bool hl = fl_ray_aabb(orig, inv_dir, nl.bmin_x, nl.bmin_y, nl.bmin_z, nl.bmax_x, nl.bmax_y, nl.bmax_z, t_min, best.t, tl);
            bool hr = fl_ray_aabb(orig, inv_dir, nr.bmin_x, nr.bmin_y, nr.bmin_z, nr.bmax_x, nr.bmax_y, nr.bmax_z, t_min, best.t, tr);
            if (hl && hr) {
                if (tl < tr) {
                    if (sp < 64) stack[sp++] = right;
                    if (sp < 64) stack[sp++] = left;
                } else {
                    if (sp < 64) stack[sp++] = left;
                    if (sp < 64) stack[sp++] = right;
                }
            } else if (hl) {
                if (sp < 64) stack[sp++] = left;
            } else if (hr) {
                if (sp < 64) stack[sp++] = right;
            }
        }
    }
    return best;
}

FL_DEVICE bool fl_bvh_any_hit(
    int num_tris,
    const FLBVHNode* __restrict__ nodes,
    const float* __restrict__ positions,
    const unsigned int* __restrict__ indices,
    float3 orig, float3 dir,
    float t_min, float t_max
) {
    if (num_tris <= 0 || !nodes) return false;

    float3 inv_dir = make_float3(
        fabsf(dir.x) > 1e-12f ? (1.0f / dir.x) : copysignf(1e12f, dir.x),
        fabsf(dir.y) > 1e-12f ? (1.0f / dir.y) : copysignf(1e12f, dir.y),
        fabsf(dir.z) > 1e-12f ? (1.0f / dir.z) : copysignf(1e12f, dir.z)
    );

    float root_t;
    const FLBVHNode root = nodes[0];
    if (!fl_ray_aabb(orig, inv_dir, root.bmin_x, root.bmin_y, root.bmin_z, root.bmax_x, root.bmax_y, root.bmax_z, t_min, t_max, root_t)) {
        return false;
    }

    int stack[64];
    int sp = 0;
    stack[sp++] = 0;

    while (sp > 0) {
        int node_idx = stack[--sp];
        const FLBVHNode node = nodes[node_idx];

        if (node.right_or_neg_child > 0) {
            int tri_id = node.left_or_start;
            unsigned int i0 = indices[tri_id * 3 + 0];
            unsigned int i1 = indices[tri_id * 3 + 1];
            unsigned int i2 = indices[tri_id * 3 + 2];
            float3 v0 = make_float3(positions[i0 * 3 + 0], positions[i0 * 3 + 1], positions[i0 * 3 + 2]);
            float3 v1 = make_float3(positions[i1 * 3 + 0], positions[i1 * 3 + 1], positions[i1 * 3 + 2]);
            float3 v2 = make_float3(positions[i2 * 3 + 0], positions[i2 * 3 + 1], positions[i2 * 3 + 2]);
            float ht, hu, hv;
            float3 ng;
            if (fl_intersect_tri(orig, dir, v0, v1, v2, t_min, t_max, ht, hu, hv, ng)) {
                return true;
            }
        } else {
            int left = node.left_or_start;
            int right = -node.right_or_neg_child;
            const FLBVHNode nl = nodes[left];
            const FLBVHNode nr = nodes[right];
            float tl = 0.0f, tr = 0.0f;
            if (fl_ray_aabb(orig, inv_dir, nl.bmin_x, nl.bmin_y, nl.bmin_z, nl.bmax_x, nl.bmax_y, nl.bmax_z, t_min, t_max, tl)) {
                if (sp < 64) stack[sp++] = left;
            }
            if (fl_ray_aabb(orig, inv_dir, nr.bmin_x, nr.bmin_y, nr.bmin_z, nr.bmax_x, nr.bmax_y, nr.bmax_z, t_min, t_max, tr)) {
                if (sp < 64) stack[sp++] = right;
            }
        }
    }
    return false;
}

FL_DEVICE float4 fl_sample_tex2d(
    const float* __restrict__ tex_data,
    const FLTexInfo* __restrict__ tex_info,
    int tex_id,
    float u, float v
) {
    if (tex_id < 0 || !tex_data || !tex_info) {
        return make_float4(1.0f, 1.0f, 1.0f, 1.0f);
    }
    FLTexInfo info = tex_info[tex_id];
    int w = info.width;
    int h = info.height;
    if (w <= 0 || h <= 0) return make_float4(1.0f, 1.0f, 1.0f, 1.0f);

    // Repeat wrap, flip v (image row 0 = top -> Blender UV v=1 at top)
    float uu = u - floorf(u);
    float vv = 1.0f - (v - floorf(v));
    float fx = uu * (float)w - 0.5f;
    float fy = vv * (float)h - 0.5f;
    int x0 = (int)floorf(fx);
    int y0 = (int)floorf(fy);
    float tx = fx - (float)x0;
    float ty = fy - (float)y0;

    x0 = ((x0 % w) + w) % w;
    int x1 = (x0 + 1) % w;
    y0 = ((y0 % h) + h) % h;
    int y1 = (y0 + 1) % h;

    int base = info.offset_texels;
    int i00 = (base + y0 * w + x0) * 4;
    int i10 = (base + y0 * w + x1) * 4;
    int i01 = (base + y1 * w + x0) * 4;
    int i11 = (base + y1 * w + x1) * 4;

    float w00 = (1.0f - tx) * (1.0f - ty);
    float w10 = tx * (1.0f - ty);
    float w01 = (1.0f - tx) * ty;
    float w11 = tx * ty;

    return make_float4(
        tex_data[i00 + 0] * w00 + tex_data[i10 + 0] * w10 + tex_data[i01 + 0] * w01 + tex_data[i11 + 0] * w11,
        tex_data[i00 + 1] * w00 + tex_data[i10 + 1] * w10 + tex_data[i01 + 1] * w01 + tex_data[i11 + 1] * w11,
        tex_data[i00 + 2] * w00 + tex_data[i10 + 2] * w10 + tex_data[i01 + 2] * w01 + tex_data[i11 + 2] * w11,
        tex_data[i00 + 3] * w00 + tex_data[i10 + 3] * w10 + tex_data[i01 + 3] * w01 + tex_data[i11 + 3] * w11
    );
}

FL_DEVICE void fl_generate_camera_ray(
    const FLCamera& cam,
    int px, int py,
    float jx, float jy,
    float3& orig, float3& dir
) {
    float ndc_x = (2.0f * ((float)px + jx) / (float)cam.width) - 1.0f;
    float ndc_y = 1.0f - (2.0f * ((float)py + jy) / (float)cam.height);
    float tan_half = tanf(0.5f * cam.fov_y_rad);
    float sx = ndc_x * cam.aspect * tan_half;
    float sy = ndc_y * tan_half;
    orig = make_float3(cam.pos_x, cam.pos_y, cam.pos_z);
    dir = fl_safe_norm3(make_float3(
        cam.fwd_x + cam.rgt_x * sx + cam.up_x * sy,
        cam.fwd_y + cam.rgt_y * sx + cam.up_y * sy,
        cam.fwd_z + cam.rgt_z * sx + cam.up_z * sy
    ));
}

#endif // FASTLIGHT_RT_BVH_KERNELS_CUH
