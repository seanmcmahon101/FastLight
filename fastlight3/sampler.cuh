// Appended to FastLight's unmodified transport, connection and probe kernels.
// A light connection on edge i is paired with camera_direct at its *end*.
// At larger depths, pure camera NEE replaces both branches. Only connection
// depth is limited. The path length still follows the original roulette law.
extern "C" __global__ void sample_paths(int N, int size, int s, unsigned long long seed,
    int offset, int na, const Hit *hits, const unsigned *net, V *raw, int *counts,
    const Hit *pool, int len, int primary_count, int later_count, int edges, int shared_depth) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= N) return;
    const int pixels = size * size, pix = id % pixels, sample = offset + id / pixels;
    const int stream = sample < na ? pix : pixels;
    const int index = sample < na ? sample : sample - na;
    int count = 0;
    RNG shift(seed, shared_depth<0?pix+pixels*int(sample>=na):stream);
    RNG rng(seed ^ 0x75dafe46421e3347ull, shared_depth<1?pix+pixels*int(sample>=na):stream);
    rng.state += (unsigned long long) index * 0x6eed0e9da4d94a4full;
    float u[5];
    #pragma unroll
    for (int j = 0; j < 5; j++)
        u[j] = digital(unsigned(shift.r() * 4294967296.f), net[5 * index + j]);

    Hit x = hits[pix];
    V L = x.kind == 2 ? power(s) : visible(x, lamp(u[3], u[4], s), s, count);
    if (x.kind == 1) {
        Hit y = x;
        V beta = scatter_uv(y, s, u[2], u[0], u[1], count);
        int m = primary_count;
        L = L + x.c * connect(x, pool, len, s, rng, count, m);
        if (shared_depth==1) {
            rng=RNG(seed ^ 0x1794af4b7ca44241ull,pix+pixels*int(sample>=na));
            rng.state += (unsigned long long) index * 0x6eed0e9da4d94a4full;
        }
        const V albedo = x.c;
        V tail_L = grey(0);
        int edge = 0;
        while (y.kind == 1) {
            V lit = m ? camera_direct(x, y, s, rng, count, m) : nee(y, s, rng, count);
            tail_L = tail_L + beta * lit;
            if (++edge >= 3) {
                if (rng.r() >= .75f) break;
                beta = beta * (1.f / .75f);
            }
            m = edge < edges ? later_count : 0;
            if (m)
                tail_L = tail_L + beta * y.c * connect(y, pool, len, s, rng, count, m);
            x = y;
            beta = beta * bounce(y, s, rng, count);
        }
        L = L + albedo * tail_L;
    }
    raw[id] = L;
    counts[id] = count;
}
