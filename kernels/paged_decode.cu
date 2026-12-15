// Paged decode attention (one query token per sequence), the shape-static
// kernel that CUDA-graph decode needs: block tables, context lengths and the
// block-table row stride are read from device memory, so one captured graph
// serves every step of its batch-size bucket. Online softmax in f32.
// Grid (n_heads, n_seqs), block 128 threads = 4 warps striding over keys.
#include <cuda_bf16.h>
#include <stdint.h>

#define NW 4
#define MAXD 256

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ void stf(float *p, float v) { *p = v; }
__device__ __forceinline__ void stf(__nv_bfloat16 *p, float v) { *p = __float2bfloat16(v); }

template <typename T>
__device__ void paged_decode(T *__restrict__ out, const T *__restrict__ q, const T *__restrict__ kc,
                             const T *__restrict__ vc, const uint32_t *__restrict__ bt,
                             const uint32_t *__restrict__ ctx, const uint32_t *__restrict__ stride_p, int H,
                             int KVH, int D, int bs, float scale, float softcap, int window) {
    const int h = blockIdx.x, s = blockIdx.y;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int kvh = h / (H / KVH);
    const int L = ctx[s];
    const int stride = *stride_p;
    const int p = L - 1;
    // Key j is visible iff j <= p and (no window or p - j < window).
    const int start = window > 0 ? max(0, p - window + 1) : 0;
    const size_t W = (size_t)KVH * D;
    const int nd = (D + 31) / 32;
    float qr[MAXD / 32], acc[MAXD / 32];
#pragma unroll
    for (int i = 0; i < MAXD / 32; i++) {
        int d = lane + i * 32;
        qr[i] = (i < nd && d < D) ? tof(q[((size_t)s * H + h) * D + d]) : 0.f;
        acc[i] = 0.f;
    }
    float m = -INFINITY, l = 0.f;
    for (int j = start + warp; j < L; j += NW) {
        const size_t slot = (size_t)bt[(size_t)s * stride + j / bs] * bs + j % bs;
        const T *kp = kc + slot * W + (size_t)kvh * D;
        const T *vp = vc + slot * W + (size_t)kvh * D;
        float dot = 0.f;
#pragma unroll
        for (int i = 0; i < MAXD / 32; i++) {
            int d = lane + i * 32;
            if (i < nd && d < D) dot += qr[i] * tof(kp[d]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffff, dot, o);
        float sc = dot * scale;
        if (softcap > 0.f) sc = softcap * tanhf(sc / softcap);
        const float mn = fmaxf(m, sc);
        const float c = expf(m - mn), e = expf(sc - mn);
        l = l * c + e;
#pragma unroll
        for (int i = 0; i < MAXD / 32; i++) {
            int d = lane + i * 32;
            if (i < nd && d < D) acc[i] = acc[i] * c + e * tof(vp[d]);
        }
        m = mn;
    }
    __shared__ float sm[NW], sl[NW];
    __shared__ float sacc[NW][MAXD];
    if (lane == 0) {
        sm[warp] = m;
        sl[warp] = l;
    }
#pragma unroll
    for (int i = 0; i < MAXD / 32; i++) {
        int d = lane + i * 32;
        if (i < nd && d < D) sacc[warp][d] = acc[i];
    }
    __syncthreads();
    float M = -INFINITY;
    for (int w = 0; w < NW; w++) M = fmaxf(M, sm[w]);
    float tot = 0.f;
    for (int w = 0; w < NW; w++)
        if (sm[w] > -INFINITY) tot += sl[w] * expf(sm[w] - M);
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float a = 0.f;
        for (int w = 0; w < NW; w++)
            if (sm[w] > -INFINITY) a += sacc[w][d] * expf(sm[w] - M);
        stf(&out[((size_t)s * H + h) * D + d], a / tot);
    }
}

#define INST(NAME, T)                                                                                   \
    extern "C" __global__ void NAME(T *out, const T *q, const T *kc, const T *vc, const uint32_t *bt,   \
                                    const uint32_t *ctx, const uint32_t *stride, int H, int KVH, int D, \
                                    int bs, float scale, float softcap, int window) {                  \
        paged_decode<T>(out, q, kc, vc, bt, ctx, stride, H, KVH, D, bs, scale, softcap, window);        \
    }
INST(paged_decode_f32, float)
INST(paged_decode_bf16, __nv_bfloat16)
