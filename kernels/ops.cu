// Small fused ops for the CUDA path.
#include <cuda_bf16.h>
#include <stdint.h>

// cache[slots[t], :] = src[t, :] for a [T, W] source whose rows are `ld` apart.
// Grid (ceil(W / 256), T), block 256.
template <typename T>
__device__ void kv_write(T *__restrict__ cache, const T *__restrict__ src, const uint32_t *__restrict__ slots, int W,
                         long long ld) {
    const int t = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < W) cache[(size_t)slots[t] * W + i] = src[(size_t)t * ld + i];
}

#define KVW(NAME, T)                                                                                       \
    extern "C" __global__ void NAME(T *cache, const T *src, const uint32_t *slots, int W, long long ld) { \
        kv_write<T>(cache, src, slots, W, ld);                                                             \
    }
KVW(kv_write_f32, float)
KVW(kv_write_bf16, __nv_bfloat16)

__device__ __forceinline__ float tof(float x) { return x; }
__device__ __forceinline__ float tof(__nv_bfloat16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float rnd(float x, float) { return x; }
__device__ __forceinline__ float rnd(float x, __nv_bfloat16) { return __bfloat162float(__float2bfloat16(x)); }
__device__ __forceinline__ void put(float *p, float v) { *p = v; }
__device__ __forceinline__ void put(__nv_bfloat16 *p, float v) { *p = __float2bfloat16(v); }

// RMSNorm over rows of n, statistics in f32. With W == T the normalised value is
// rounded to T before the weight multiply (vLLM's rms_norm); with an f32 weight
// (Gemma's 1 + w) the multiply stays in f32. Grid (rows), block 256.
template <typename T, typename W>
__device__ void rms_norm(T *__restrict__ out, const T *__restrict__ x, const W *__restrict__ w, int n, float inv_n,
                         float eps) {
    const T *xr = x + (size_t)blockIdx.x * n;
    T *o = out + (size_t)blockIdx.x * n;
    float s = 0.f;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        float v = tof(xr[i]);
        s += v * v;
    }
    __shared__ float red[32];
    for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffff, s, k);
    if (threadIdx.x % 32 == 0) red[threadIdx.x / 32] = s;
    __syncthreads();
    if (threadIdx.x < 32) {
        s = threadIdx.x < blockDim.x / 32 ? red[threadIdx.x] : 0.f;
        for (int k = 16; k > 0; k >>= 1) s += __shfl_xor_sync(0xffffffff, s, k);
        if (threadIdx.x == 0) red[0] = s;
    }
    __syncthreads();
    const float r = 1.f / sqrtf(red[0] * inv_n + eps);
    for (int i = threadIdx.x; i < n; i += blockDim.x) put(&o[i], rnd(tof(xr[i]) * r, W()) * tof(w[i]));
}

#define RMS(NAME, T, W)                                                                                  \
    extern "C" __global__ void NAME(T *out, const T *x, const W *w, int n, float inv_n, float eps) { \
        rms_norm<T, W>(out, x, w, n, inv_n, eps);                                                        \
    }
RMS(rms_norm_f32, float, float)
RMS(rms_norm_bf16, __nv_bfloat16, __nv_bfloat16)
RMS(rms_norm_bf16_f32w, __nv_bfloat16, float)

// NeoX RoPE: x [T, H, D] -> out, rotating halves with cos/sin rows [max_pos, D/2]
// picked by pos[t]. Arithmetic in T, one rounding per op as candle's binary kernels.
// Grid (T, H), block D/2.
template <typename T>
__device__ void rope(T *__restrict__ out, const T *__restrict__ x, const T *__restrict__ cs, const T *__restrict__ sn,
                     const uint32_t *__restrict__ pos, int H, int D) {
    const int t = blockIdx.x, h = blockIdx.y, i = threadIdx.x, half = D / 2;
    const size_t base = ((size_t)t * H + h) * D;
    const T c = cs[(size_t)pos[t] * half + i], s = sn[(size_t)pos[t] * half + i];
    const T x1 = x[base + i], x2 = x[base + half + i];
    const T a = x1 * c, b = x2 * s, e = x2 * c, f = x1 * s;
    out[base + i] = a - b;
    out[base + half + i] = e + f;
}

#define ROPE(NAME, T)                                                                                               \
    extern "C" __global__ void NAME(T *out, const T *x, const T *cs, const T *sn, const uint32_t *pos, int H, int D) { \
        rope<T>(out, x, cs, sn, pos, H, D);                                                                         \
    }
ROPE(rope_f32, float)
ROPE(rope_bf16, __nv_bfloat16)

// out[t, i] = silu(gu[t, i]) * gu[t, n + i]; silu in f32, rounded to T, then a T multiply.
template <typename T>
__device__ void silu_mul(T *__restrict__ out, const T *__restrict__ gu, int n) {
    const int t = blockIdx.y, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const T g = gu[(size_t)t * 2 * n + i], u = gu[(size_t)t * 2 * n + n + i];
    const float gf = tof(g);
    const T sg = (T)(gf / (1.0f + expf(-gf)));
    out[(size_t)t * n + i] = sg * u;
}

#define SILU(NAME, T)                                                     \
    extern "C" __global__ void NAME(T *out, const T *gu, int n) { silu_mul<T>(out, gu, n); }
SILU(silu_mul_f32, float)
SILU(silu_mul_bf16, __nv_bfloat16)
