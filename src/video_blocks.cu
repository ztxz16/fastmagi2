#include "device.cuh"
#include <cub/block/block_radix_sort.cuh>
#include <cub/block/block_scan.cuh>

namespace magi {
namespace {
constexpr int page = VideoBlocks::size;

// Eight query heads share one K head. Pool post-RoPE vectors in FP32, then
// use a single GEMM to estimate the mean logit of each query/key page pair.
__global__ void poolHeads(const B *q, const B *k, int stride, B *means) {
    int h = blockIdx.y, d = threadIdx.x;
    auto src = (h == 8 ? k : q + h * 128) + size_t(blockIdx.x) * page * stride;
    float sum = 0;
#pragma unroll 8
    for (int r = 0; r < page; ++r)
        sum += float(src[r * stride + d]);
    means[(h * gridDim.x + blockIdx.x) * 128 + d] = B(sum / page);
}

__device__ bool mandatory(int q, int k, VideoBlocks plan) {
    // Cover the 3x3 patch neighborhood at t-1, t, t+1 for every query
    // in the page, including pages that straddle rows or frames.
    int delta = (k - q) * page;
    int reach = page + plan.width;
    return k < plan.clean || abs(delta) <= reach || abs(abs(delta) - plan.frame) <= reach;
}

template <int threads, int items>
__global__ void selectPages(const float *scores, VideoBlocks plan, int *indices, int pages, VideoSample *meta) {
    using Sort = cub::BlockRadixSort<float, threads, items, int>;
    using Scan = cub::BlockScan<float, threads>;
    __shared__ typename Sort::TempStorage tmp;
    __shared__ typename Scan::TempStorage scan;
    __shared__ int ranked[threads * items];
    __shared__ int split;
    int row = blockIdx.x;
    int q = row % plan.count;
    int ids[items];
    float keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int k = threadIdx.x * items + i;
        ids[i] = k;
        float score = k < plan.count ? scores[row * plan.count + k] : -INFINITY;
        keys[i] = k < plan.count && mandatory(q, k, plan) ? INFINITY : score;
    }
    Sort(tmp).SortDescending(keys, ids);
    if (!threadIdx.x)
        split = 0;
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int rank = threadIdx.x * items + i;
        ranked[rank] = ids[i];
        if (keys[i] == INFINITY)
            atomicMax(&split, rank + 1);
    }
    __syncthreads();
    // Approximate the variance of sampling the remaining ranks uniformly.
    // With t exact pages and K slots, minimize sum(w[t:]^2)/(K-t).
    // The optimal prefix ends once the next squared softmax weight falls
    // below that ratio. Exclude mandatory pages from the estimate.
    int forced = split;
    const float *score = scores + row * plan.count;
    float peak = score[ranked[forced]];
    float weights[items], suffix[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int r = plan.count - 1 - int(threadIdx.x) * items - i;
        weights[i] = r < forced ? 0.f : expf((score[ranked[r]] - peak) * (2.f / sqrtf(128.f)));
    }
    Scan(scan).InclusiveSum(weights, suffix);
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; ++i) {
        int r = plan.count - 1 - int(threadIdx.x) * items - i;
        if (r >= forced && r + 1 < plan.keep && weights[i] * (plan.keep - r) > suffix[i])
            atomicMax(&split, r + 1);
    }
    __syncthreads();
    // Take the strongest pages, then the midpoint of each equal rank interval
    // in the remainder. Intervals are disjoint and never include forced pages.
    int *dst = indices + row * pages;
    int top = split, samples = plan.keep - top;
    if (!threadIdx.x)
        meta[row] = {unsigned(top * page),
                     samples ? logf(float(plan.count - top) / samples) * sqrtf(128.f) : 0.f};
    for (int i = threadIdx.x; i < top; i += threads)
        dst[i] = ranked[i];
    for (int i = threadIdx.x; i < samples; i += threads)
        dst[top + i] = ranked[top + (2 * i + 1) * (plan.count - top) / (2 * samples)];
    for (int i = threadIdx.x; i < pages - plan.keep; i += threads)
        dst[plan.keep + i] = plan.count + i;
}
} // namespace

void selectVideoBlocks(B *q, B *k, int stride, VideoBlocks plan, float *scores, B *means, int *indices, int pages,
                       VideoSample *samples) {
    int n = plan.count;
    poolHeads<<<dim3(n, 9), 128>>>(q, k, stride, means);
    const float alpha = 1, beta = 0;
    blas(cublasGemmEx(handle(), CUBLAS_OP_T, CUBLAS_OP_N, n, n * 8, 128, &alpha, means + n * 8 * 128, CUDA_R_16BF,
                      128, means, CUDA_R_16BF, 128, &beta, scores, CUDA_R_32F, n, CUBLAS_COMPUTE_32F,
                      CUBLAS_GEMM_DEFAULT));
    if (n <= 256)
        selectPages<64, 4><<<n * 8, 64>>>(scores, plan, indices, pages, samples);
    else
        selectPages<256, 8><<<n * 8, 256>>>(scores, plan, indices, pages, samples);
    GPU(cudaGetLastError());
}
} // namespace magi
