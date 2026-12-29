// FlashInfer adapter, based on FastH3. Keep the denominator in FP32.
// The sink has no V vector and its logit is in natural logarithm units.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <stdexcept>
#include "attention/prefill.cuh"
#include "attention/default_prefill_params.cuh"
#include "attention/variants.cuh"
namespace magi {
using B = __nv_bfloat16;
using Params = flashinfer::SinglePrefillParams<B, B, B>;
struct Dense : flashinfer::DefaultAttention<false, false, false, false> {
    using DefaultAttention::DefaultAttention;
    static constexpr bool use_fp32_softmax_sum = true;
    REGISTER_OUTPUT_TRANSFORM(params, output, batch_idx, qo_idx, qo_head_idx, m, d, scale,
                              { return output * ((m != -flashinfer::math::inf && d > 0.f) ? 1.f / d : 0.f); })
};
void attention(B *q, B *k, B *v, B *o, float *lse, int n, int heads, int kvHeads, int stride) {
    using namespace flashinfer;
    Params p(q, k, v, nullptr, o, lse, nullptr, heads, kvHeads, n, n, stride, 128, stride, 128, 128, -1, 0,
             1.f / sqrtf(128.f), 1, 10000);
    auto err = SinglePrefillWithKVCacheDispatched<128, 128, PosEncodingMode::kNone, false, MaskMode::kNone, Dense,
                                                  Params, false>(p, nullptr, 0);
    if (err != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(err));
}
} // namespace magi
