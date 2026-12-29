#include "device.cuh"
#include <random>
#include <chrono>

namespace magi {
namespace {
constexpr int C = 6144, S = 4 * C;
struct Sequence {
    int sizes[3]{}, n = 0, clean = 0;
    Buf<float> rope;
    VideoBlocks blocks;
    Sequence(const Layout &l, const Options &o)
        : sizes{l.video(), l.audio, l.text}, n(l.total()), rope(l.angles()), blocks(videoBlocks(l, o)) {}
};
__global__ void inject(const float *x, const float *b, B *y, float t, size_t n, int clean) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n)
        return;
    int c = i % S;
    float z = x[i] + b[c];
    if (c < 64) {
        if (i / S < size_t(clean))
            t = 0;
        float a = t * 1000.f * powf(10000.f, -float(c % 32) / 32);
        z = c < 32 ? cosf(a) : sinf(a);
    }
    y[i] = B(z);
}
__global__ void advance(float *x, const float *v, float dt, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n)
        x[i] -= dt * v[i];
}
struct Adapters {
    Buf<float> w[3], b[3], post[2];
    int dims[3] = {48, 64, 5120};
    Adapters(const Checkpoint &ck) {
        const string names[] = {"video", "audio", "text"};
        for (int i = 0; i < 3; i++) {
            string p = "pre_adapter." + names[i] + "_embedder.";
            w[i] = read<float>(ck, p + "weight", S * dims[i]);
            b[i] = read<float>(ck, p + "bias", S);
            if (i < 2)
                post[i] = read<float>(ck, "post_adapter.final_linear_" + names[i] + ".weight", S * dims[i]);
        }
    }
    Buf<B> embed(const Sequence &seq, Buf<float> *x, float *t) {
        Buf<B> streams(size_t(seq.n) * S);
        size_t first = 0;
        for (int i = 0; i < 3; i++) {
            for (int j = 0; j < seq.sizes[i]; j += 4096) {
                int n = std::min(4096, seq.sizes[i] - j);
                Buf<float> z(n * S);
                mm(x[i].p + j * dims[i], w[i].p, z.p, n, dims[i], S);
                inject<<<grid(z.n), 256>>>(z.p, b[i].p, streams.p + (first + j) * S, t[i], z.n,
                                           i == 0 ? std::max(0, seq.clean - j) : 0);
            }
            first += seq.sizes[i];
        }
        return streams;
    }
    void update(const Sequence &seq, Buf<float> *x, const B *streams, const float *dt) {
        size_t first = 0;
        for (int i = 0; i < 2; i++) {
            for (int j = i == 0 ? seq.clean : 0; j < seq.sizes[i]; j += 4096) {
                int n = std::min(4096, seq.sizes[i] - j);
                Buf<float> z(n * S), v(n * dims[i]);
                normKernel<<<n, 256>>>(streams + (first + j) * S, z.p, (float *)nullptr, S, 0, 1e-6f);
                mm(z.p, post[i].p, v.p, n, S, dims[i]);
                advance<<<grid(v.n), 256>>>(x[i].p + j * dims[i], v.p, dt[i], v.n);
            }
            first += seq.sizes[i];
        }
    }
};
void linearF32(const float *x, const float *w, float *y, const Sequence &seq, int k, int d, bool multi) {
    size_t base = 0;
    for (int i = 0; i < (multi ? 3 : 1); i++) {
        int rows = multi ? seq.sizes[i] : seq.n;
        mm(x + base * k, w + size_t(i) * k * d, y + base * d, rows, k, d);
        base += rows;
    }
}
__global__ void sinkhorn(const float *logits, const float *bias, B *coeff, int n) {
    int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= n)
        return;
    float z[24];
    B *w = coeff + 24 * t;
    for (int i = 0; i < 24; i++)
        z[i] = logits[t * 24 + i] + bias[i];
    for (int i = 0; i < 8; ++i)
        w[i] = B((i < 4 ? 1.f : 2.f) * sigmoid(z[i]));
    float *m = z + 8;
    constexpr float eps = 1e-12f;
    for (int r = 0; r < 4; r++) {
        float a = -INFINITY, s = 0;
        for (int c = 0; c < 4; c++)
            a = fmaxf(a, m[r * 4 + c]);
        for (int c = 0; c < 4; c++)
            s += m[r * 4 + c] = expf(m[r * 4 + c] - a);
        for (int c = 0; c < 4; c++)
            m[r * 4 + c] = m[r * 4 + c] / s + eps;
    }
    for (int it = 0; it < 20; it++) {
        for (int c = 0; c < 4; c++) {
            float den = eps;
            for (int r = 0; r < 4; r++)
                den += m[r * 4 + c];
            for (int r = 0; r < 4; r++)
                m[r * 4 + c] /= den;
        }
        for (int r = 0; r < 4; r++) {
            float den = eps;
            for (int c = 0; c < 4; c++)
                den += m[r * 4 + c];
            for (int c = 0; c < 4; c++)
                m[r * 4 + c] /= den;
        }
    }
    for (int i = 8; i < 24; ++i)
        w[i] = B(z[i]);
}
template <bool Post> __global__ void mixStreams(B *s, const B *coeff, B *x) {
    size_t t = blockIdx.x / (C / 256), j = (blockIdx.x % (C / 256)) * 256 + threadIdx.x;
    s += t * S + j;
    coeff += t * 24;
    x += t * C + j;
    float a[4];
    for (int i = 0; i < 4; ++i)
        a[i] = float(s[i * C]);
    if (Post) {
        float y = float(*x);
        for (int i = 0; i < 4; ++i) {
            float v = 0;
            for (int k = 0; k < 4; k++)
                v += a[k] * float(coeff[8 + i * 4 + k]);
            s[i * C] = B(v + float(coeff[4 + i]) * y);
        }
    } else {
        float v = 0;
        for (int i = 0; i < 4; ++i)
            v += float(coeff[i]) * a[i];
        *x = B(v);
    }
}
struct Branch {
    Buf<B> coeff, inp;
    Branch(const Checkpoint &ck, const string &p, bool multi, const string &norm, int m, B *state,
           const Sequence &seq)
        : coeff(24 * seq.n), inp(size_t(seq.n) * C) {
        auto w = read<float>(ck, p + ".proj.weight", S * 24 * (multi ? 3 : 1));
        auto b = read<float>(ck, p + ".bias", 24);
        auto gamma = read<float>(ck, norm + ".weight", C * m);
        Buf<float> u(24 * seq.n);
        size_t pos = 0;
        for (int i = 0; i < 3; ++i) {
            for (int j = 0; j < seq.sizes[i]; j += 4096) {
                int rows = std::min(4096, seq.sizes[i] - j);
                Buf<float> z(rows * S);
                normKernel<<<rows, 256>>>(state + (pos + j) * S, z.p, (float *)nullptr, S, 0, 1e-6f);
                mm(z.p, w.p + (multi ? i : 0) * S * 24, u.p + 24 * (pos + j), rows, S, 24);
            }
            pos += seq.sizes[i];
        }
        sinkhorn<<<grid(seq.n), 256>>>(u.p, b.p, coeff.p, seq.n);
        mixStreams<false><<<grid(inp.n), 256>>>(state, coeff.p, inp.p);
        pos = 0;
        for (int i = 0; i < 3; ++i) {
            normKernel<<<seq.sizes[i], 256>>>(inp.p + pos * C, inp.p + pos * C, gamma.p + (m == 1 ? 0 : i * C), C,
                                              0, 1e-6f);
            pos += seq.sizes[i];
        }
    }
    void finish(B *state, Buf<B> y) {
        require(y.n == inp.n, "branch shape");
        mixStreams<true><<<grid(inp.n), 256>>>(state, coeff.p, y.p);
    }
};
__global__ void qkRope(B *qkv, const float *qw, const float *kw, const float *angles, int nv, int na,
                       bool multi) {
    int t = blockIdx.x / 72, h = blockIdx.x % 72, d = threadIdx.x;
    B *ptr = qkv + size_t(t) * 10240 + h * 128;
    float a = float(ptr[d]);
    int m = multi ? int(t >= nv) + int(t >= nv + na) : 0;
    float v = a * rsqrtf(blockSum(a * a) / 128 + 1e-6f) * (h < 64 ? qw : kw)[m * 128 + d];
    __shared__ float u[128];
    u[d] = v;
    __syncthreads();
    if (d < 96) {
        const float *r = angles + t * 96;
        v = v * r[48 + d % 48] + r[d % 48] * (d < 48 ? -u[d + 48] : u[d - 48]);
    }
    ptr[d] = B(v);
}
struct alignas(8) GatePack {
    B values[4];
};
__global__ void gateSink(B *y, const float *lse, const float *sinks, const float *g, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n / 4)
        return;
    // One warp per 128-wide head. Preserve both BF16 roundings.
    int j = i / 32;
    float mass = sigmoid(lse[j] * .69314718056f - sinks[j % 64]);
    float gate = sigmoid(g[j]);
    auto *packs = reinterpret_cast<GatePack *>(y);
    auto pack = packs[i];
    for (auto &v : pack.values)
        v = B(float(B(float(v) * mass)) * gate);
    packs[i] = pack;
}
void attnBlock(const Checkpoint &ck, const string &p, bool multi, const Sequence &seq, B *state,
               ExpertPipeline &pipeline) {
    Branch a(ck, p + "mhc_attn", multi, p + "attention.pre_norm", multi ? 3 : 1, state, seq);
    int n = seq.n;
    auto sizes = multi ? seq.sizes : nullptr;
    string k = p + "attention.";
    auto qkv = projection(ck, k + "linear_qkv", a.inp.p, n, C, 10240, sizes);
    auto qw = read<float>(ck, k + "q_norm.weight", 128 * (multi ? 3 : 1)),
         kw = read<float>(ck, k + "k_norm.weight", qw.n);
    qkRope<<<n * 72, 128>>>(qkv.p, qw.p, kw.p, seq.rope.p, seq.sizes[0], seq.sizes[1], multi);
    Buf<B> y(size_t(n) * 8192);
    Buf<float> lse(size_t(n) * 64), g(lse.n);
    pipeline.attend(qkv.p, y.p, lse.p, seq.blocks);
    qkv = {};
    auto gw = read<float>(ck, k + "linear_g.weight", C * 64 * (multi ? 3 : 1)),
         sinks = read<float>(ck, k + "sinks", 64);
    auto input = convert<float>(a.inp.p, a.inp.n);
    linearF32(input.p, gw.p, g.p, seq, C, 64, multi);
    input = {};
    gateSink<<<grid(y.n / 4), 256>>>(y.p, lse.p, sinks.p, g.p, y.n);
    a.finish(state, projection(ck, k + "linear_proj", y.p, n, 8192, C, sizes));
}
void mlpBlock(const Checkpoint &ck, const string &p, bool dense, const Sequence &seq, B *state,
              ExpertPipeline &pipeline, int layer) {
    Branch a(ck, p + "mhc_mlp", dense, p + "mlp.pre_norm", 3, state, seq);
    int n = seq.n;
    string k = p + "mlp.";
    auto ffn = [&](string key, int dim, const int *sizes) {
        auto gu = projection(ck, k + key + "gate_up_proj", a.inp.p, n, C, dim * 2, sizes);
        Buf<B> hidden(size_t(n) * dim);
        swiglu7<<<grid(hidden.n), 256>>>(gu.p, hidden.p, dim, hidden.n);
        gu = {};
        return projection(ck, k + key + "down_proj", hidden.p, n, dim, C, sizes);
    };
    if (dense)
        a.finish(state, ffn("", 16384, seq.sizes));
    else {
        auto split = projection(ck, k + "split_linear", a.inp.p, n, C, 8192, nullptr);
        Buf<B> h(split.n);
        pipeline.run(layer, split.p, h.p);
        split = {};
        auto routed = projection(ck, k + "merge_linear", h.p, n, 8192, C, nullptr);
        h = {};
        auto shared = ffn("shared_", 2048, nullptr);
        add(shared, ffn("modality_", 2048, seq.sizes));
        add(routed, shared);
        a.finish(state, std::move(routed));
    }
}
} // namespace
#ifdef MAGI_SELF_TESTS
void testAttention() {
    // Non-power-of-two sequence, packed QKV stride, non-trivial GQA mapping.
    constexpr int n = 19;
    vector<float> src(n * 10240), rot(n * 96), weights(3 * 128);
    for (int m = 0; m < 3; ++m)
        for (int j = 0; j < 128; ++j)
            weights[m * 128 + j] = 1 + m + j % 4;
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < 48; ++j)
            rot[i * 96 + j] = 1;
        for (int j = 0; j < 10240; ++j)
            src[i * 10240 + j] = j < 9216 ? 1.f : float((j - 9216) / 128 + i);
    }
    Buf<float> in(src), w(weights), a(rot), lse(n * 64);
    auto qkv = convert<B>(in.p, in.n);
    qkRope<<<n * 72, 128>>>(qkv.p, w.p, w.p, a.p, 5, 3, true);
    auto got = download(qkv);
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 10240; ++j) {
            int d = j % 128, m = (i >= 5) + (i >= 8);
            float ref = j >= 9216 ? src[i * 10240 + j] : weights[m * 128 + d] * (d < 48 ? -1 : 1);
            require(got[i * 10240 + j] == ref, "QK norm and rotary");
        }
    Buf<B> out(n * 8192);
    // Zero queries produce the per-KV-head mean and log2(n) LSE.
    for (int i = 0; i < n; ++i)
        std::fill_n(src.data() + i * 10240, 8192, 0.f);
    in = Buf<float>(src);
    qkv = convert<B>(in.p, in.n);
    attention(qkv.p, qkv.p + 8192, qkv.p + 9216, out.p, lse.p, n, 64, 8, 10240);
    got = download(out);
    for (int i = 0; i < n * 8192; ++i)
        require(got[i] == 9 + (i / 1024) % 8, "packed GQA");
    for (float x : lse.host())
        require(std::abs(x - std::log2(float(n))) < 1e-4f, "log2 LSE");
}
#endif
DeviceSession::DeviceSession(int device) : id(device) {
    GPU(cudaSetDevice(id));
    cudaDeviceProp prop{};
    GPU(cudaGetDeviceProperties(&prop, id));
    require(prop.major >= 8, "native BF16 requires SM80+");
    cudaMemPool_t pool;
    GPU(cudaDeviceGetDefaultMemPool(&pool, id));
    uint64_t threshold = uint64_t(30) << 30;
    GPU(cudaMemPoolSetAttribute(pool, cudaMemPoolAttrReleaseThreshold, &threshold));
}
DeviceSession::~DeviceSession() {
    // Let all queued cudaFreeAsync operations finish before trimming the
    // pool. A retained pool skews cudaMemGetInfo on the next request.
    cudaMemPool_t pool;
    if (cudaStreamSynchronize(nullptr) == cudaSuccess && cudaDeviceGetDefaultMemPool(&pool, id) == cudaSuccess)
        cudaMemPoolTrimTo(pool, 0);
}
Latents denoise(const fs::path &root, const Layout &l, const vector<float> &text, const Options &o) {
    Checkpoint ck;
    ck.index(root / "base");
    validateNV(ck);
    require(o.steps > 0 && o.steps <= 100 && text.size() == size_t(l.text) * 5120, "sampler inputs");
    Sequence seq(l, o);
    if (o.videoKeep != 100) {
        if (seq.blocks.active())
            fprintf(stderr, "experimental sparse attention, %d/%d video blocks per query head\n", seq.blocks.keep,
                    seq.blocks.count);
        else
            fprintf(stderr, "using full attention, video block count outside sparse range or all blocks kept\n");
    }
    Adapters adapter(ck);
    ExpertPipeline pipeline(ck, o, seq.n);
    auto noise = [&](size_t n, uint64_t stream) {
        std::mt19937_64 gen(o.seed ^ stream);
        std::normal_distribution<float> normal;
        vector<float> v(n);
        for (auto &x : v)
            x = normal(gen);
        return Buf<float>(v);
    };
    Buf<float> x[] = {noise(l.video() * 48, 0x76), noise(l.audio * 64, 0x61), Buf<float>(text)};
    if (!o.image.empty()) {
        if (o.progress)
            o.progress("image", 0);
        auto frame = encodeImage(root, l, readImage(o));
        seq.clean = l.width * l.height;
        GPU(cudaMemcpy(x[0].p, frame.data(), frame.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    auto shift = [&](int i, float s) {
        float t = float(o.steps - i) / o.steps;
        return t * s / (1 + (s - 1) * t);
    };
    for (int step = 0; step < o.steps; step++) {
        if (o.progress)
            o.progress("denoise", step);
        auto start = std::chrono::steady_clock::now();
        float t[] = {shift(step, 7), shift(step, 3), 0};
        auto state = adapter.embed(seq, x, t);
        for (int layer = 0; layer < 40; layer++) {
            string p = "block.layers." + std::to_string(layer) + ".";
            bool dense = layer < 2 || layer >= 38;
            attnBlock(ck, p, dense, seq, state.p, pipeline);
            mlpBlock(ck, p, dense, seq, state.p, pipeline, layer);
            GPU(cudaGetLastError());
        }
        float dt[] = {t[0] - shift(step + 1, 7), t[1] - shift(step + 1, 3)};
        adapter.update(seq, x, state.p, dt);
        GPU(cudaDeviceSynchronize());
        fprintf(stderr, "step %d/%d %.3f s\n", step + 1, o.steps,
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
    }
    return {x[0].host(), x[1].host()};
}
} // namespace magi
