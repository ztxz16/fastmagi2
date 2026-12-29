#include "device.cuh"
#include <cerrno>
#include <fcntl.h>
#include <chrono>
#include <fstream>
#include <future>
#include <unistd.h>

namespace magi {
namespace {
constexpr int layers = 36, heads = 16, width = 512;
constexpr size_t GiB = 1ULL << 30;
constexpr size_t gateBytes = 256ULL * 4096 * 512 / 2, downBytes = gateBytes / 2;
constexpr size_t globalBytes = 256 * sizeof(float);
constexpr size_t perHead = (gateBytes + downBytes) * 9 / 8 + 2 * globalBytes;
string prefix(int i) {
    return "block.layers." + std::to_string(i + 2) + ".mlp.moe_mlp.";
}
using Clock = std::chrono::steady_clock;

size_t counter(const char *file, const string &target) {
    std::ifstream f(file);
    string k;
    size_t n;
    while (f >> k >> n) {
        if (k == target)
            return n;
        f.ignore(4096, '\n');
    }
    return 0;
}
size_t hostBudget() {
    size_t avail = counter("/proc/meminfo", "MemAvailable:") * 1024;
    // Respect both v1 and v2 memory limits. The mapped file cache is reclaimable.
    for (bool v2 : {true, false}) {
        std::ifstream f(v2 ? "/sys/fs/cgroup/memory.max" : "/sys/fs/cgroup/memory/memory.limit_in_bytes");
        size_t limit;
        if (f >> limit) {
            auto used = v2 ? counter("/sys/fs/cgroup/memory.stat", "anon")
                           : counter("/sys/fs/cgroup/memory/memory.stat", "total_rss");
            avail = std::min(avail, limit - std::min(limit, used));
        }
    }
    return avail;
}

// Register the existing read-only file mapping once per shard. No extra
// CPU copy of the checkpoint. Drivers without read-only support use pageable H2D.
struct Registrations {
    vector<void *> ranges;
    void prepare(const Checkpoint &ck, int device, int steps) {
        int ro = 0;
        GPU(cudaDeviceGetAttribute(&ro, cudaDevAttrHostRegisterReadOnlySupported, device));
        if (!ro || steps < 3)
            return;
        auto start = Clock::now();
        const size_t page = sysconf(_SC_PAGESIZE);
        size_t budget = hostBudget() / 5 * 2, bytes = 0;
        // CUDA copies must not straddle a registered and a pageable range.
        // Register the complete backing mapping, including adjacent non-expert tensors.
        std::map<void *, size_t> lengths;
        for (auto &[key, t] : ck.table) {
            auto base = t.file.get();
            auto len = size_t(t.data - static_cast<const char *>(base)) + t.bytes;
            lengths[base] = std::max(lengths[base], len);
        }
        ranges.reserve(layers);
        for (int i = 0; i < layers; i++) {
            auto base = ck.at(prefix(i) + "W_down.weight").file.get();
            size_t len = (lengths.at(base) + page - 1) / page * page;
            if (len > budget - bytes || std::find(ranges.begin(), ranges.end(), base) != ranges.end())
                continue;
            auto result = cudaHostRegister(base, len, cudaHostRegisterReadOnly | cudaHostRegisterPortable);
            if (result != cudaSuccess) {
                if (result != cudaErrorMemoryAllocation && result != cudaErrorNotSupported &&
                    result != cudaErrorInvalidValue)
                    GPU(result);
                cudaGetLastError();
                break;
            }
            bytes += len;
            ranges.push_back(base);
        }
        fprintf(stderr, "registered %zu/%d expert shards %.2f GiB in %.3f s\n", ranges.size(), layers,
                double(bytes) / GiB, std::chrono::duration<double>(Clock::now() - start).count());
    }
    ~Registrations() {
        for (auto p : ranges)
            cudaHostUnregister(p);
    }
};

struct Event {
    cudaEvent_t ev{};
    Event() { GPU(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); }
    ~Event() { cudaEventDestroy(ev); }
};
struct Transfer {
    cudaStream_t stream{};
    Transfer() { GPU(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking)); }
    ~Transfer() { cudaStreamDestroy(stream); }
};
// Small-memory path. A background reader alternates two pinned buffers.
// Account for safetensors payloads that begin or end within a disk block.
struct DiskReader {
    static constexpr size_t block = 4096, chunk = 16ULL << 20;
    struct Page {
        Event free;
        U *storage = nullptr;
        Page() { GPU(cudaMallocHost(&storage, chunk + block)); }
        ~Page() { cudaFreeHost(storage); }
        U *data() { return reinterpret_cast<U *>((uintptr_t(storage) + block - 1) & ~(block - 1)); }
    } pages[2];
    size_t index = 0;
    bool direct = true;
    void copy(const Tensor &t, size_t skip, size_t bytes, U *dst, cudaStream_t stream) {
        struct File {
            int fd;
            ~File() {
                if (fd >= 0)
                    close(fd);
            }
        } file{-1};
        auto buffered = [&] {
            if (file.fd >= 0)
                close(file.fd);
            file.fd = open(t.path.c_str(), O_RDONLY | O_CLOEXEC);
            require(file.fd >= 0, "cannot reopen " + t.path.string());
            if (direct)
                fprintf(stderr, "direct I/O unavailable, using bounded buffered reads\n");
            direct = false;
        };
        if (direct)
            file.fd = open(t.path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
        if (file.fd < 0)
            buffered();
        size_t pos = t.data - static_cast<const char *>(t.file.get()) + skip;
        while (bytes) {
            Page &page = pages[index++ % 2];
            GPU(cudaEventSynchronize(page.free.ev));
            auto data = page.data();
            size_t padding = pos % block, count = std::min(bytes, chunk - padding);
            size_t len = (count + padding + block - 1) / block * block;
            ssize_t got;
            do {
                got = pread(file.fd, data, len, pos - padding);
                if (got < 0 && direct && (errno == EINVAL || errno == EOPNOTSUPP)) {
                    buffered();
                    continue;
                }
                if (got >= 0 || errno != EINTR)
                    break;
            } while (true);
            require(got >= ssize_t(count + padding), "short expert read: " + t.path.string());
            GPU(cudaMemcpyAsync(dst, data + padding, count, cudaMemcpyHostToDevice, stream));
            GPU(cudaEventRecord(page.free.ev, stream));
            pos += count;
            dst += count;
            bytes -= count;
        }
    }
};
struct Slot {
    Buf<U> bytes;
    Event ready, consumed;
    int layer = -1;
    ExpertSlice slice{};
};
size_t workspaceBytes(int rows) {
    return 5 * GiB + size_t(rows) * 160000 + size_t(std::min(rows, 24576)) * 112000;
}
void uploadHeads(const Checkpoint &ck, int layer, int first, int n, Slot &s, cudaStream_t stream,
                 DiskReader *disk) {
    U *dst = s.bytes.p;
    const auto p = prefix(layer);
    auto copy = [&](const string &name, size_t len) {
        auto &t = ck.at(p + name);
        require(t.bytes == len * heads, "bad expert slice " + name);
        auto start = dst;
        dst += len * n;
        if (disk)
            disk->copy(t, first * len, n * len, start, stream);
        else
            GPU(cudaMemcpyAsync(start, t.data + first * len, n * len, cudaMemcpyHostToDevice, stream));
        return start;
    };
    auto &a = s.slice;
    a.first = first;
    a.count = n;
    a.gate = copy("W_gate_up.weight", gateBytes);
    a.gateScale = copy("W_gate_up.weight_scale", gateBytes / 8);
    a.down = copy("W_down.weight", downBytes);
    a.downScale = copy("W_down.weight_scale", downBytes / 8);
    a.gateGlobal = reinterpret_cast<float *>(copy("W_gate_up.weight_scale_2", globalBytes));
    a.downGlobal = reinterpret_cast<float *>(copy("W_down.weight_scale_2", globalBytes));
    require(dst == s.bytes.p + s.bytes.n, "weight bank size");
}
struct Shard {
    const Checkpoint &ck;
    int rows, device, cached, slots;
    Transfer upload;
    std::unique_ptr<Slot[]> banks;
    std::unique_ptr<DiskReader> disk;
    std::future<void> pending;
    int iteration = 0;
    Shard(const Checkpoint &ck, const Options &o, int rows) : ck(ck), rows(rows), device(o.device) {
        size_t free, total;
        GPU(cudaMemGetInfo(&free, &total));
        // Reserve room for the mHC streams, QKV/FFN, expert workspace and CUDA.
        const size_t reserve = workspaceBytes(rows);
        size_t bank = heads * perHead;
        int available = free > reserve ? int((free - reserve) / bank) : 0;
        slots = available >= 2 ? 2 : 1;
        cached = o.steps > 1 ? std::clamp(available - slots, 0, layers) : 0;
        if (o.steps > 1 && available >= layers) {
            cached = layers;
            slots = 0;
        }
        if (o.streamWeights)
            disk = std::make_unique<DiskReader>();
        banks = std::make_unique<Slot[]>(cached + slots);
        for (int i = 0; i < cached + slots; i++)
            banks[i].bytes = Buf<U>(bank);
        GPU(cudaStreamSynchronize(nullptr));
        stage(0);
    }
    ~Shard() {
        if (pending.valid())
            pending.wait();
        cudaStreamSynchronize(upload.stream);
        cudaStreamSynchronize(nullptr);
    }
    Slot &slot(int layer) {
        // Spread resident layers throughout the loop. Only streamed layers
        // alternate between transfer slots.
        int pos = layer * cached / layers;
        if ((layer + 1) * cached / layers != pos)
            return banks[pos];
        return banks[cached + (layer - pos) % slots];
    }
    void stage(int layer) {
        auto &s = slot(layer);
        if (s.layer == layer)
            return;
        if (disk) {
            pending = std::async(std::launch::async, [this, layer] {
                GPU(cudaSetDevice(device));
                load(layer);
            });
        } else
            load(layer);
    }
    void load(int layer) {
        auto &s = slot(layer);
        auto stream = upload.stream;
        GPU(cudaStreamWaitEvent(stream, s.consumed.ev));
        uploadHeads(ck, layer, 0, heads, s, stream, disk.get());
        s.layer = layer;
        GPU(cudaEventRecord(s.ready.ev, stream));
    }
    void run(int layer, const B *x, B *y, int steps) {
        auto &s = slot(layer);
        if (pending.valid())
            pending.get();
        require(s.layer == layer, "out-of-order expert prefetch");
        int next = (layer + 1) % layers;
        bool more = ++iteration < steps * layers;
        GPU(cudaStreamWaitEvent(nullptr, s.ready.ev));
        if (more && &slot(next) != &s)
            stage(next);
        expertHeads(ck, prefix(layer), s.slice, x, y, rows);
        GPU(cudaEventRecord(s.consumed.ev, nullptr));
        if (more && &slot(next) == &s)
            stage(next);
    }
};

} // namespace
void validatePlacement(const Options &o) {
    int devices = 0;
    GPU(cudaGetDeviceCount(&devices));
    require(o.device >= 0 && o.device < devices, "invalid GPU index");
}

static void cacheBackbone(Checkpoint &ck, const Options &o, int rows) {
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    size_t reserved = workspaceBytes(rows) + 2 * perHead * heads;
    size_t bytes = 0;
    auto eligible = [&](const string &key) {
        return key.rfind("block.layers.", 0) == 0 && key.find(".moe_mlp.W_") == string::npos &&
               key.find(".comfy_quant") == string::npos;
    };
    for (auto &[name, t] : ck.table)
        if (eligible(name))
            bytes += t.bytes;
    if (bytes + reserved > free || o.steps < 2)
        return;
    for (auto &[name, t] : ck.table)
        if (eligible(name)) {
            t.resident = Buf<U>(t.bytes, t.data).owner;
            if (o.streamWeights)
                t.releasePages();
        }
    fprintf(stderr, "resident backbone %.2f GiB (plus adapters)\n", double(bytes) / GiB);
}

struct ExpertPipeline::Impl {
    Registrations pinned;
    std::unique_ptr<Shard> primary;
    int rows, steps;
    Impl(Checkpoint &ck, Options o, int rows) : rows(rows), steps(o.steps) {
        size_t budget = hostBudget();
        o.streamWeights = o.streamWeights || (budget && budget < layers * heads * perHead + 16 * GiB);
        if (!o.streamWeights)
            pinned.prepare(ck, o.device, o.steps);
        cacheBackbone(ck, o, rows);
        primary = std::make_unique<Shard>(ck, o, rows);
    }
    void run(int l, const B *x, B *y) { primary->run(l, x, y, steps); }
    void attend(B *qkv, B *y, float *lse) {
        attention(qkv, qkv + 8192, qkv + 9216, y, lse, rows, 64, 8, 10240);
    }
};
ExpertPipeline::ExpertPipeline(Checkpoint &ck, const Options &o, int n)
    : impl(std::make_unique<Impl>(ck, o, n)) {}
ExpertPipeline::~ExpertPipeline() = default;
void ExpertPipeline::attend(B *qkv, B *y, float *lse) {
    impl->attend(qkv, y, lse);
}
void ExpertPipeline::run(int layer, const B *input, B *out) {
    impl->run(layer - 2, input, out);
}
} // namespace magi
