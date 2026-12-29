#include "device.cuh"
#include "host.h"
#include "placement.h"
#include <array>
#include <optional>
#include <set>
#include <sched.h>
#include <cerrno>
#include <fcntl.h>
#include <chrono>
#include <condition_variable>
#include <fstream>
#include <future>
#include <mutex>
#include <thread>
#include <unistd.h>
#include <sys/mman.h>

namespace magi {
namespace {
constexpr int layers = 36, heads = 16, width = 512;
constexpr size_t GiB = 1ULL << 30;
constexpr size_t gateBytes = 256ULL * 4096 * 512 / 2, downBytes = gateBytes / 2;
constexpr size_t globalBytes = 256 * sizeof(float);
constexpr size_t perHead = (gateBytes + downBytes) * 9 / 8 + 2 * globalBytes;
constexpr const char *expertMatrices[] = {"W_gate_up.weight", "W_gate_up.weight_scale", "W_down.weight",
                                          "W_down.weight_scale"};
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
    std::unique_ptr<DeviceSession> secondary;
    const Checkpoint &ck;
    Checkpoint routers;
    int first, n, rows, owner, device, cached, slots;
    Transfer upload, peer;
    std::unique_ptr<Slot[]> banks;
    Buf<B> input, partial;
    std::unique_ptr<DiskReader> disk;
    std::future<void> pending;
    int iteration = 0;
    Shard(const Checkpoint &ck, const Options &o, int rank, int rows)
        : secondary(rank ? std::make_unique<DeviceSession>(o.device + rank) : nullptr), ck(ck),
          first(rank * ((heads - o.cpuHeads) / o.expertGpus)), n((heads - o.cpuHeads) / o.expertGpus), rows(rows),
          owner(o.device), device(owner + rank) {
        size_t free, total;
        GPU(cudaMemGetInfo(&free, &total));
        if (rank) {
            // Secondary devices must never follow a resident pointer on the
            // primary GPU. Keep local router tensors off the expert DMA path.
            for (int i = 0; i < layers; i++) {
                for (auto suffix : {"router.weight", "router.expert_bias"}) {
                    auto key = prefix(i) + suffix;
                    auto &t = routers.table.emplace(key, ck.at(key)).first->second;
                    t.resident.reset();
                    if (o.steps > 1 && free >= 6 * GiB)
                        t.resident = Buf<U>(t.bytes, t.data).owner;
                }
            }
            GPU(cudaMemGetInfo(&free, &total));
        }
        // Reserve room for the mHC streams, QKV/FFN, expert workspace and CUDA.
        const size_t reserve = workspaceBytes(rows);
        size_t bank = n * perHead;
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
        if (rank) {
            input = Buf<B>(size_t(rows) * heads * width);
            partial = Buf<B>(size_t(rows) * n * width);
        }
        GPU(cudaStreamSynchronize(nullptr));
        fprintf(stderr, "GPU %d heads [%d,%d), %d cached layers, %d transfer slots\n", device, first, first + n,
                cached, slots);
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
        uploadHeads(ck, layer, first, n, s, stream, disk.get());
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
        if (first) {
            // Peer copies also work via the runtime's host staging on machines
            // without peer access. No kernels dereference another GPU's pointers.
            GPU(cudaMemcpyPeerAsync(input.p, device, x, owner, input.n * sizeof(B), peer.stream));
            GPU(cudaStreamSynchronize(peer.stream));
            expertHeads(routers, prefix(layer), s.slice, input.p, partial.p, rows);
            GPU(cudaMemcpyPeerAsync(y, owner, partial.p, device, partial.n * sizeof(B), nullptr));
        } else
            expertHeads(ck, prefix(layer), s.slice, x, y, rows);
        GPU(cudaEventRecord(s.consumed.ev, nullptr));
        if (more && &slot(next) == &s)
            stage(next);
        if (first)
            GPU(cudaStreamSynchronize(nullptr));
    }
};

// A persistent thread keeps the secondary GPU's stream and cuBLAS handle
// alive across layers. Only the split and merged activations cross devices.
struct Worker {
    std::mutex mutex;
    std::condition_variable cv;
    bool stop = false;
    std::packaged_task<void()> task;
    std::unique_ptr<Shard> shard;
    std::thread worker;
    Worker()
        : worker([this] {
              std::unique_lock lock(mutex);
              for (;;) {
                  cv.wait(lock, [&] { return stop || task.valid(); });
                  if (!task.valid())
                      break;
                  auto fn = std::move(task);
                  lock.unlock();
                  fn();
                  lock.lock();
              }
              shard.reset();
          }) {}
    std::future<void> submit(std::function<void()> fn) {
        std::lock_guard lock(mutex);
        require(!task.valid(), "busy expert worker");
        task = std::packaged_task<void()>(std::move(fn));
        auto result = task.get_future();
        cv.notify_one();
        return result;
    }
    ~Worker() {
        {
            std::lock_guard lock(mutex);
            stop = true;
        }
        cv.notify_one();
        worker.join();
    }
};
int physicalCores() {
    cpu_set_t mask;
    int limit = 256;
    std::set<string> cores;
    if (sched_getaffinity(0, sizeof(mask), &mask) == 0) {
        limit = std::min(limit, CPU_COUNT(&mask));
        for (int i = 0; i < CPU_SETSIZE; ++i) {
            if (!CPU_ISSET(i, &mask))
                continue;
            std::ifstream file("/sys/devices/system/cpu/cpu" + std::to_string(i) +
                               "/topology/thread_siblings_list");
            string s;
            if (file >> s)
                cores.insert(s);
        }
    }
    long long quota, period;
    auto cap = [&] {
        if (quota > 0 && period > 0)
            limit = std::min<long long>(limit, std::max(1LL, quota / period));
    };
    if (std::ifstream("/sys/fs/cgroup/cpu.max") >> quota >> period)
        cap();
    if ((std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_quota_us") >> quota) &&
        (std::ifstream("/sys/fs/cgroup/cpu/cpu.cfs_period_us") >> period))
        cap();
    return std::min(limit, cores.empty() ? 32 : int(cores.size()));
}
bool cpuSupported() {
#ifdef MAGI_CPU_BF16
    return __builtin_cpu_supports("avx512bf16") && __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("fma");
#else
    return false;
#endif
}
// Run one real routed head on both devices. The sample is deliberately
// discarded so every layer of this request uses the same head partition.
int tune(const Checkpoint &ck, const Options &o, int rows, const B *x, Worker &worker, HostBatch &batch) {
    auto start = Clock::now();
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    size_t reserve = workspaceBytes(rows);
    double cacheHeads = o.steps > 1 && free > reserve ? double(free - reserve) / perHead / layers : 0.;
    Slot bank;
    bank.bytes = Buf<U>(perHead);
    Buf<B> scratch(size_t(rows) * width);
    auto evaluate = [](auto fn) {
        auto t = Clock::now();
        fn();
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    };
    auto upload = [&] {
        uploadHeads(ck, 0, heads - 1, 1, bank, nullptr, nullptr);
        GPU(cudaStreamSynchronize(nullptr));
    };
    auto device = [&] {
        expertHeads(ck, prefix(0), bank.slice, x, scratch.p, rows);
        GPU(cudaStreamSynchronize(nullptr));
    };
    auto routes = [&] {
        routeHost(ck, prefix(0), x, batch);
        size_t pitch = width * sizeof(B);
        GPU(cudaMemcpy2D(scratch.p, pitch, batch.output.data(), pitch, pitch, rows, cudaMemcpyHostToDevice));
        GPU(cudaStreamSynchronize(nullptr));
    };
    auto host = [&] { batch.compute(ck, prefix(0)); };
    upload();
    device();
    routes();
    worker.submit(host).get();
    HeadCost costs{};
    std::array<double, 3> cpu, gpu, link, route;
    for (int i = 0; i < 3; i++) {
        link[i] = evaluate(upload);
        route[i] = evaluate(routes);
        auto done = worker.submit([&] { cpu[i] = evaluate(host); });
        try {
            gpu[i] = evaluate(device);
        } catch (...) {
            done.wait();
            throw;
        }
        done.get();
    }
    auto median = [](auto a) {
        std::sort(a.begin(), a.end());
        return a[1];
    };
    costs = {median(cpu), median(gpu), median(link), median(route)};
    int h = costs.choose(o.expertGpus, cacheHeads);
    fprintf(stderr,
            "auto rows %d threads %d CPU %.3f GPU %.3f transfer %.3f ms/head (%.2f GB/s) routing+return %.3f "
            "ms/head, cpu-heads %d, probe %.3f s\n",
            rows, o.cpuThreads, costs.cpu, costs.gpu, costs.link, double(perHead) / 1e6 / costs.link, costs.route,
            h, std::chrono::duration<double>(Clock::now() - start).count());
    return h;
}
} // namespace
void validatePlacement(const Options &o) {
    int devices = 0;
    GPU(cudaGetDeviceCount(&devices));
    require(o.device >= 0 && o.device < devices && o.expertGpus >= 1 && o.expertGpus <= devices - o.device &&
                heads % o.expertGpus == 0,
            "expert GPU count must divide 16 and fit the visible devices");
    require(o.cpuHeads >= 0 && o.cpuHeads <= heads && (heads - o.cpuHeads) % o.expertGpus == 0 &&
                (o.cpuHeads < heads || o.expertGpus == 1),
            "invalid CPU/GPU expert head split");
    if (!o.cpuHeads && !o.autoHeads)
        return;
    require(o.cpuThreads >= 0 && o.cpuThreads <= 256, "--cpu-threads must be 0..256");
    if (!o.autoHeads)
        require(cpuSupported(), "CPU experts require x86-64, GCC 12+, OpenMP and AVX-512 BF16, VL, BW and FMA");
}

static void cacheBackbone(Checkpoint &ck, const Options &o, int rows) {
    size_t free, total;
    GPU(cudaMemGetInfo(&free, &total));
    size_t reserved = workspaceBytes(rows) + 2 * perHead * ((heads - o.cpuHeads) / o.expertGpus);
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
    const Checkpoint &weights;
    int rows;
    std::unique_ptr<HostBatch> host;
    std::unique_ptr<Worker> cpu;
    Registrations pinned;
    std::unique_ptr<Shard> primary;
    vector<Buf<B>> received;
    vector<std::unique_ptr<Worker>> workers;
    bool splitAttention = false, streaming = false;
    int steps;
    Impl(Checkpoint &ck, Options o, int rows) : weights(ck), rows(rows), steps(o.steps) {
        validatePlacement(o);
        if (!o.cpuThreads)
            o.cpuThreads = o.autoHeads ? physicalCores() : 32;
        size_t budget = hostBudget();
        streaming = o.streamWeights || (budget && budget < layers * heads * perHead + 16 * GiB);
        o.streamWeights = streaming;
        if (streaming)
            fprintf(stderr, "streaming weights, available host %.2f GiB, 32 MiB staging per expert GPU\n",
                    double(budget) / GiB);
        if (!streaming && o.cpuHeads < heads)
            pinned.prepare(ck, o.device, o.steps);
        cacheBackbone(ck, o, rows);

        if (o.autoHeads) {
            if (!streaming && cpuSupported() && o.expertGpus < heads) {
                pending = o;
                cpu = std::make_unique<Worker>();
                return;
            }
            fprintf(stderr, "auto cpu-heads 0 (%s)\n", streaming ? "streaming weights" : "CPU split unavailable");
        }
        configure(o);
    }
    std::optional<Options> pending;
    void configure(const Options &o) {
        auto &ck = weights;
        if (o.cpuHeads) {
            if (!cpu)
                cpu = std::make_unique<Worker>();
            if (host)
                host->resize(o.cpuHeads);
            else
                host = std::make_unique<HostBatch>(rows, o.cpuHeads, o.cpuThreads);
            fprintf(stderr, "CPU heads [%d,16), %d threads, AVX-512 BF16\n", heads - o.cpuHeads, o.cpuThreads);
        }
        if (o.cpuHeads == heads)
            return;
        splitAttention = rows >= 12288 && o.expertGpus > 1 && o.expertGpus <= 8;
        for (int rank = 1; rank < o.expertGpus; rank++) {
            int a = 0, b = 0;
            GPU(cudaDeviceCanAccessPeer(&a, o.device, o.device + rank));
            GPU(cudaDeviceCanAccessPeer(&b, o.device + rank, o.device));
            splitAttention &= a && b;
            auto &w = workers.emplace_back(std::make_unique<Worker>());
            w->submit([&, rank] { w->shard = std::make_unique<Shard>(ck, o, rank, rows); }).get();
            received.emplace_back(size_t(rows) * width * ((heads - o.cpuHeads) / o.expertGpus));
        }
        primary = std::make_unique<Shard>(ck, o, 0, rows);
    }
    template <typename F> void parallel(F fn) {
        GPU(cudaStreamSynchronize(nullptr));
        vector<std::future<void>> ready;
        ready.reserve(workers.size());
        std::exception_ptr error;
        try {
            for (size_t j = 0; j < workers.size(); j++)
                ready.emplace_back(workers[j]->submit([this, j, &fn] { fn(*workers[j]->shard, j + 1); }));
            fn(*primary, 0);
        } catch (...) {
            error = std::current_exception();
        }
        for (auto &r : ready)
            try {
                r.get();
            } catch (...) {
                error = std::current_exception();
            }
        if (error)
            std::rethrow_exception(error);
    }
    void run(int l, const B *x, B *y) {
        if (pending) {
            auto o = *pending;
            pending.reset();
            require(l == 0, "auto placement expects first MoE layer");
            host = std::make_unique<HostBatch>(rows, 1, o.cpuThreads);
            o.cpuHeads = tune(weights, o, rows, x, *cpu, *host);
            if (!o.cpuHeads) {
                host.reset();
                cpu.reset();
            }
            GPU(cudaStreamSynchronize(nullptr));
            configure(o);
        }
        if (!host)
            return gpu(l, x, y);
        routeHost(weights, prefix(l), x, *host);
        auto done = cpu->submit([this, l] {
            auto p = prefix(l);
            // On cold weights, let the kernel perform sequential readahead
            // before OpenMP begins dynamically scheduled random tile reads.
            if (pinned.ranges.size() < layers) {
                static const size_t page = sysconf(_SC_PAGESIZE);
                for (auto suffix : expertMatrices) {
                    auto &t = weights.at(p + suffix);
                    size_t bytes = t.bytes / heads * host->heads;
                    auto end = uintptr_t(t.data + t.bytes), begin = (end - bytes) / page * page;
#ifdef MADV_POPULATE_READ
                    if (!madvise(reinterpret_cast<void *>(begin), end - begin, MADV_POPULATE_READ))
                        continue;
#endif
                    madvise(reinterpret_cast<void *>(begin), end - begin, MADV_WILLNEED);
                }
            }
            host->compute(weights, p);
        });
        try {
            if (primary)
                gpu(l, x, y);
        } catch (...) {
            done.wait();
            throw;
        }
        done.get();
        if (streaming)
            for (auto suffix : expertMatrices)
                weights.at(prefix(l) + suffix).releasePages();
        size_t pitch = host->heads * width * sizeof(B);
        GPU(cudaMemcpy2D(y + (heads - host->heads) * width, heads * width * sizeof(B), host->output.data(), pitch,
                         pitch, rows, cudaMemcpyHostToDevice));
    }
    void gpu(int l, const B *x, B *y) {
        if (workers.empty())
            return primary->run(l, x, y, steps);
        parallel([&](Shard &s, int rank) { s.run(l, x, rank ? received[rank - 1].p : y, steps); });
        const size_t stride = width * primary->n;
        for (size_t j = 0; j < workers.size(); ++j)
            GPU(cudaMemcpy2DAsync(y + (j + 1) * stride, heads * width * sizeof(B), received[j].p,
                                  stride * sizeof(B), stride * sizeof(B), primary->rows,
                                  cudaMemcpyDeviceToDevice));
    }
    // Split whole GQA groups so each local head sees every key/value row.
    // The batch/sequence axis stays intact, including non-tile-aligned tails.
    void attend(B *qkv, B *y, float *lse) {
        int n = rows;
        if (!splitAttention)
            return attention(qkv, qkv + 8192, qkv + 9216, y, lse, n, 64, 8, 10240);
        int parts = workers.size() + 1, q = 8192 / parts, kv = 1024 / parts, stride = q + 2 * kv;
        size_t act = size_t(n) * q, logits = act / 128;
        Buf<B> packed(size_t(n) * stride * (parts - 1)), out(act * parts);
        Buf<float> logsum(logits * parts);
        for (int rank = 1; rank < parts; ++rank) {
            B *buf = packed.p + size_t(rank - 1) * n * stride;
            auto pack = [&](int start, int target, int dim) {
                GPU(cudaMemcpy2DAsync(buf + target, stride * sizeof(B), qkv + start + rank * dim,
                                      10240 * sizeof(B), dim * sizeof(B), n, cudaMemcpyDeviceToDevice));
            };
            pack(0, 0, q);
            pack(8192, q, kv);
            pack(9216, q + kv, kv);
        }
        parallel([&](Shard &s, int rank) {
            if (!rank)
                return attention(qkv, qkv + 8192, qkv + 9216, out.p, logsum.p, n, 64 / parts, 8 / parts, 10240);
            Buf<B> data(size_t(n) * stride), z(act);
            Buf<float> denom(logits);
            // A default-stream peer copy can wait on the primary GPU's
            // attention kernel, serializing otherwise independent head groups.
            GPU(cudaStreamSynchronize(nullptr));
            GPU(cudaMemcpyPeerAsync(data.p, s.device, packed.p + size_t(rank - 1) * data.n, s.owner,
                                    data.n * sizeof(B), s.peer.stream));
            GPU(cudaStreamSynchronize(s.peer.stream));
            attention(data.p, data.p + q, data.p + q + kv, z.p, denom.p, n, 64 / parts, 8 / parts, stride);
            GPU(cudaMemcpyPeerAsync(out.p + act * rank, s.owner, z.p, s.device, act * sizeof(B)));
            GPU(cudaMemcpyPeerAsync(logsum.p + logits * rank, s.owner, denom.p, s.device,
                                    logits * sizeof(float)));
            GPU(cudaStreamSynchronize(nullptr));
        });
        for (int rank = 0; rank < parts; ++rank) {
            GPU(cudaMemcpy2DAsync(y + rank * q, 8192 * sizeof(B), out.p + rank * act, q * sizeof(B),
                                  q * sizeof(B), n, cudaMemcpyDeviceToDevice));
            GPU(cudaMemcpy2DAsync(lse + rank * (q / 128), 64 * sizeof(float), logsum.p + rank * logits,
                                  q / 128 * sizeof(float), q / 128 * sizeof(float), n, cudaMemcpyDeviceToDevice));
        }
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
