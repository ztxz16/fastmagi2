#include "magi.h"
#include "../src/disk_reader.h"
#include <iostream>
#include <cmath>
#include <algorithm>

namespace {
void testStreaming() {
    using namespace magi;
    // Start mid-sector, cross several DMA buffers and end exactly at EOF.
    constexpr size_t prefix = 137, stride = stream::MiB / 2, experts = 26;
    vector<U> input(prefix + stride * experts);
    for (size_t i = 0; i < input.size(); ++i)
        input[i] = U(i * 73 + i / stride);
    auto closeFile = [](FILE *f) { fclose(f); };
    std::unique_ptr<FILE, decltype(closeFile)> file(tmpfile(), closeFile);
    require(file && fwrite(input.data(), 1, input.size(), file.get()) == input.size() && fflush(file.get()) == 0,
            "create test expert shard");
    Tensor t;
    t.file = {input.data(), [](void *) {}};
    t.path = "/proc/self/fd/" + std::to_string(fileno(file.get()));
    t.data = reinterpret_cast<const char *>(input.data()) + prefix;
    t.bytes = input.size() - prefix;
    Buf<U> dst(t.bytes);
    auto disk = std::make_unique<stream::DiskReader>(0, 2);
    disk->capacity = 3 * stride;
    auto upload = [&](const ExpertUse *missing = nullptr) {
        auto batch = disk->begin(0, false, missing);
        disk->copy(batch, t, 0, t.bytes, dst.p, 0, stride);
        disk->flush(batch, nullptr);
        GPU(cudaDeviceSynchronize());
    };
    auto verify = [&] {
        auto result = dst.host();
        require(std::equal(result.begin(), result.end(), input.begin() + prefix), "expert byte mismatch");
    };
    GPU(cudaDeviceSynchronize());
    upload();
    verify();
    require(disk->diskBytes == t.bytes && !disk->ramBytes, "cold expert reads");
    // Exercise the buffered fallback and deliberately predict only half the experts.
    disk->files.at(t.path).fallback = true;
    dst.clear();
    GPU(cudaDeviceSynchronize());
    ExpertUse predicted{}, exact{}, missing{};
    for (size_t i = 0; i < experts; ++i)
        predicted[i] = i % 2;
    auto &bank = disk->banks[0];
    require(bank.observe(predicted, experts, true) == experts / 2 && bank.sparse, "sparse prediction");
    upload();
    exact.fill(1);
    require(bank.missing(exact, missing, experts) == experts / 2, "repair count");
    upload(&missing);
    verify();
    size_t cached = bank.ready ? disk->capacity : 0;
    require(disk->diskBytes + cached == 2 * t.bytes && disk->ramBytes == cached, "cache and repair accounting");
    // A pressure event must discard the old prefix and prevent further growth.
    disk->reservePrefix(bank, 0);
    require(!bank.bytes && !bank.ready && disk->stopGrowing, "RAM pressure");
    disk->reservePrefix(bank, 64 * stream::GiB);
    require(!bank.bytes, "unexpected cache regrowth");
    bank.observe(exact, experts, true);
    require(!bank.sparse, "dense fallback");
    dst.clear();
    GPU(cudaDeviceSynchronize());
    upload();
    verify();
    require(disk->diskBytes + cached == 3 * t.bytes && disk->ramBytes == cached, "evicted prefix reread");
}
} // namespace

int main(int argc, char **argv) try {
    using namespace magi;
    Options o;
    o.fps = 25;
    o.seconds = 10;
    o.width = 1280;
    o.height = 720;
    Layout l(o, 64);
    require(l.frames == 63 && l.outputFrames() == 250 && l.video() == 226800 && l.audio == 431, "geometry");
    DeviceSession session(0);
    selftest();
    testAttention();
    testStreaming();
    std::cout << "NVFP4, router, QK, GQA and streamed expert transfers passed" << std::endl;
    if (argc > 1) {
        o.width = 128;
        o.height = 96;
        o.seconds = 1.25;
        Layout test(o, 10);
        auto ref = encodeImage(argv[1], test, vector<unsigned char>(128 * 96 * 3, 128));
        double norm = 0;
        for (float a : ref)
            norm += double(a) * a;
        require(ref.size() == 8 * 6 * 48 && std::isfinite(norm) && norm > 0, "image encoding");
        std::cout << "first frame latent RMS " << std::sqrt(norm / ref.size()) << std::endl;
        auto v = decodeVideo(argv[1], test, vector<float>(test.video() * 48));
        require(v.size() == size_t(test.outputFrames()) * 128 * 96 * 3, "rgb size");
        auto mm = std::minmax_element(v.begin(), v.end());
        std::cout << "frames " << test.outputFrames() << " range " << int(*mm.first) << ".." << int(*mm.second)
                  << std::endl;
        require(*mm.first != *mm.second, "constant RGB");
        auto pcm = decodeAudio(argv[1], test, vector<float>(test.audio * 64));
        double energy = 0;
        for (float f : pcm)
            energy += double(f) * f;
        require(energy > 0 && std::isfinite(energy), "bad audio");
        std::cout << "audio samples " << pcm.size() / 2 << " RMS " << std::sqrt(energy / pcm.size()) << std::endl;
        if (argc > 2) {
            o.output = argv[2];
            writeVideo(o, test, v, pcm);
        }
        auto x = encode(fs::path(argv[1]) / "text_encoder", "A red bird flies over a lake.");
        double s = 0;
        for (auto v : x)
            s += double(v) * v;
        std::cout << "text rows " << x.size() / 5120 << " RMS " << std::sqrt(s / x.size()) << std::endl;
        require(s > 0 && std::isfinite(s), "bad encoder output");
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 1;
}
