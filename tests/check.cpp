#include "magi.h"
#include <iostream>
#include <cmath>
#include <algorithm>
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
    std::cout << "NVFP4, router, QK and GQA passed" << std::endl;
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
