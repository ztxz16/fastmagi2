// Host-side tests need neither CUDA devices nor model files.
#include "arguments.h"
#include "placement.h"
#include <iostream>
using namespace magi;
namespace {
Options parse(vector<string> args) {
    vector<char *> argv;
    for (auto &arg : args)
        argv.push_back(arg.data());
    Options o;
    cli::parse(int(argv.size()), argv.data(), o,
               [](const string &flag, const string &) { throw std::runtime_error("unknown option " + flag); });
    return o;
}
void reject(vector<string> args) {
    try {
        parse(std::move(args));
    } catch (const std::runtime_error &) {
        return;
    }
    throw std::runtime_error("invalid argument was accepted");
}
} // namespace
int main() try {
    auto o = parse({"test", "--model", "example", "--device", "1", "--expert-gpus", "2", "--cpu-heads", "auto",
                    "--cpu-threads", "8", "--stream-weights"});
    require(o.path == "example" && o.device == 1 && o.expertGpus == 2 && o.autoHeads && o.cpuThreads == 8 &&
                o.streamWeights,
            "common options");
    auto manual = parse({"test", "--cpu-heads", "4"});
    require(!manual.autoHeads && manual.cpuHeads == 4 && !manual.streamWeights, "manual split");
    reject({"test", "--device", "0oops"});
    reject({"test", "--cpu-heads", "1.5"});
    reject({"test", "--expert-gpus"});
    reject({"test", "--unknown", "42"});
    HeadCost shortClip{12, 5.6, 8.5, .8}, longer{57, 14.8, 8.6, 2.7}, fewCores{78, 5.6, 8.5, .54};
    require(shortClip.choose(1, 3) == 5 && longer.choose(1, 3) == 3, "sequence-dependent split");
    require(fewCores.choose(1, 3) == 0 && HeadCost{0, 1, 1, 1}.choose(1, 3) == 0, "conservative GPU fallback");
    require(HeadCost{12, 5.6, 16, .8}.choose(1, 3) > shortClip.choose(1, 3), "slow PCIe increases CPU share");
    for (int gpus : {2, 4, 8, 16})
        require((16 - shortClip.choose(gpus, 2)) % gpus == 0, "balanced multi-GPU partition");

    return 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 1;
}
