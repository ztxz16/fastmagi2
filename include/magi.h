#pragma once
#include <filesystem>
#include <memory>
#include <string>
#include <vector>
#include <map>
#include <functional>
#include <stdexcept>
#include <cstdio>
#include <cstdint>
namespace magi {
namespace fs = std::filesystem;
using std::string;
using std::vector;
inline void require(bool ok, const string &s) {
    if (!ok)
        throw std::runtime_error(s);
}
struct Tensor {
    std::shared_ptr<void> file;
    const char *data = nullptr;
    vector<int> shape;
    string type;
    size_t bytes = 0;
    std::shared_ptr<void> resident;
    fs::path path;
    void releasePages() const;
    void check(string dtype, size_t num) const;
};
struct Checkpoint {
    std::map<string, Tensor> table;
    void load(const fs::path &path);
    void index(const fs::path &folder);
    const Tensor &at(const string &name) const;
    bool has(const string &name) const { return table.count(name) > 0; }
};
struct Options {
    string path, prompt, image, output = "clip.mp4";
    int width = 896, height = 512, steps = 16, device = 0;
    double seconds = 5, fps = 12.5;
    uint64_t seed = 42;
    std::function<void(const string &, int)> progress;
};
struct Layout {
    int width, height, frames, audio, text, tail;
    double fps;
    Layout(const Options &, int tokens);
    int video() const { return frames * height * width; }
    int total() const { return video() + audio + text; }
    int outputFrames() const { return 1 + 4 * (frames - 1) + tail; }
    vector<float> angles() const;
};
Checkpoint loadVae(const fs::path &, bool);
} // namespace magi
