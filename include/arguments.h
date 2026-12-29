#pragma once
#include "magi.h"
#include <sstream>
#include <type_traits>

namespace magi::cli {
constexpr const char *engineHelp =
    "--device 0 --stream-weights";

template <class T> T number(const string &s) {
    std::istringstream in(s);
    T value{};
    require(!(std::is_unsigned_v<T> && s.find('-') != string::npos) && bool(in >> value) && in.eof(),
            "invalid number " + s);
    return value;
}

// Both programs accept the same model and placement options. The caller
// handles only its own options. Return false when help was requested.
template <class F> bool parse(int argc, char **argv, Options &o, F extra) {
    for (int i = 1; i < argc; i++) {
        string k = argv[i];
        if (k == "--help" || k == "-h")
            return false;
        if (k == "--stream-weights") {
            o.streamWeights = true;
            continue;
        }
        require(++i < argc, "missing value for " + k);
        string v = argv[i];
        if (k == "--model")
            o.path = v;
        else if (k == "--device")
            o.device = number<int>(v);
        else
            extra(k, v);
    }
    return true;
}
} // namespace magi::cli
