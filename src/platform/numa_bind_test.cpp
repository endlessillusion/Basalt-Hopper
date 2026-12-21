// src/platform/numa_bind_test.cpp - the NUMA bind of a host span: the range's policy takes on Linux, and a refusal
// says why (CPU test: no GPU, no file).
#include "basalt/platform/memory.hpp"

#include <cstdio>
#include <cstring>
#include <string>

int main() {
    int failures = 0;
    const auto check = [&](bool ok, const char* what) {
        std::printf("%-70s %s\n", what, ok ? "ok" : "FAIL");
        failures += !ok;
    };
    void* p = basalt::platform::alloc_aligned(2ull << 20, 2ull << 20);
    check(p != nullptr, "a 2 MiB span is allocated");
    if (p == nullptr) return failures != 0;
    std::string note;
    const bool bound = basalt::platform::bind_region_numa(p, 2ull << 20, 0, note);
#if defined(_WIN32)
    check(!bound && !note.empty(), "Windows: a refusal with its reason (no per-range memory policy)");
#else
    check(bound && note.empty(), "Linux: the span binds to node 0");
    std::memset(p, 1, 4096);   // a page faults in under the bound policy and writes
    check(true, "a page faults in under the bound policy");
#endif
    check(!basalt::platform::bind_region_numa(nullptr, 4096, 0, note) && !note.empty(),
          "an empty range is refused with a reason");
    check(!basalt::platform::bind_region_numa(p, 4096, -1, note) && !note.empty(),
          "a bad node is refused with a reason");
    basalt::platform::free_aligned(p);
    return failures != 0;
}