// Link the real Image and H3 loaders to a CPU-only AscendCL test double.
// Failed selection and partial binding must not become a successful cache hit.
#include "qwen_tts/cp_cann_symbols.h"
#include "qwen_image21/qimg21_aiv_runtime.h"
#include "minimax_h3/h3_aiv_runtime.h"
#include "minimax_h3/h3_dec_runtime.h"
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstdio>
#include <mutex>
#include <thread>
#include <vector>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "failed at %d: %s\n", __LINE__, #x); std::abort(); } } while (0)

CannSyms g_cann;

namespace {
thread_local int active = -1;
thread_local bool reject_device = false, reject_symbol = false, batch = false;
std::array<std::atomic<int>, 8> loads{}, releases{}, symbols{};
int storage[8];
std::mutex mu;
std::condition_variable cv;
int arrived = 0;

aclError select_device(int32_t id) {
    if (reject_device) return 1;
    CHECK(id >= 0 && id < 8);
    active = id;
    return ACL_SUCCESS;
}

aclError load(const void*, size_t len, const void*, void** handle) {
    CHECK(active >= 0 && active < 8 && len > 0);
    ++loads[active];
    if (batch) {
        std::unique_lock<std::mutex> lock(mu);
        ++arrived;
        cv.notify_all();
        CHECK(cv.wait_for(lock, std::chrono::seconds(8), [] { return arrived == 8; }));
    }
    *handle = &storage[active];
    return ACL_SUCCESS;
}

aclError lookup(const void* bin, const char*, void** result) {
    CHECK(bin == &storage[active]);
    if (++symbols[active] == 4 && reject_symbol) return 1;
    *result = &storage[active];
    return ACL_SUCCESS;
}

aclError unload(void* handle) {
    CHECK(handle == &storage[active]);
    ++releases[active];
    return ACL_SUCCESS;
}

aclError unexpected(void*, uint32_t, aclrtStream, void*, void*, size_t, void*, size_t) {
    std::abort();
}

template <class T> void exercise(const char* family, int expected) {
    for (int d = 0; d < 8; ++d) {
        loads[d] = releases[d] = symbols[d] = 0;
    }
    arrived = 0;
    active = 0;
    auto& slot = T::for_device(2);
    CHECK(!slot.ensure_loaded(3));
    CHECK(!T::for_device(16).ensure_loaded(16));
    CHECK(!T::for_device(0).is_ready());
    reject_device = true;
    CHECK(!slot.ensure_loaded(2) && !slot.is_ready() && loads[2] == 0);
    reject_device = false;
    reject_symbol = true;
    CHECK(!slot.ensure_loaded(2) && !slot.is_ready());
    CHECK(loads[2] == 1 && releases[2] == 1 && symbols[2] == 4);
    reject_symbol = false;
    std::vector<std::thread> threads;
    for (int i = 0; i < 32; ++i) {
        threads.emplace_back([d = i % 8] {
            batch = true;
            active = d;
            auto& runtime = T::for_device(d);
            CHECK(runtime.ensure_loaded(d) && runtime.is_ready());
            CHECK(runtime.ensure_loaded(d));
        });
    }
    for (auto& worker : threads) worker.join();
    for (int d = 0; d < 8; ++d) {
        CHECK(loads[d] == 1 + (d == 2));
        CHECK(symbols[d] == expected + (d == 2 ? 4 : 0));
        CHECK(releases[d] == (d == 2));
    }
    CHECK(!T::for_device(16).is_ready());
    std::printf("PASS %s 8 devices 32 callers %d symbols/device\n", family, expected);
}
} // namespace

bool cp_cann_load_symbols() { return true; }
extern "C" aclError aclrtGetDevice(int32_t* id) {
    *id = active;
    return active >= 0 ? ACL_SUCCESS : 1;
}

int main() {
    g_cann.aclrtSetDevice = select_device;
    g_cann.aclrtBinaryLoadFromData = load;
    g_cann.aclrtBinaryGetFunction = lookup;
    g_cann.aclrtBinaryUnLoad = unload;
    g_cann.aclrtLaunchKernelWithHostArgs = unexpected;
    exercise<qimg21::Qimg21AivRuntime>("Qwen Image", 13);
    exercise<h3::H3AivRuntime>("H3", 22);
    exercise<h3::H3DecRuntime>("H3 decoder", 15);
    active = -1;
    CHECK(!qimg21::Qimg21AivRuntime::instance().is_ready());
    active = 6;
    CHECK(&qimg21::Qimg21AivRuntime::instance() == &qimg21::Qimg21AivRuntime::for_device(6));
}
