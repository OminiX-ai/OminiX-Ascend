#include "../qwen_image21/weight_load_barrier.h"
#include <atomic>
#include <cassert>
#include <thread>
#include <vector>

static void exercise(int ranks, int fail_at, int rank) {
    qimg21::WeightLoadBarrier group(ranks);
    std::atomic<int> prepared{0};
    std::vector<int> completed(ranks);
    std::vector<std::thread> workers;
    constexpr int rounds = 256;
    for (int i = 0; i < ranks; ++i) {
        workers.emplace_back([&, i]() {
            for (int r = 0; r < rounds; ++r) {
                if (i == rank && r == fail_at) {
                    group.cancel();
                    break;
                }
                ++prepared;
                if (!group.arrive()) break;
                assert(prepared >= (r + 1) * ranks);
                ++completed[i];
            }
        });
    }
    for (auto &t : workers) t.join();
    for (int n : completed) assert(n == (fail_at < 0 ? rounds : fail_at));
    if (fail_at >= 0) assert(!group.arrive());
}

int main() {
    for (int ranks : {2, 4, 8}) {
        exercise(ranks, -1, -1);
        for (int worker = 0; worker < ranks; ++worker) {
            for (int at : {0, 1, 73, 255}) exercise(ranks, at, worker);
        }
    }
}
