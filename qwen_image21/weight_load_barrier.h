#pragma once

#include <condition_variable>
#include <mutex>

namespace qimg21 {

// A local SP worker can fail while reading a shard or allocating HBM. Keep
// its peers out of the next collective until every participant is ready.
class WeightLoadBarrier {
    const int ranks_;
    std::mutex lock_;
    std::condition_variable wake_;
    int waiting_ = 0;
    int generation_ = 0;
    bool cancelled_ = false;

public:
    explicit WeightLoadBarrier(int ranks) : ranks_(ranks) {}

    bool arrive() {
        std::unique_lock<std::mutex> lock(lock_);
        if (cancelled_) return false;
        const int generation = generation_;
        if (++waiting_ == ranks_) {
            waiting_ = 0;
            ++generation_;
            wake_.notify_all();
            return true;
        }
        wake_.wait(lock, [&] { return generation != generation_ || cancelled_; });
        // Complete an already released collective even if a peer has
        // since failed in the preparation for the next one.
        return generation != generation_;
    }

    void cancel() {
        std::lock_guard<std::mutex> lock(lock_);
        cancelled_ = true;
        wake_.notify_all();
    }
};

} // namespace qimg21
