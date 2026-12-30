#include "picker.hpp"

#include "tools/omni/o5-sampling.h"

#include <algorithm>
#include <deque>
#include <limits>
#include <random>
#include <set>

namespace basalt::minicpmo {
namespace {
constexpr float kTemperature = 0.7f, kTopP = 0.8f, kRepetition = 1.05f;
constexpr int kTopK = 100;
constexpr size_t kWindow = 512;
}  // namespace

struct Picker::State {
    std::mt19937 rng{42};   // the same input gives the same reply
    std::deque<int32_t> said;
};

Picker::Picker() : state_(std::make_unique<State>()) {}
Picker::~Picker() = default;

int32_t Picker::pick(std::vector<float>& logits) {
    namespace rules = omni::o5_sampling;   // OpenBMB's own helpers
    auto& [rng, said] = *state_;
    constexpr float banned = -std::numeric_limits<float>::infinity();
    std::fill(logits.begin() + kFirstSlot, logits.end(), banned);
    logits[kListen] = logits[kSpeak] = banned;
    if (rules::draw_selects(logits, kChunkEnd, rng)) return kChunkEnd;
    logits[kChunkEnd] = logits[kSpeechPad] = banned;
    for (int32_t id : std::set<int32_t>(said.begin(), said.end())) {
        float& v = logits[id];
        v = v > 0 ? v / kRepetition : v * kRepetition;
    }

    const std::vector<int> ids = rules::rank_candidates(logits, kTopK);
    std::vector<float> weights;
    double total = 0;
    for (int id : ids) {
        weights.push_back(rules::mass(logits[id] / kTemperature, logits[ids[0]] / kTemperature));
        total += weights.back();
    }
    size_t keep = 0;
    for (double held = 0; keep < ids.size() && (keep == 0 || held / total <= kTopP); ++keep) held += weights[keep];
    weights.resize(keep);
    const int32_t id = ids[rules::multinomial(weights, rng)];
    if (id < kFirstControl) {   // control tokens stay out of the repetition window
        said.push_back(id);
        if (said.size() > kWindow) said.pop_front();
    }
    return id;
}

}  // namespace basalt::minicpmo
