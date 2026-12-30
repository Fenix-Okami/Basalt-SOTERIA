// tests/models/qwen35/minicpmo_picker_test.cpp - what a live MiniCPM-o reply may hold: no control token of the input and no
// speech padding, whatever their scores; the end of a second at the model's own odds; a word already said after an equal
// one; and otherwise the words inside the top-p set of the scores over the temperature, at those odds.
#include "models/qwen35/minicpmo/picker.hpp"

#include <cmath>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

using namespace basalt::minicpmo;

namespace {

int failures = 0;
void check(bool ok, const std::string& what) {
    std::printf("%s %s\n", ok ? "ok  " : "FAIL", what.c_str());
    if (!ok) ++failures;
}

int32_t pick(Picker& picker, std::initializer_list<std::pair<int, float>> scores) {
    std::vector<float> logits(248168, -std::numeric_limits<float>::infinity());
    for (const auto& [id, score] : scores) logits[id] = score;
    return picker.pick(logits);
}

}  // namespace

int main() {
    constexpr int a = 1000, b = 2000, c = 3000;
    Picker one;
    check(pick(one, {{kSpeechPad, 30.0f}, {kListen, 31.0f}, {kSpeak, 32.0f}, {kFirstSlot, 33.0f}, {248167, 34.0f}, {a, 5.0f}}) == a,
          "a word below every token a reply cannot hold");
    check(pick(one, {{kChunkEnd, 30.0f}, {a, 5.0f}}) == kChunkEnd, "the end of the second");
    check(pick(one, {{kTurnEnd, 30.0f}, {a, 5.0f}}) == kTurnEnd, "the end of the turn");
    check(pick(one, {{a, 20.0f}, {b, 20.0f}}) == b, "a word already said comes after an equal one");

    // Scores of 0, -0.7 and -2.1 give the weights 1, e^-1.05 and e^-3 (the second word's penalty is 1.05, the third is never
    // said): the first two hold 0.96 of them, so the third is cut. The end is drawn before that, without the temperature.
    Picker many;
    std::map<int, double> got;
    constexpr int draws = 2000;
    for (int i = 0; i < draws; ++i) got[pick(many, {{kChunkEnd, -1.0f}, {a, 0.0f}, {b, -0.7f}, {c, -2.1f}})] += 1.0 / draws;
    const double end = std::exp(-1.0) / (1 + std::exp(-0.7) + std::exp(-2.1) + std::exp(-1.0));
    const double first = (1 - end) / (1 + std::exp(-1.05));
    check(std::abs(got[kChunkEnd] - end) < 0.03, "the end's odds: " + std::to_string(got[kChunkEnd]) + " for " + std::to_string(end));
    check(std::abs(got[a] - first) < 0.03, "the first word's odds: " + std::to_string(got[a]) + " for " + std::to_string(first));
    check(got[c] == 0, "a word past the top-p set");
    return failures ? 1 : 0;
}
