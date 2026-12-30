// Picks the tokens of a live reply by the rules of OpenBMB's duplex decoder. The shared sampler does not fit: here the
// end of a second is drawn on its own first, and top-p follows the temperature.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

namespace basalt::minicpmo {

constexpr int kListen = 248102, kSpeak = 248103, kInterrupt = 248104;
constexpr int kChunkEnd = 248114, kSpeechEnd = 248116, kSpeechPad = 248117, kTurnEnd = 248143;
constexpr int kFirstControl = 248044;   // every added token follows the ordinary words
constexpr int kFirstSlot = 248144;      // from here on only the input holds them: slots, events, tool calls

class Picker {
public:
    Picker();
    ~Picker();
    /// The token after `logits`, never one a reply cannot hold. Changes `logits`.
    int32_t pick(std::vector<float>& logits);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace basalt::minicpmo
