// Live MiniCPM-o 5.5 session. The browser gateway owns the socket. Only bounded binary
// messages cross the child process pipes. The media library never loads an LLM.
#include "realtime.hpp"
#include "media.hpp"
#include "picker.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/clock.hpp"
#include "basalt/platform/system.hpp"
#include "basalt/program/tokenizer.hpp"
#include "dense/session_internal.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace basalt::minicpmo {
namespace {
using Clock = std::chrono::steady_clock;
using Rows = std::vector<float>;
enum Event : uint32_t { Ready = 1, Listen, Text, Audio, Final, Done, Cut };
constexpr float kSpeakAbove = 0.3f;   // OpenBMB's: a new reply starts when speaking is likelier than this
constexpr size_t kUnitTokens = 18;    // a second's words at most
std::FILE* wire = nullptr;
std::mutex writes;

void emit(Event event, uint32_t seq, const void* data = nullptr, uint32_t bytes = 0) {
    std::lock_guard guard(writes);
    const uint32_t header[] = {event, seq, bytes};
    if (std::fwrite(header, sizeof(header), 1, wire) != 1 ||
        (bytes && std::fwrite(data, bytes, 1, wire) != 1) || std::fflush(wire))
        std::_Exit(1);  // parent disconnected, including during audio synthesis
}

void receive(void* p, size_t n) {
    if (n && std::fread(p, 1, n, stdin) != n) throw std::runtime_error("incomplete realtime input");
}

void check(const model::Result& r) {
    if (!r.ok()) throw std::runtime_error(r.message);
}

// Assemble each audio/video unit as a single prefill. Delimiter embeddings come from
// the same BF16 input table as normal decode, cached by ID after the first lookup.
struct Input {
    program::Tokenizer& tok;
    std::ifstream file;
    uint64_t base;
    std::map<int32_t, Rows> cache;
    Rows rows;
    std::vector<int32_t> places;   // each row's {t, h, w}, counted from the first
    int32_t at = 0;                // the next text row's place

    Input(program::Tokenizer& tokenizer, const std::string& path) : tok(tokenizer), file(path, std::ios::binary) {
        GgufFile gg(path);
        const auto* table = gg.find("token_embd.weight");
        if (!table || !file) throw std::runtime_error("missing token embeddings");
        base = gg.data_start() + table->offset;
    }

    void append(const Rows& values) {
        if (values.empty() || values.size() % kWidth) throw std::runtime_error("invalid duplex embedding shape");
        rows.insert(rows.end(), values.begin(), values.end());
        for (size_t i = 0; i < values.size() / kWidth; ++i, ++at) places.insert(places.end(), {at, at, at});
    }
    void token(int32_t id) {
        auto& row = cache[id];
        if (row.empty()) {
            std::array<uint16_t, kWidth> bits;
            file.seekg(base + (uint64_t) id * sizeof(bits));
            if (!file.read(reinterpret_cast<char*>(bits.data()), sizeof(bits)))
                throw std::runtime_error("cannot read a token embedding");
            for (auto b : bits) row.push_back(std::bit_cast<float>((uint32_t) b << 16));
        }
        append(row);
    }
    void text(const std::string& text, bool special = true) {
        std::vector<int32_t> ids;
        std::string error;
        if (!tok.encode(text, special, {}, {}, ids, error)) throw std::runtime_error(error);
        for (auto id : ids) token(id);
    }
    // OpenBMB's places for a frame: one time for all of it, the grid counted from there, the two delimiters just outside
    // its corners. The text goes on past its longer side.
    void picture(const Picture& p) {
        const int32_t corner = at;
        size_t next = places.size();
        text("<image>");
        append(p.rows);
        text("</image>");
        const auto put = [&](int h, int w) {
            places[next++] = corner;
            places[next++] = corner + h;
            places[next++] = corner + w;
        };
        put(-1, -1);
        for (int i = 0; i < p.nx * p.ny; ++i) put(i / p.nx, i % p.nx);
        put(p.ny, p.nx);
        at = corner + std::max(p.nx, p.ny) + 1;
    }
    void prefill(dense::Session& s, int64_t& position) {
        const auto count = rows.size() / kWidth;
        if (position + (int64_t) count + 24 > kLiveContext)
            throw std::runtime_error("duplex context full, start a new session");
        check(s.prefill_placed(rows.data(), (int) count, position, places.data(), at));
        position += (int64_t) count;
        rows.clear();
        places.clear();
        at = 0;
    }
};
}  // namespace

void open_stream() {
    // Keep OpenBMB's stdout diagnostics off the PCM pipe.
    wire = platform::take_stdout();
    if (!wire) throw std::runtime_error("cannot open duplex pipe");
}

void converse(dense::Session& session, program::Tokenizer& tok, Media& media,
              const std::string& model, const std::string& reference) {
    uint32_t length;
    receive(&length, sizeof(length));
    if (length > 2048) throw std::runtime_error("duplex instructions are too long");
    std::string prompt(length, '\0');
    receive(prompt.data(), length);
    media.on_audio([](int unit, const Rows& pcm, bool final) {
        if (!unit) return;  // the rehearsal below
        if (!pcm.empty()) {
            for (float sample : pcm) {
                if (std::isfinite(sample)) continue;
                log::error("basalt minicpmo", "invalid speech sample");
                std::_Exit(2);
            }
            emit(Audio, unit, pcm.data(), (uint32_t) (pcm.size() * sizeof(float)));
        }
        if (final) emit(Final, unit);
    });
    // The speech models' first runs are slow. Make them while the prompt is read, with a reply nobody hears.
    const std::vector<int32_t> words(4);
    const Rows rehearsal(words.size() * kWidth, 1.0f);
    for (const bool final : {false, false, true}) media.unit(0, words, rehearsal, final);

    Input input(tok, model);
    int64_t pos = 0;
    input.text("<|im_start|>system\nStreaming Duplex Conversation! ");
    input.text(prompt.empty() ? "You are a helpful assistant. Give short spoken answers in English." : prompt, false);
    input.text("\n<|audio_start|>");
    input.append(media.reference(reference));
    input.text("<|audio_end|><|im_end|>");
    input.prefill(session, pos);
    emit(Ready, (uint32_t) pos);

    bool speaking = false;
    // Until the first second with sound or a picture there is nothing to reply to. Exact silence, such as a muted
    // microphone, could start a reply all the same: the model then repeats the words of its voice's recording.
    bool opening = true;
    Picker picker;
    Rows logits(tok.vocab_size());
    Rows pcm(16000);
    std::vector<uint8_t> jpeg;
    int turn_units = 0;
    uint32_t header[3];
    while (std::fread(header, sizeof(header), 1, stdin) == 1) {
        const auto [seq, cut, size] = header;
        if (!seq) break;
        if (size > 2 * 1024 * 1024) throw std::runtime_error("oversize video frame");
        receive(pcm.data(), pcm.size() * sizeof(float));
        float peak = 0;
        for (float x : pcm) {
            if (!std::isfinite(x) || std::abs(x) > 4) throw std::runtime_error("invalid input audio");
            peak = std::max(peak, std::abs(x));
        }
        jpeg.resize(size);
        receive(jpeg.data(), size);
        if (media.failed()) throw std::runtime_error("speech synthesis failed");
        const auto start = Clock::now();
        if (cut) {
            media.interrupt();
            if (speaking) input.token(kInterrupt);
            speaking = false;
        }
        input.text("<unit>");
        int video_rows = 0;
        if (size) {
            const Picture frame = media.frame(jpeg);
            video_rows = frame.nx * frame.ny;
            input.text("<user_video_slot>");
            input.picture(frame);
            input.text("</user_video_slot>");
        }
        input.text("<user_audio_slot>");
        input.append(media.listen(pcm));
        input.text("</user_audio_slot>");
        const auto encoded = Clock::now();
        input.prefill(session, pos);
        const auto prefilled = Clock::now();
        const auto decode = [&](int32_t id, float* hidden = nullptr) {
            model::DecodeRequest r;
            r.tokens = &id;
            r.n_tokens = 1;
            r.pos = pos++;
            r.logits = logits.data();
            check(hidden ? session.decode_hidden(r, hidden) : session.decode_window(r));
        };
        // First prediction in an O5 unit is a binary listen/speak decision.
        constexpr int spoken_slot = 248159;
        if (tok.token_bytes(spoken_slot) != "<ai_spoken_slot>" || tok.token_bytes(kListen) != "<|listen|>")
            throw std::runtime_error("incompatible duplex vocabulary");
        decode(spoken_slot);
        const float p = 1.0f / (1.0f + std::exp(logits[kListen] - logits[kSpeak]));
        int stop = kListen;
        if (cut || opening || !(speaking || p > kSpeakAbove)) {
            emit(Listen, seq);
        } else {
            decode(kSpeak);
            std::vector<int32_t> ids;
            Rows hidden;
            std::string text;
            stop = kChunkEnd;
            while (ids.size() < kUnitTokens) {
                const int32_t next = picker.pick(logits);
                if (next == kChunkEnd || next == kSpeechEnd) {
                    stop = next;
                    break;
                }
                if (next == kInterrupt) {
                    media.interrupt();
                    emit(Cut, seq);
                    stop = kListen;
                    break;
                }
                if (!tok.is_special(next)) text += tok.token_bytes(next);
                ids.push_back(next);
                hidden.resize(ids.size() * kWidth);
                decode(next, hidden.data() + hidden.size() - kWidth);
            }
            if (!speaking) turn_units = 0;
            const bool final = ++turn_units >= 32 || stop == kListen || (!ids.empty() && ids.back() == kTurnEnd);
            speaking = !final;
            if (stop != kListen) {
                if (!text.empty()) emit(Text, seq, text.data(), (uint32_t) text.size());
                // also a second without new words: the speech decoder goes on with those it has
                media.unit(seq, ids, hidden, final);
            }
        }
        opening = opening && peak == 0 && !size;
        // Close the unit in the next prefill to avoid three separate GPU launches.
        input.token(stop);
        input.text("</ai_spoken_slot></unit>");
        const auto now = Clock::now();
        auto ms = [](auto dt) { return (int) std::chrono::duration_cast<std::chrono::milliseconds>(dt).count(); };
        log::info("basalt duplex", "unit=%u video=%d encoder=%d prefill=%d decode=%d ms p_speak=%.3f",
                  seq, video_rows, ms(encoded - start), ms(prefilled - encoded), ms(now - prefilled), p);
        const uint32_t stats[] = {(uint32_t) pos, (uint32_t) video_rows, (uint32_t) ms(now - start)};
        emit(Done, seq, stats, sizeof(stats));
    }
}
}  // namespace basalt::minicpmo
