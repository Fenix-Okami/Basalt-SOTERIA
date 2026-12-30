// Live MiniCPM-o 5.5 session. The browser gateway owns the socket. Only bounded binary
// messages cross the child process pipes. The media library never loads an LLM.
#include "realtime.hpp"
#include "media.hpp"

#include "basalt/artifact/gguf_reader.hpp"
#include "basalt/log.hpp"
#include "basalt/program/tokenizer.hpp"
#include "dense/session_internal.hpp"

#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <future>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#else
#include <unistd.h>
#endif

namespace basalt::minicpmo {
namespace {
using Clock = std::chrono::steady_clock;
using Rows = std::vector<float>;
using Frames = std::vector<Rows>;
enum Event : uint32_t { Ready = 1, Listen, Text, Audio, Final, Done, Cut };
constexpr int kListen = 248102, kSpeak = 248103, kInterrupt = 248104;
constexpr int kChunkEnd = 248114, kSpeechEnd = 248116, kTurnEnd = 248143;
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

    Input(program::Tokenizer& tokenizer, const std::string& path) : tok(tokenizer), file(path, std::ios::binary) {
        GgufFile gg(path);
        const auto* table = gg.find("token_embd.weight");
        if (!table || !file) throw std::runtime_error("missing token embeddings");
        base = gg.data_start() + table->offset;
    }

    void append(const Rows& values) {
        if (values.empty() || values.size() % kWidth) throw std::runtime_error("invalid duplex embedding shape");
        rows.insert(rows.end(), values.begin(), values.end());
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
    void prefill(dense::Session& s, int64_t& position) {
        const auto count = rows.size() / kWidth;
        if (position + (int64_t) count + 24 > kLiveContext)
            throw std::runtime_error("duplex context full, start a new session");
        check(s.prefill_embeddings(rows.data(), (int) count, position, {}, {}));
        position += (int64_t) count;
        rows.clear();
    }
};
}  // namespace

void open_stream() {
    // Keep OpenBMB's stdout diagnostics off the PCM pipe.
    std::fflush(stdout);
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
    wire = _fdopen(_dup(_fileno(stdout)), "wb");
    if (!wire || _setmode(_fileno(wire), _O_BINARY) == -1 || _dup2(_fileno(stderr), _fileno(stdout)) < 0)
        throw std::runtime_error("cannot open duplex pipe");
#else
    wire = fdopen(dup(STDOUT_FILENO), "wb");
    if (!wire || dup2(STDERR_FILENO, STDOUT_FILENO) < 0) throw std::runtime_error("cannot open duplex pipe");
#endif
}

void converse(dense::Session& session, program::Tokenizer& tok, Media& media,
              const std::string& model, const std::string& reference) {
    uint32_t length;
    receive(&length, sizeof(length));
    if (length > 2048) throw std::runtime_error("duplex instructions are too long");
    std::string prompt(length, '\0');
    receive(prompt.data(), length);
    Input input(tok, model);
    int64_t pos = 0;
    input.text("<|im_start|>system\nStreaming Duplex Conversation! ");
    input.text(prompt.empty() ? "You are a helpful assistant. Give short spoken answers in English." : prompt, false);
    input.text("\n<|audio_start|>");
    input.append(media.reference(reference));
    input.text("<|audio_end|><|im_end|>");
    input.prefill(session, pos);
    media.on_audio([](int frame, const Rows& pcm, bool final) {
        if (!pcm.empty()) {
            for (float sample : pcm) if (!std::isfinite(sample)) std::_Exit(2);
            emit(Audio, frame, pcm.data(), (uint32_t) (pcm.size() * sizeof(float)));
        }
        if (final) emit(Final, frame);
    });
    emit(Ready, (uint32_t) pos);

    bool speaking = false;
    std::future<Frames> vision;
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
        for (float x : pcm) if (!std::isfinite(x) || std::abs(x) > 4) throw std::runtime_error("invalid input audio");
        jpeg.resize(size);
        receive(jpeg.data(), size);
        const auto start = Clock::now();
        if (cut) {
            media.interrupt();
            if (speaking) input.token(kInterrupt);
            speaking = false;
        }
        // Keep one frame encoding in parallel with APM, LLM and TTS. Never accumulate stale camera frames.
        if (size && !vision.valid())
            vision = std::async(std::launch::async, [&media, bytes = std::move(jpeg)] { return media.frame(bytes); });
        auto audio = media.listen(pcm);
        input.text("<unit>");
        int video_rows = 0;
        if (vision.valid() && vision.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready) {
            const auto chunks = vision.get();
            input.text("<user_video_slot>");
            for (size_t i = 0; i < chunks.size(); ++i) {
                input.text(i ? "<slice>" : "<image>");
                input.append(chunks[i]);
                input.text(i ? "</slice>" : "</image>");
                video_rows += (int) chunks[i].size() / kWidth;
            }
            input.text("</user_video_slot>");
        }
        input.text("<user_audio_slot>");
        input.append(audio);
        input.text("</user_audio_slot>");
        const auto encoded = Clock::now();
        input.prefill(session, pos);
        const auto prefilled = Clock::now();
        const auto decode = [&](int32_t id, float* hidden, bool scores = false) {
            model::DecodeRequest r;
            r.tokens = &id;
            r.n_tokens = 1;
            r.pos = pos++;
            int32_t next = -1;
            if (scores) r.logits = logits.data();
            else r.next_token = &next;
            check(hidden ? session.decode_hidden(r, hidden) : session.decode_window(r));
            return next;
        };
        // First prediction in an O5 unit is a binary listen/speak decision.
        constexpr int spoken_slot = 248159;
        if (tok.token_bytes(spoken_slot) != "<ai_spoken_slot>" || tok.token_bytes(kListen) != "<|listen|>")
            throw std::runtime_error("incompatible duplex vocabulary");
        decode(spoken_slot, nullptr, true);
        const float p = 1.0f / (1.0f + std::exp(logits[kListen] - logits[kSpeak]));
        bool reply = !cut && (speaking || p > 0.5f);
        int stop = kListen;
        if (!reply) {
            emit(Listen, seq);
        } else {
            int next = decode(kSpeak, nullptr);
            std::vector<int32_t> ids;
            Rows hidden;
            std::string text;
            stop = kChunkEnd;
            bool final = false;
            for (int i = 0; i < 18; ++i) {
                if (next == kChunkEnd || next == kSpeechEnd || next == kListen) {
                    stop = next;
                    break;
                }
                if (next == kInterrupt) {
                    media.interrupt();
                    emit(Cut, seq);
                    stop = kListen;
                    ids.clear();
                    break;
                }
                if (next < 0 || next >= 248144) throw std::runtime_error("invalid duplex output ID");
                if (!tok.is_special(next)) text += tok.token_bytes(next);
                ids.push_back(next);
                hidden.resize(ids.size() * kWidth);
                next = decode(next, hidden.data() + hidden.size() - kWidth);
                if (ids.back() == kTurnEnd) {
                    final = true;
                    if (next == kSpeechEnd) stop = next;
                    break;
                }
            }
            if (!speaking) turn_units = 0;
            if (++turn_units >= 32 || stop == kListen) final = true;
            speaking = !final;
            if (!ids.empty()) {
                if (!text.empty()) emit(Text, seq, text.data(), (uint32_t) text.size());
                media.unit(seq, ids, hidden, final);
            }
        }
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
