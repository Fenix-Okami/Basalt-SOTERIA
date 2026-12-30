// One turn through Basalt with optional OpenBMB audio, vision and speech components.
#include "media.hpp"
#include "realtime.hpp"

#include "basalt/core/model_file.hpp"
#include "basalt/log.hpp"
#include "basalt/program/tokenizer.hpp"
#include "dense/session_internal.hpp"
#include "models/qwen35/adapter.hpp"

#include <charconv>
#include <cstdio>
#include <filesystem>
#include <stdexcept>

namespace basalt::minicpmo {
namespace {

namespace fs = std::filesystem;
constexpr int kContext = 2048;

struct Options {
    std::string model, media_dir, prompt, audio, image, speak;
    std::string duplex, voice;
    int max_new = 128;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (++i == argc) throw std::runtime_error("missing value for " + key);
        const std::string value = argv[i];
        if (key == "--model") o.model = value;
        else if (key == "--media-dir") o.media_dir = value;
        else if (key == "--prompt") o.prompt = value;
        else if (key == "--audio") o.audio = value;
        else if (key == "--image") o.image = value;
        else if (key == "--speak") o.speak = value;
        else if (key == "--duplex") o.duplex = value;
        else if (key == "--voice") o.voice = value;
        else if (key == "--max-new") {
            const auto end = value.data() + value.size();
            const auto result = std::from_chars(value.data(), end, o.max_new);
            if (result.ec != std::errc{} || result.ptr != end || o.max_new < 1 || o.max_new >= kContext)
                throw std::runtime_error("--max-new must be between 1 and 2047");
        } else throw std::runtime_error("unknown option " + key);
    }
    if (o.model.empty()) throw std::runtime_error("--model is required");
    if (!o.voice.empty() && o.duplex.empty() && o.speak.empty()) throw std::runtime_error("--voice needs --speak or --duplex");
    if (!o.duplex.empty()) {
        if ((o.duplex != "audio" && o.duplex != "omni") || o.media_dir.empty() ||
            !o.audio.empty() || !o.image.empty() || !o.speak.empty() || !o.prompt.empty())
            throw std::runtime_error("--duplex audio|omni needs --media-dir and the local realtime bridge");
        return o;
    }
    if (o.prompt.empty() && o.audio.empty() && o.image.empty()) throw std::runtime_error("no input");
    if (o.media_dir.empty() && (!o.speak.empty() || !o.audio.empty() || !o.image.empty()))
        throw std::runtime_error("--media-dir is required for media");
    for (const auto& path : {o.image, o.audio})
        if (!path.empty() && !fs::is_regular_file(path)) throw std::runtime_error("missing " + path);
    if (!o.speak.empty() && fs::exists(o.speak)) throw std::runtime_error("output already exists: " + o.speak);
    return o;
}

void check(const model::Result& r) {
    if (!r.ok()) throw std::runtime_error(r.message);
}

void open_pack(const std::string& path, core::ModelFile& pack, program::Tokenizer& tok) {
    std::string err;
    if (!pack.open(path, err) || !pack.load_meta(err)) throw std::runtime_error(err);
    auto kv = pack.meta().get("gguf_kv");
    auto name = kv ? kv->get("general.basename") : nullptr;
    if (!name || name->s != "MiniCPM-o-5_5") throw std::runtime_error("expected a MiniCPM-o 5.5 Basalt pack");
    if (!pack.register_gguf_view(err)) throw std::runtime_error(err);
    const auto read = [&](const char* file) {
        std::vector<uint8_t> bytes;
        if (!pack.read(file, bytes, err)) throw std::runtime_error(err);
        return std::string(bytes.begin(), bytes.end());
    };
    if (!tok.load(read("tokenizer/vocab.json"), read("tokenizer/merges.txt"), read("tokenizer/token_type.json"), err))
        throw std::runtime_error(err);
    if (tok.vocab_size() != 248168) throw std::runtime_error("unexpected MiniCPM-o vocabulary");
}

void run(const Options& o, const fs::path& default_reference) {
    // A voice is a recording for the language model and the speech decoder's cache of the same recording.
    const fs::path reference = o.voice.empty() ? default_reference : fs::path(o.voice) / "reference.wav";
    const fs::path cache = o.voice.empty() ? fs::path() : fs::path(o.voice) / "prompt_cache.gguf";
    auto adapter = models::qwen35::make_moe_adapter();
    program::Tokenizer tok;
    tok.set_pretokenize(adapter->pretokenizer().split);
    core::ModelFile pack;  // owns the virtual GGUF view for the lifetime of the model
    open_pack(o.model, pack, tok);

    const bool live = !o.duplex.empty();
    if (live) open_stream();
    const bool speech = !o.speak.empty() || live;
    std::unique_ptr<Media> media;
    for (const auto& file : {reference, cache})
        if (speech && !file.empty() && !fs::is_regular_file(file)) throw std::runtime_error("missing " + file.string());
    if (speech || !o.audio.empty() || !o.image.empty())
        media = std::make_unique<Media>(o.media_dir, !o.image.empty() || o.duplex == "omni", speech, live,
                                        cache.generic_string());

    model::LoadRequest req;
    req.paths = {o.model};
    req.max_context = live ? kLiveContext : kContext;
    req.kv = "fp16";
    req.cpu_experts = live;   // a second of a call has to be computed within a second
    model::Started started;
    if (live) {
        // A different workload can start while the media components are loading.
        size_t free = 0, total = 0;
        if (cudaMemGetInfo(&free, &total) != cudaSuccess || free < (size_t(7) << 30))
            throw std::runtime_error("GPU memory in use, retry when the card is free");
    }
    check(adapter->start(req, started));
    auto& session = dynamic_cast<dense::Session&>(*started.sessions.at(0));
    check(session.prepare());
    if (live) return converse(session, tok, *media, o.model, reference.string());

    int64_t pos = 0;
    std::vector<int32_t> pending;
    const auto append = [&](std::string_view text, bool special = true) {
        std::vector<int32_t> ids;
        std::string err;
        if (!tok.encode(text, special, {}, {}, ids, err)) throw std::runtime_error(err);
        pending.insert(pending.end(), ids.begin(), ids.end());
    };
    const auto room = [&](size_t count) {
        if (count > (size_t) (kContext - pos - o.max_new))
            throw std::runtime_error("prompt plus --max-new exceeds 2048 positions");
    };
    const auto flush = [&] {
        if (pending.empty()) return;
        room(pending.size());
        model::PrefillRequest r;
        r.tokens = pending.data();
        r.n_tokens = r.total_tokens = (int) pending.size();
        r.pos = pos;
        check(session.prefill_chunk(r));
        pos += r.n_tokens;
        pending.clear();
    };
    const auto embed = [&](const std::vector<float>& rows) {
        if (rows.empty() || rows.size() % kWidth) throw std::runtime_error("invalid media embedding shape");
        flush();
        const auto n = rows.size() / kWidth;
        room(n);
        // MiniCPM-o assigns linear positions to projected rows, including image slices.
        check(session.prefill_embeddings(rows.data(), (int) n, pos, {}, {}));
        pos += n;
    };

    if (speech) {
        append("<|im_start|>system\n模仿音频样本的音色并生成新的内容。\n<|audio_start|>");
        embed(media->audio(reference.string()));
        append("<|audio_end|>你的任务是用这种声音模式来当一个助手。请认真、高质量地回复用户的问题。"
               "请用高自然度的方式和用户聊天。<|im_end|>\n");
    }
    append("<|im_start|>user\n");
    if (!o.image.empty()) {
        bool first = true;
        for (const auto& chunk : media->image(o.image)) {
            append(first ? "<image>" : "<slice>");
            embed(chunk);
            append(first ? "</image>" : "</slice>");
            first = false;
        }
        append("\n");
    }
    if (!o.audio.empty()) {
        append("<|audio_start|>");
        embed(media->audio(o.audio));
        append("<|audio_end|>");
    }
    if (!o.prompt.empty()) append(o.prompt, false);
    append("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    if (speech) append("<|tts_bos|>");
    room(pending.size());
    int32_t id = pending.back();
    pending.pop_back();
    flush();

    std::string text;
    std::vector<int32_t> ids;
    std::vector<float> hidden;
    for (;;) {
        model::DecodeRequest r;
        r.n_tokens = 1;
        r.tokens = &id;
        r.pos = pos++;
        int32_t next = -1;
        r.next_token = &next;
        // The decoder consumes the state AFTER each spoken token, excluding the prompt and delimiters.
        if (speech && !ids.empty()) {
            const auto at = hidden.size();
            hidden.resize(at + kWidth);
            check(session.decode_hidden(r, hidden.data() + at));
        } else check(session.decode_window(r));
        if ((int) ids.size() == o.max_new) break;
        if (next < 0 || (size_t) next >= tok.vocab_size()) throw std::runtime_error("invalid generated token");
        if (tok.is_special(next)) break;
        id = next;
        ids.push_back(id);
        text += tok.token_bytes(id);
        if (!speech && (int) ids.size() == o.max_new) break;
    }
    if (ids.empty()) throw std::runtime_error("no reply tokens");
    if (speech) {
        // The speech decoder only needs the copied hidden states. Release the language model's VRAM for it.
        started.sessions.clear();
        started.model.reset();
        media->speak(text, ids, hidden, o.speak);
    }
    media.reset();
    std::printf("MiniCPM-o: %s\n", text.c_str());
}

}  // namespace
}  // namespace basalt::minicpmo

int main(int argc, char** argv) {
    if (argc == 1 || std::string_view(argv[1]) == "--help") {
        std::puts("basalt-minicpmo --model PACK [--prompt TEXT] [--max-new N]\n"
                  "                [--media-dir GGUF_DIR] [--image PHOTO] [--audio WAV] [--speak OUTPUT.wav]\n"
                  "                [--voice DIR] [--duplex audio|omni (binary protocol for the local bridge)]");
        return argc == 1 ? 2 : 0;
    }
    try {
        using namespace basalt::minicpmo;
        run(parse(argc, argv), std::filesystem::path(argv[0]).parent_path() / "minicpmo-reference.wav");
        return 0;
    } catch (const std::exception& e) {
        basalt::log::error("basalt minicpmo", "%s", e.what());
        return 1;
    }
}
