#include "media.hpp"

#include "common.h"
#include "omni.h"
#include "audition.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <random>
#include <stdexcept>

namespace basalt::minicpmo {

namespace fs = std::filesystem;

struct Media::State {
    common_params params;
    fs::path work;
    std::vector<float> pcm;
    std::mutex mutex;
    int rate = 0;
    std::unique_ptr<omni_context, decltype(&omni_free)> ctx{nullptr, omni_free};

    ~State() {
        ctx.reset();
        llama_backend_free();
        if (!work.empty()) {
            std::error_code ec;
            fs::remove_all(work, ec);
        }
    }
};

Media::Media(const std::string& directory, bool vision, bool speech, bool duplex, const std::string& voice)
    : state_(std::make_unique<State>()) {
    State& s = *state_;
    llama_backend_init();
    const auto dir = fs::absolute(directory);
    const auto work = fs::temp_directory_path() / ("basalt-minicpmo-" + std::to_string(std::random_device{}()));
    if (!fs::create_directory(work)) throw std::runtime_error("cannot create media work directory");
    s.work = work;
    auto& p = s.params;
    p.n_ctx = 4096;
    p.n_batch = p.n_ubatch = 512;
    p.n_parallel = 1;
    p.n_gpu_layers = 0;
    p.cpuparams.n_threads = p.cpuparams_batch.n_threads = 8;
    const auto component = [&](const fs::path& name) {
        auto file = dir / name;
        if (!fs::is_regular_file(file)) throw std::runtime_error("missing " + file.string());
        return file.generic_string();
    };
    p.apm_model = component("audio/MiniCPM-o-5_5-audio-F16.gguf");
    if (vision) p.vpm_model = component("vision/MiniCPM-o-5_5-vision-F16.gguf");
    if (speech) {
        p.tts_bin_dir = (dir / "tts").generic_string();
        p.tts_model = component("tts/MiniCPM-o-5_5-tts-F16.gguf");
        p.projector_model = component("tts/MiniCPM-o-5_5-projector-F16.gguf");
        for (auto f : {"encoder", "flow_extra", "flow_matching", "causal_hift", "prompt_cache"})
            component(std::string("token2wav-gguf/") + f + ".gguf");
    }
    s.ctx.reset(duplex ? omni_media_duplex(&p, kWidth, s.work.generic_string(), voice)
                       : omni_media_init(&p, kWidth, speech, s.work.generic_string(), voice));
    if (!s.ctx || s.ctx->ctx_llama || s.ctx->model) throw std::runtime_error("media-only initialization failed");
    if (speech && !s.ctx->token2wav_initialized)
        throw std::runtime_error("cannot load the voice" + (voice.empty() ? "" : " " + voice));
}

Media::~Media() = default;

std::vector<float> Media::reference(const std::string& file) {
    auto& s = *state_;
    std::vector<float> pcm, rows;
    if (!omni_decode_audio_file_to_pcm(file.c_str(), pcm) ||
        audition_offline_encode_chunked(s.ctx->ctx_audio, s.params.cpuparams.n_threads, pcm.data(), pcm.size(), rows) <= 0)
        throw std::runtime_error("cannot encode the duplex reference voice");
    audition_stream_reset(s.ctx->ctx_audio);
    return rows;
}

std::vector<float> Media::listen(const std::vector<float>& pcm) {
    auto& s = *state_;
    std::vector<float> rows;
    if (audition_stream_encode(s.ctx->ctx_audio, s.params.cpuparams.n_threads, pcm.data(), pcm.size(), rows) <= 0)
        throw std::runtime_error("streaming audio encoder needs one second at 16 kHz");
    return rows;
}

Picture Media::frame(const std::vector<uint8_t>& jpeg) {
    std::vector<std::vector<float>> chunks;
    std::vector<std::pair<int, int>> grids;
    // a live session never slices a frame
    if (!omni_media_frame(state_->ctx.get(), jpeg, chunks, grids) || chunks.size() != 1 || chunks[0].empty() ||
        chunks[0].size() != (size_t) grids[0].first * grids[0].second * kWidth)
        throw std::runtime_error("video frame encoding failed");
    return {std::move(chunks[0]), grids[0].second, grids[0].first};
}

void Media::on_audio(AudioCallback callback) { state_->ctx->duplex_unit_cb = callback; }
void Media::interrupt() { omni_abort_audio(state_->ctx.get()); }
bool Media::failed() const { return state_->ctx->audio_failed; }

void Media::unit(int index, const std::vector<int32_t>& ids, const std::vector<float>& hidden, bool final) {
    if (!omni_media_unit(state_->ctx.get(), index, ids, hidden, kWidth, final))
        throw std::runtime_error("cannot queue speech unit");
}

std::vector<float> Media::audio(const std::string& file) {
    auto& s = *state_;
    audition_stream_reset(s.ctx->ctx_audio);
    std::unique_ptr<omni_embed, decltype(&omni_embed_free)> emb(
        omni_audio_embed_make_with_filename(s.ctx->ctx_audio, s.params.cpuparams.n_threads, file), omni_embed_free);
    if (!emb || !emb->embed || emb->n_pos <= 0) throw std::runtime_error("audio encoding failed for " + file);
    return {emb->embed, emb->embed + (size_t) emb->n_pos * kWidth};
}

std::vector<std::vector<float>> Media::image(const std::string& file) {
    std::vector<std::vector<float>> chunks;
    if (!omni_media_image(state_->ctx.get(), file, chunks) || chunks.empty())
        throw std::runtime_error("image encoding failed for " + file);
    return chunks;
}

void Media::speak(const std::string& text, const std::vector<int32_t>& ids, const std::vector<float>& hidden,
                  const std::string& out) {
    auto& s = *state_;
    s.ctx->audio_output_cb = [&s](const float* x, int n, int rate, bool) {
        if (x && n > 0) {
            std::lock_guard lock(s.mutex);
            s.rate = rate;
            s.pcm.insert(s.pcm.end(), x, x + n);
        }
    };
    if (!omni_media_speak(s.ctx.get(), text, ids, hidden, kWidth)) throw std::runtime_error("speech synthesis failed");
    std::lock_guard lock(s.mutex);
    if (s.rate != 24000 || s.pcm.empty()) throw std::runtime_error("no 24 kHz audio returned");
    std::vector<int16_t> samples;
    samples.reserve(s.pcm.size());
    for (float v : s.pcm) {
        if (!std::isfinite(v)) throw std::runtime_error("invalid speech sample");
        samples.push_back((int16_t) std::lround(std::clamp(v, -1.0f, 1.0f) * 32767));
    }
    if (std::none_of(samples.begin(), samples.end(), [](int16_t v) { return v != 0; }))
        throw std::runtime_error("silent speech output");
    std::ofstream file(out, std::ios::binary);
    file.exceptions(std::ios::failbit | std::ios::badbit);
    const uint32_t bytes = (uint32_t) samples.size() * 2;
    const auto put = [&](uint32_t v) { file.write((const char*) &v, 4); };
    file.write("RIFF", 4);
    put(36 + bytes);
    file.write("WAVEfmt ", 8);
    put(16);
    put(0x00010001);
    put(s.rate);
    put(s.rate * 2);
    put(0x00100002);
    file.write("data", 4);
    put(bytes);
    file.write((const char*) samples.data(), bytes);
    file.close();
}

}  // namespace basalt::minicpmo
