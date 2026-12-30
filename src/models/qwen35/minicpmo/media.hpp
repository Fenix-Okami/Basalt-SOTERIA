#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::minicpmo {

constexpr int kWidth = 2048;

/// A camera frame's rows of kWidth, `nx` across and `ny` down, line by line.
struct Picture {
    std::vector<float> rows;
    int nx = 0, ny = 0;
};

class Media {
public:
    /// `voice`: the speech decoder's prompt cache, or empty for the default voice.
    Media(const std::string& directory, bool vision, bool speech, bool duplex, const std::string& voice);
    ~Media();
    std::vector<float> audio(const std::string& file);
    std::vector<std::vector<float>> image(const std::string& file);
    std::vector<float> reference(const std::string& file);
    std::vector<float> listen(const std::vector<float>& pcm);
    Picture frame(const std::vector<uint8_t>& jpeg);
    using AudioCallback = void (*)(int, const std::vector<float>&, bool);
    void on_audio(AudioCallback callback);
    void unit(int index, const std::vector<int32_t>& ids, const std::vector<float>& hidden, bool final);
    void interrupt();
    /// A piece of live speech could not be made: the reply's sound has a hole.
    bool failed() const;
    void speak(const std::string& text, const std::vector<int32_t>& ids, const std::vector<float>& hidden,
               const std::string& out);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace basalt::minicpmo
