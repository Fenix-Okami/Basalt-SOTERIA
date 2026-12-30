#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace basalt::minicpmo {

constexpr int kWidth = 2048;

class Media {
public:
    Media(const std::string& directory, bool vision, bool speech);
    ~Media();
    std::vector<float> audio(const std::string& file);
    std::vector<std::vector<float>> image(const std::string& file);
    void speak(const std::string& text, const std::vector<int32_t>& ids, const std::vector<float>& hidden,
               const std::string& out);

private:
    struct State;
    std::unique_ptr<State> state_;
};

}  // namespace basalt::minicpmo
