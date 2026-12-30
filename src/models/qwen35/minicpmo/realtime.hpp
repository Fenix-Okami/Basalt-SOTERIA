#pragma once
#include <string>

namespace basalt::dense { class Session; }
namespace basalt::program { class Tokenizer; }

namespace basalt::minicpmo {
class Media;
constexpr int kLiveContext = 16384;

void open_stream();
void converse(dense::Session& session, program::Tokenizer& tok, Media& media,
              const std::string& model, const std::string& reference);
}  // namespace basalt::minicpmo
