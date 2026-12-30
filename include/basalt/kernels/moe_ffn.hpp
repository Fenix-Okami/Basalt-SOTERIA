// include/basalt/kernels/moe_ffn.hpp - the routed-expert FFN of a dense-stack layer: a softmax router picks `n_used` of
// `n_expert` SwiGLU experts per token, a shared expert (an ordinary FFN the caller runs) is gated by a sigmoid, and the
// layer's output joins the BF16 residual.
//
// An expert is one blob [gate | up | down] of NVFP4 blocks (64 values in 36 bytes: four UE4M3 group scales, then 32 code
// bytes where group s keeps value j in the low nibble of byte 8 s + j and value j + 8 in the high one) and an FP32 tail
// {s_gate, s_up, s_down, 0}; gate and up are [ff][hidden] rows, down [hidden][ff].  Rows are tokens, FP32 unless said.
#pragma once

#include <cstddef>
#include <cstdint>

namespace basalt::kernels {
struct NativeExpertLayout;
}

namespace basalt::kernels::moe {

/// The expert tables of one layer: `n_expert` blobs `blob` bytes apart from `base` (device). `type`: the blobs' format,
/// NVFP4 (40, as above) or MXFP8 (46: per 128 values four UE8M0 scales of 32, then 128 E4M3 codes; no tail), gate, up
/// and down alike.
struct Experts {
    const uint8_t* base = nullptr;
    size_t blob = 0;
    int n_expert = 0, hidden = 0, ff = 0;
    int type = 40;
};

/// Where an expert's FP32 tail {s_gate, s_up, s_down, 0} lies in its blob, and the blob's bytes (the tail rounded up to a
/// multiple of 144: MMQ strides experts in whole 36-byte blocks, 16-byte aligned) for these widths (multiples of 64).
size_t tail_offset(int hidden, int ff);
size_t blob_bytes(int hidden, int ff);

/// logits[t][r] = x_t . w_r for the `rows` rows of w (BF16 [rows][hidden]: the router's, then the shared expert's gate), x
/// FP32 [T][hidden]; hidden 2048.  Rows of logits are `ld` floats apart.
void router(const float* x, const uint16_t* w, int T, int hidden, int rows, float* logits, int ld, void* stream);

/// For each of T tokens (rows of `logits`, `ld` floats apart; the router's `n_expert` outputs come first): softmax over the
/// `n_expert` logits, the `n_used` largest (the lower expert first on a tie) as
/// idx[t][k] with their probabilities renormalised to sum 1 (the sum clamped to 6.1e-5 below) as wgt[t][k], k in descending
/// order of probability.
void top_k(const float* logits, int ld, int T, int n_expert, int n_used, int32_t* idx, float* wgt, void* stream);

/// The pairs p = t * n_used + k of T tokens' choices idx [T][n_used] grouped by expert, for the grouped products of a prompt
/// chunk: bounds [n_expert + 1] (the first entry of each expert's run), and for entry i its token row tok[i], its pair
/// dst[i] and its expert exp[i].  The entries of an expert are in no fixed order.  T * n_used at most 32768.  With `blobs`
/// (device [n_expert]) the pairs of an expert whose address is 0 are left out.
void group(const int32_t* idx, int T, int n_used, int n_expert, int32_t* bounds, int32_t* tok, int32_t* dst, int32_t* exp, void* stream,
           const unsigned long long* blobs = nullptr);

/// A layer whose experts lie in mapped host memory. The card may keep copies of the most used ones; without, `blobs` and
/// `scores` are null.
struct KeptExperts {
    const uint8_t* home = nullptr;         ///< [n_expert] blobs, mapped
    size_t blob = 0;                       ///< a multiple of 16
    int n_expert = 0;                      ///< at most 512
    unsigned long long* blobs = nullptr;   ///< device [n_expert]: an expert's copy on the card, 0 without one
    float* scores = nullptr;               ///< device [n_expert]: the rows that chose it, each worth less with every later row
};
/// The copies of one bring_experts or load_experts call: from and to [n_expert], n [1] (device).
struct ExpertCopies {
    unsigned long long *from = nullptr, *to = nullptr;
    int32_t* n = nullptr;
    unsigned long long* total = nullptr;   ///< device [1]: the sum of n over the calls, null: not counted
};
/// The words of a hand-off to the host's processor, in mapped memory. The host answers a changed `ring` by storing it in `done`.
struct HostBell {
    const uint8_t* home = nullptr;   ///< the experts' (KeptExperts::home)
    uint32_t ring = 0;
    uint32_t pairs = 0;              ///< of the hand-off
    uint32_t apart[12] = {};         // the card's words and the host's on their own cache lines
    uint32_t done = 0;
    uint32_t abort = 0;              ///< not 0: the card waits for no answer
};
/// The experts the host computes for the card's rows. All but `rings` lie in mapped memory at one address for both.
struct HostShare {
    HostBell* bell = nullptr;
    int rows = 0;                    ///< the most rows of a hand-off: a call of more brings every expert to the card
    float* x = nullptr;              ///< [rows][hidden]
    int32_t* experts = nullptr;      ///< [rows * used]: a pair's expert, -1 when the card computes it
    float* y = nullptr;              ///< [rows * used][hidden]: the host's outputs
    uint32_t* rings = nullptr;       ///< device [1]: the last ring
};
constexpr int kKeepRows = 32;         ///< a score halves in so many rows
constexpr int kShareRows = 100;       ///< and in so many where the host takes a share
constexpr float kShareGain = 1.0f;    ///< by how much a copied expert's score then exceeds the one it replaces
constexpr int kHostRows = 8;          ///< an expert more rows of a call chose is worth a copy

/// The experts that the choices idx [rows][used] name and the card does not hold, brought to the call's products. Those of the
/// highest scores are copied over the kept ones of the lowest that idx does not name; where `h` has a bell, for a gain of more
/// than kShareGain alone. The others are copied to stage + e * blob (without a stage the products read them at home), or handed
/// to the host with the rows x [rows][hidden] when at most kHostRows rows chose them. now [n_expert] (device) gets the address of
/// each expert the rows chose, 0 when the host computes it (moe_plan and group leave its pairs out). A programmatic dependent
/// (pdl.hpp); the launch after it goes plain, since a product may read its weights before its pdl_wait.
void bring_experts(const int32_t* idx, int rows, int used, const float* x, int hidden, const KeptExperts& k, const ExpertCopies& c,
                   uint8_t* stage, const HostShare& h, unsigned long long* now, void* stream);
/// Waits for the host's outputs of the last bring_experts and writes them to their pairs' rows of y [rows * used][hidden], FP32
/// or FP16.
void take_shared(const int32_t* idx, int rows, int used, const unsigned long long* now, const HostShare& h, float* y, int hidden,
                 void* stream);
void take_shared_f16(const int32_t* idx, int rows, int used, const unsigned long long* now, const HostShare& h, uint16_t* y, int hidden,
                     void* stream);

/// The experts of many rows' choices idx [rows][used], which may be more than the card keeps, in passes 0, 1, ... Each pass
/// brings up to `most` of those left to the card (pass 0 as many as have a slot no row needs), those with the lowest scores
/// first and over those with the lowest scores, and sets now [n_expert] to the addresses of the pass's experts, 0 for the
/// others (moe_plan leaves them out). Every expert has its pass within load_passes. The scores count as after bring_experts
/// of each row (`share`: with a host's share). left [n_expert] is the passes' own. The launch after it goes plain.
constexpr int load_passes(int experts, int slots, int most) {
    return 1 + (experts > slots ? (experts - slots + most - 1) / most : 0);
}
void load_experts(const int32_t* idx, int rows, int used, int pass, int most, bool share, const KeptExperts& k, const ExpertCopies& c,
                  int32_t* left, unsigned long long* now, void* stream);

/// A decode window's experts on tensor cores (FP32 accumulation; kernels/cuda/expert_tile.cuh), hidden 2048 and width 512
/// (or 256 for tensor-parallel shards): the normed rows x [rows][hidden] (FP32), moe_plan's groups (expert_plan.hpp;
/// blobs: each expert's address), then h [entry][ff] (at xh_pos) and y [pair][hidden] (FP32, the pair p = t * n_used + k).
/// NVFP4 is W4A16 with f16 activations (x is written to xh [rows][hidden] as f16 at xt::xh_pos, or rounded to f16 on the
/// fly for the smallest discrete decode windows; moe_tile.cu) and an f16 h; MXFP8 is W8A16 with bf16 activations (x always
/// first written to xh as bf16 at xh_pos) and a bf16 h. A pair's sums are the same at any pair count, tile shape or company.
struct TilePlan {
    const unsigned long long* ptr = nullptr;
    const int32_t* start = nullptr;
    const int32_t* n_groups = nullptr;
    const int32_t* dst = nullptr;
    const int32_t* tok = nullptr;
    int pairs = 0;
};
void gate_up_tile(const Experts& e, const TilePlan& p, const float* x, int rows, uint16_t* xh, uint16_t* h, void* stream);
void down_tile(const Experts& e, const TilePlan& p, const uint16_t* h, float* y, void* stream);


/// The peer tier's tile products: a layer whose layout is NVFP4 or MXFP8 (gate, up and down one type, the SwiGLU as the
/// layout names it) at a width the launcher is built for takes them in place of native_expert_grouped. The activations
/// come as rows_xh's f16 (NVFP4) or bf16 (MXFP8) rows at xt::xh_pos; an entry's bits are those of gate_up_tile /
/// down_tile on the same rows (expert_tile.cuh), whatever the card, the tile shape or the pairs beside it.
bool tile_layout_ok(const NativeExpertLayout& L);
/// Bytes of one activation row (rows_xh's) of n_embd values.
size_t tile_row_bytes(int64_t n_embd);
/// xh [rows][n_embd] from the FP32 rows x (null with rows 0: none), and in the same launch `n_words` 32-bit words from
/// `src` to `dst` (the plan block of a host-planned share; null with 0: none). Every pointer may be mapped host memory.
void rows_xh(const NativeExpertLayout& L, const float* x, int rows, uint16_t* xh, const void* src, void* dst, int n_words,
             void* stream);
/// gate_up_tile / down_tile for a layout `tile_layout_ok` accepts, on rows already in xh: h [entry][n_ff] then y
/// [pair][n_embd] (FP32, at the plan's dst). `n_expert` bounds the groups; p.pairs the entries (the grid's size: a plan
/// whose counts are read on the device may hold fewer).
void gate_up_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* xh, uint16_t* h, void* stream);
void down_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, const uint16_t* h, float* y, void* stream);
/// Runs every tile shape the layout's launches can choose once over `p` (a plan holding no group), so a kernel is loaded
/// before the first window needs it.
void warm_layout(const NativeExpertLayout& L, int n_expert, const TilePlan& p, uint16_t* xh, uint16_t* h, float* y, void* stream);

/// resid[t][c] (BF16) = resid[t][c] + sum_k wgt[t][k] y[t * n_used + k][c] + sigmoid(sgate[t * ld]) shared[t][c], in fp32,
/// rounded once.
void combine(uint16_t* resid, const float* y, const float* wgt, const float* sgate, int ld, const float* shared, int T, int n_used,
             int hidden, void* stream);

/// combine with y as FP16 (rows rounded to FP16 by the prompt path's down product).
void combine_f16(uint16_t* resid, const uint16_t* y, const float* wgt, const float* sgate, int ld, const float* shared, int T,
                 int n_used, int hidden, void* stream);

}  // namespace basalt::kernels::moe
