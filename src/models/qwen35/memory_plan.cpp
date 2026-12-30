// src/models/qwen35/memory_plan.cpp - the dry run of a Qwen3.5 start (memory_plan.hpp): plan_load's sizing and its checks,
// and the gpu-mode split's plan, from the pack's tensor table alone.
#include "models/qwen35/loaded.hpp"
#include "models/qwen35/sizing.hpp"
#include "basalt/core/alloc_granule.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/kernels/nvfp4_planes.hpp"
#include "basalt/core/start_refusal.hpp"
#include "basalt/core/vmm.hpp"
#include "basalt/platform/system.hpp"

#include <memory>

namespace basalt::models::qwen35 {

uint64_t expert_ram(uint64_t pinnable, uint64_t embedding) {
    uint64_t room = core::ram_tier_room(pinnable, core::plan_reserve(platform::ram_reserve()), true), limit = 0;
    if (std::string why; core::host_pin_budget(limit, why)) room = std::min(room, limit);
    return room > embedding ? room - embedding : 0;
}

ExpertPlan expert_plan(const GgufFile& gg, const dense::Geometry& g, const dense::Options& o, uint64_t free, uint64_t reserve,
                       uint64_t ram) {
    const bool mtp = o.drafter == dense::Drafter::Mtp;
    const int layers = g.n_layers + (mtp ? 1 : 0);
    const uint64_t expert = kernels::moe::blob_bytes(g.n_embd, g.moe_ff), layer = expert * (uint64_t) g.moe_experts;
    uint64_t copies = layers * core::cuda_malloc_bytes(dense::expert_table_bytes(g));
    // the decode windows' Q8_0 planes copies of the layers' projections (decode_planes)
    for (const TensorInfo& t : gg.tensors()) {
        const bool stack = t.name.starts_with("blk.") || (mtp && t.name.starts_with("mtp."));
        if (stack && t.shape.size() == 2 && on_card(t.name, o, 0, g.n_layers) && !t.name.ends_with("ffn_gate_inp.weight") &&
            !t.name.ends_with("ffn_gate_inp_shexp.weight"))
            copies += core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, (int64_t) t.shape[1], (int64_t) t.shape[0]));
    }
    // and the drafter's head as NVFP4 planes of its listed tokens (an F8 head)
    const TensorInfo* head = gg.find("output.weight");
    if (mtp && head && (int) head->type == 44) {
        const int64_t nv = dense::mtp_head_rows(44, (int64_t) head->shape[1], g.n_vocab);
        if (nv < g.n_vocab && kernels::nvfp4p::fits(nv, (int64_t) head->shape[0]))
            copies += core::cuda_malloc_bytes(kernels::nvfp4p::bytes(nv, (int64_t) head->shape[0])) + core::cuda_malloc_bytes(16);
    }
    const uint64_t session = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident) - dense::feature_session_spared(g, o);
    const uint64_t slots = o.kv_pool && !o.kv_floor ? 1 : (uint64_t) o.sessions;
    // Feature rows run no prompt chunks: they take no more than the start's scratch, and one window's graphs whatever the lines.
    // Their caller asks for the room it needs itself.
    const uint64_t margin = kStartMargin + (platform::gpu_memory_pages() && !o.feature_rows ? kPagedMargin : 0);
    const uint64_t scratch = std::max(o.feature_rows ? 0 : dense::shared_bytes(g, o), dense::start_scratch_bytes(g, o, {}));
    const uint64_t keep = reserve + margin + copies + dense::pool_spare_bytes(o) + scratch
                          + slots * session + (o.feature_rows ? 1 : slots) * dense::kSessionGraphs;
    const uint64_t stage = dense::expert_stage_bytes(g, o);
    const int resident = resident_expert_layers(layers, layer, free, keep, stage);
    if (resident == layers) return {layers, 0, copies, 0};
    // Every layer's most used experts serve more of its choices than whole layers of the same size do. That takes all of them in
    // RAM, and one conversation: its chunks and windows follow each other, so they can share the slots. The lines of feature rows
    // follow each other too, and have no stage: a layer keeps at least a row's experts, or none.
    const bool keeps = o.feature_rows || (o.sessions == 1 && !mtp && layer * (uint64_t) layers <= ram);
    int kept = keeps ? kept_experts(layers, g.moe_experts, expert, free, keep + stage) : 0;
    if (o.feature_rows && kept < g.moe_used) kept = 0;
    return {kept > 0 ? 0 : resident, kept, copies, stage};
}

// gpu-mode split (plan_cards, split_spec): the layers cut by the shares over each layer's weights and cells, every card
// keeping its margin and the main card its reserve; no KV pool
static void plan_split_memory(const model::MemoryAsk& ask, const GgufFile& gg, const dense::Geometry& g, dense::Options o,
                       const dense::BlockDrafter& bd, model::MemoryPlan& p) {
    if (o.kv_k8v5) {
        p.why = "gpu-mode split: --kv k8v5 keeps every cell on the main card, and the layer cut moves fp16, int8 and nvfp4 cells; use one card (gpu 0) or --kv int8";
        return;
    }
    o.kv_pool = false;
    const int reserve_mib = vram_reserve(ask.req).mib;
    std::vector<uint64_t> free;
    for (const model::CardRoom& r : ask.cards) free.push_back(r.free);
    const model::SplitSpec spec = plan_pack(gg, g, o, bd, free, reserve_mib);
    const uint64_t slots = (uint64_t) std::max(o.sessions, 1);
    model::SplitKv kv;
    for (int il = 0; il < g.n_layers; ++il) {
        const uint64_t at = slots * dense::session_layer_bytes(g, il, o.max_context, o.kv_format(), o.kv_resident);
        kv.layer.push_back(at);
        kv.layer_full.push_back(at);
        kv.layer_token.push_back((slots * dense::session_layer_bytes(g, il, o.max_context + 1024, o.kv_format(), o.kv_resident) - at) / 1024);
    }
    model::plan_split(ask.req.gpus, ask.cards, spec, kv, p);
    const uint64_t scratch = dense::shared_bytes(g, o, true);
    for (size_t i = 0; i < p.cards.size(); ++i) {
        model::CardMemory& m = p.cards[i];
        m.reserve = split_keep(i, reserve_mib);
        m.workspace = std::min(scratch, m.weights);
        m.weights -= m.workspace;
    }
    if (const TensorInfo* te = gg.find("token_embd.weight")) p.host.pinned += tensor_payload_bytes(*te);
    p.host.available = ask.host_available;
}



// The dry run of a one-card start (memory_plan.hpp): plan_load's sizing and its two checks, the session's need against what
// the weights leave and the KV pool's one conversation of the whole context (dense::size_kv_pool), from the pack's tensor
// table alone.
void plan_memory(const model::MemoryAsk& ask, model::MemoryPlan& p) {
    const model::LoadRequest& req = ask.req;
    const bool split = ask.cards.size() > 1 && req.gpus.mode == program::GpuMode::Split;
    if (ask.cards.size() != 1 && !split) {
        p.reason = "qwen35: the dry run covers one card and gpu-mode split";
        return;
    }
    if (split && (req.gpus.diag_same || req.gpus.cards.size() != ask.cards.size())) {
        p.reason = "qwen35: the dry run covers the chosen cards, not --diag-gpu-same";
        return;
    }
    std::string err;
    struct Read {
        std::unique_ptr<const GgufFile> gg;
    };
    const GgufFile& gg = *ask.reads->get<Read>([&](Read& r) { r.gg = std::make_unique<const GgufFile>(req.paths.front()); }).gg;
    dense::Geometry g = geometry(gg, err);
    if (!err.empty()) {
        p.reason = err;
        return;
    }
    int64_t longest = 0;
    if (!run_rope(gg, g, req.rope, ask.context, longest, err)) {
        p.reason = err;
        return;
    }
    const bool moe = is_moe(gg);
    dense::Options o = run_options(gg, ask.context, req.sessions, req.spec, req.draft, req.vision, ask.kv, req.kv_resident,
                                   req.diag_mtp_drafter);
    o.kv_pool = o.kv_resident == 0;
    o.kv_floor = o.kv_pool ? req.kv_floor : 0;
    dense::BlockDrafter bd;
    if (o.drafter == dense::Drafter::Block) {
        if (!block_meta(gg, bd, g.n_embd, g.n_layers, err)) {
            p.reason = err;
            return;
        }
        bd.window = (int) std::min<int64_t>(bd.window, ask.context);
    }
    p.kv = ask.kv;
    p.context = ask.context;
    p.longest = longest;
    if (split) {
        plan_split_memory(ask, gg, g, o, bd, p);
        return;
    }
    model::CardMemory c;
    c.device = ask.cards[0].device;
    c.role = "main";
    c.free = ask.cards[0].free;
    c.total = ask.cards[0].total;
    c.reserve = (uint64_t) vram_reserve(req).mib << 20;
    for (const TensorInfo& t : gg.tensors())   // one block (reserve_block)
        if (on_card(t.name, o, 0, g.n_layers)) c.weights += weight_bytes(t);
    c.weights = core::cuda_malloc_bytes(c.weights);
    const bool mtp = o.drafter == dense::Drafter::Mtp;
    const TensorInfo* te = gg.find("token_embd.weight");   // mapped host memory
    const uint64_t embedding = te ? tensor_payload_bytes(*te) : 0;
    uint64_t copies = 0, stage = 0;   // the forms and the experts' stage make_model adds once the start's checks below have passed
    if (moe) {
        const auto plan = expert_plan(gg, g, o, c.free > c.weights ? c.free - c.weights : 0, c.reserve,
                                      expert_ram(ask.host_pinnable.value_or(ask.host_available), embedding));
        const uint64_t expert = kernels::moe::blob_bytes(g.n_embd, g.moe_ff), layer = expert * (uint64_t) g.moe_experts;
        const int mapped = g.n_layers + (mtp ? 1 : 0) - plan.resident;
        c.weights += core::cuda_malloc_bytes(layer * plan.resident) + core::cuda_malloc_bytes(expert * (uint64_t) plan.slots * mapped);
        p.host.pinned += layer * mapped;
        copies = plan.copies;
        stage = plan.stage;
    }
    if (o.drafter == dense::Drafter::Block) {   // the block drafter's copies for decode windows (decode_drafter)
        for (const TensorInfo& t : gg.tensors()) {
            if (t.shape.size() != 2 || !t.name.starts_with("dflash.")) continue;
            const int64_t rows = (int64_t) t.shape[1], cols = (int64_t) t.shape[0];
            if (t.name.starts_with("dflash.fc."))
                copies += core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, rows, cols));
            else if (t.name.ends_with(".attn_k.weight") || t.name.ends_with(".attn_v.weight"))
                copies += kernels::nvfp4p::fits(rows, cols)
                                 ? core::cuda_malloc_bytes(kernels::nvfp4p::bytes(rows, cols)) + core::cuda_malloc_bytes(16)
                                 : core::cuda_malloc_bytes(dense::q8_planes_bytes((int) t.type, rows, cols));
        }
    }
    p.host.pinned += embedding;
    const uint64_t full_s = dense::session_bytes(g, o.max_context, mtp, o.kv_format(), o.kv_resident);
    c.workspace = dense::start_scratch_bytes(g, o, bd) + stage;
    const uint64_t reserve = c.reserve;
    c.reserve += dense::pool_spare_bytes(o);   // the KV pool leaves it free beside the reserve
    c.kv_per_token = dense::position_bytes(g, o);
    c.kv_full = full_s + (o.drafter == dense::Drafter::Block ? dense::block_session_bytes(g, bd) : 0);
    c.kv = o.kv_pool ? 0 : (uint64_t) o.sessions * full_s;   // the pool maps a conversation's pages as it grows
    if (const uint64_t host_b = dense::session_host_bytes(g, o.max_context, o.kv_format(), o.kv_resident))
        p.host.pinned += (uint64_t) o.sessions * host_b;
    // plan_load's check: the sessions against what the weights leave, past the reserve and a margin
    const uint64_t loaded = c.weights, after_weights = c.free > loaded ? c.free - loaded : 0;
    c.weights += copies;
    const uint64_t need_b = dense::shared_bytes(g, o) +
                            (o.kv_pool ? full_s : (uint64_t) o.sessions * full_s);
    if (loaded + reserve > c.free) {
        p.why = "qwen35: out of device memory for " + std::to_string((unsigned long long) (loaded >> 20)) + " MiB of weights";
    } else if (const auto why = session_refusal(o.sessions, o.max_context, need_b, reserve, after_weights); !why.empty()) {
        p.why = why;
    } else if (o.kv_pool) {
        // the pool's room once the workspaces are placed (dense::size_kv_pool): one conversation of the whole context beside
        // its graphs, then the floor the slots asked hold, the floor's pages alone, beside each one's graphs
        const uint64_t taken = copies + c.workspace + c.reserve;
        const uint64_t room = after_weights > taken ? after_weights - taken : 0;
        const core::KvFloorShape shape = dense::kv_floor_shape(g, o, bd, core::vmm::supported() ? core::vmm::granularity() : 0);
        const core::KvFloorPlan one{1, o.max_context, [&](int64_t q) { return shape.plan.conv(q) + dense::kSessionGraphs; }};
        p.why = core::kv_pool_context_refusal("", one, room);
        std::vector<model::KvFloorLaid> laid;
        if (p.why.empty())
            p.why = model::plan_kv_floor(o.kv_floor, {{shape, room, room, (uint64_t) shape.plan.slots * dense::kSessionGraphs, 0}}, laid);
        if (!laid.empty()) model::lay_kv_floor(c, laid[0]);
    }
    p.cards.push_back(c);
    p.host.available = ask.host_available;
}


}  // namespace basalt::models::qwen35
