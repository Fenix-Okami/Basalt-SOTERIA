// tests/kernels/moe_load_parity.inc - load_experts against its rule on the CPU, for moe_ffn_parity.cpp, whose helpers it uses.
// Calls of many rows, whose experts come to the card in passes, against load_experts' rule on the CPU.
int loaded_experts_differ(std::vector<uint8_t>& experts, size_t blob, bool share) {
    constexpr int kSlots = 12, kMost = kSlots / 2, kCalls = 12;
    const float decay = exp2f(-1.0f / (share ? moe::kShareRows : moe::kKeepRows));
    uint8_t *home, *slots;
    CK(cudaHostRegister(experts.data(), experts.size(), cudaHostRegisterMapped));
    CK(cudaHostGetDevicePointer((void**) &home, experts.data(), 0));
    CK(cudaMalloc(&slots, kSlots * blob));
    CK(cudaMemcpy(slots, experts.data(), kSlots * blob, cudaMemcpyHostToDevice));
    const auto address = [&](int slot) { return (unsigned long long) (uintptr_t) (slot >= 0 ? slots + slot * blob : nullptr); };
    std::vector<int> slot(E, -1);
    std::vector<float> score(E, 0.0f);
    std::vector<unsigned long long> at(E);
    std::iota(slot.begin(), slot.begin() + kSlots, 0);
    for (int e = 0; e < E; ++e) at[(size_t) e] = address(slot[(size_t) e]);
    const moe::KeptExperts kept{home, blob, E, up(at), up(score)};
    moe::ExpertCopies copies;
    CK(cudaMalloc(&copies.from, kSlots * 8));
    CK(cudaMalloc(&copies.to, kSlots * 8));
    CK(cudaMalloc(&copies.n, 4));
    copies.total = up(std::vector<unsigned long long>(1, 0));
    int32_t* left;
    unsigned long long *now, total = 0;
    CK(cudaMalloc(&left, E * 4));
    CK(cudaMalloc(&now, E * 8));
    int bad = 0, most_passes = 0;
    for (int call = 0; call < kCalls; ++call) {
        const int rows = std::array{2, 9, 70}[(size_t) (call % 3)], among = std::array{K, 24, E}[(size_t) (call / 3 % 3)];
        std::vector<int32_t> ids;
        for (int r = 0; r < rows; ++r) {
            std::vector<int32_t> all(E);
            std::iota(all.begin(), all.end(), 0);
            std::shuffle(all.begin(), all.begin() + among, rng);
            ids.insert(ids.end(), all.begin(), all.begin() + K);
        }
        int32_t* dids = up(ids);
        std::vector<bool> need(E, false);
        for (int e = 0; e < E; ++e) score[(size_t) e] *= std::pow(decay, (float) rows);
        for (size_t i = 0; i < ids.size(); ++i) {
            need[(size_t) ids[i]] = true;
            score[(size_t) ids[i]] += std::pow(decay, (float) (rows - 1 - (int) i / K));
        }
        const int passes = moe::load_passes(std::min(E, rows * K), kSlots, kMost);
        most_passes = std::max(most_passes, passes);
        for (int pass = 0; pass < passes; ++pass) {
            moe::load_experts(dids, rows, K, pass, kMost, share, kept, copies, left, now, nullptr);
            CK(cudaDeviceSynchronize());
            std::vector<int> misses, spares;
            for (int e = 0; e < E; ++e) {
                if (need[(size_t) e] && slot[(size_t) e] < 0) misses.push_back(e);
                if (!need[(size_t) e] && slot[(size_t) e] >= 0) spares.push_back(e);
            }
            // The card's own scores order them: the CPU's differ in the last bits.
            const auto s = down_(kept.scores, E);
            for (int e = 0; e < E; ++e) bad += std::fabs(s[(size_t) e] - score[(size_t) e]) > 1e-3f * std::max(1.0f, score[(size_t) e]);
            const auto lower = [&](int a, int b) { return s[(size_t) a] < s[(size_t) b]; };
            std::stable_sort(misses.begin(), misses.end(), lower);
            std::stable_sort(spares.begin(), spares.end(), lower);
            const size_t n = std::min({misses.size(), spares.size(), pass == 0 ? (size_t) E : (size_t) kMost});
            for (size_t i = 0; i < n; ++i) std::swap(slot[(size_t) misses[i]], slot[(size_t) spares[i]]);
            total += n;
            const auto dat = down_(kept.blobs, E), dnow = down_(now, E);
            const auto bytes = down_(slots, kSlots * blob);
            for (int e = 0; e < E; ++e) {
                const int at_slot = slot[(size_t) e];
                const bool here = need[(size_t) e] && at_slot >= 0;
                bad += dat[(size_t) e] != address(at_slot);
                bad += dnow[(size_t) e] != (here ? address(at_slot) : 0ull);
                if (at_slot >= 0) bad += std::memcmp(&bytes[at_slot * blob], &experts[e * blob], blob) != 0;
                if (here) need[(size_t) e] = false;
            }
        }
        bad += (int) std::count(need.begin(), need.end(), true);
        score = down_(kept.scores, E);
        CK(cudaFree(dids));
    }
    bad += down_(copies.total, 1)[0] != total;
    for (void* p : {(void*) slots, (void*) kept.blobs, (void*) kept.scores, (void*) copies.from, (void*) copies.to, (void*) copies.n,
                    (void*) copies.total, (void*) left, (void*) now}) CK(cudaFree(p));
    CK(cudaHostUnregister(experts.data()));
    std::printf("load_experts%s: %llu copies over %d calls of up to %d passes, what differs from the CPU's rule: %d  %s\n",
                share ? " with the host's share" : "", total, kCalls, most_passes, bad, bad ? "FAIL" : "ok");
    return bad;
}
