// src/dense/host_experts.hpp - the CPU's share of a call's routed experts.
#pragma once

#include "basalt/dense/model.hpp"
#include "basalt/kernels/moe_ffn.hpp"

#include <memory>
#include <string>

namespace basalt::dense {

/// A thread that answers kernels::moe::bring_experts: the expert pool computes the experts it names from their home in RAM.
class HostExperts {
public:
    /// For calls of up to `rows` rows.
    static std::unique_ptr<HostExperts> make(const Geometry& g, int rows, std::string& err);
    /// Answers what the card has left to run first.
    ~HostExperts();
    HostExperts(const HostExperts&) = delete;
    HostExperts& operator=(const HostExperts&) = delete;

    const kernels::moe::HostShare& share() const;
    /// Before chunks or windows are launched: an idle thread naps.
    void wake();

private:
    struct Impl;
    explicit HostExperts(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::dense
