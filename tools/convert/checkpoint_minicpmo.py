"""MiniCPM-o 5.5 compressed-tensors NVFP4 language model for the Qwen hybrid MoE engine."""
from __future__ import annotations

import copy

import numpy as np

import checkpoint as C
import checkpoint_qwen35 as Q
import checkpoint_qwen35moe as M
import model_sections as S


def language_model(source):
    """Expose the llm subtree under the Qwen converter's names, keeping file offsets intact."""
    config = source.config
    if (config.get("model_type"), str(config.get("version")), config.get("text_model_type")) != (
            "minicpmo", "5.5", M.MoePlan.TEXT_TYPE):
        raise S.ConvertError("expected MiniCPM-o 5.5 with a Qwen3.5 MoE language model")
    q = config.get("quantization_config", {})
    if q.get("quant_method") != "compressed-tensors" or q.get("format") != "nvfp4-pack-quantized":
        raise S.ConvertError("expected compressed-tensors nvfp4-pack-quantized weights")
    kinds = ["linear_attention"] * 3 + ["full_attention"]
    if config.get("layer_types") != kinds * 10 or config.get("num_hidden_layers") != 40:
        raise S.ConvertError("MiniCPM-o 5.5 expects a full-attention layer every four layers")
    ck = copy.copy(source)
    # The published config inherits an MTP layer count but the checkpoint contains no drafter.
    ck.text = dict(config, model_type=config["text_model_type"], full_attention_interval=4, mtp_num_hidden_layers=0)
    ck.t, ck.order = {}, []
    for k in source.order:
        if not k.startswith("llm."):
            if k.partition(".")[0] not in ("apm", "audio_projection_layer", "vpm", "resampler", "tts"):
                raise S.ConvertError(f"unexpected MiniCPM-o tensor {k}")
            continue
        name = k[4:]
        if name.startswith("model."):
            name = "model.language_model." + name[6:]
        if name.startswith("mtp.") or name in ck.t:
            raise S.ConvertError(f"unexpected MiniCPM-o language tensor {k}")
        ck.t[name] = source.t[k]
        ck.order.append(name)
    return ck


def _packed_job(args):
    """Repack E2M1 pairs and UE4M3 scales losslessly. Only the inverse global scale is rounded."""
    experts, ff, hidden, pad = args
    out = []
    for e, mats in experts:
        tail = []
        for (code, scale, glob), (rows, cols) in zip(mats, ((ff, hidden), (ff, hidden), (hidden, ff))):
            codes = np.fromfile(code[0], dtype=np.uint8, offset=code[1], count=rows * cols // 2)
            scales = np.fromfile(scale[0], dtype=np.uint8, offset=scale[1], count=rows * cols // 16)
            gs = np.fromfile(glob[0], dtype="<f4", offset=glob[1], count=1)
            if len(gs) != 1 or not np.isfinite(gs[0]) or gs[0] <= 0 or (scales > 126).any():
                return f"expert {e}: invalid NVFP4 scale"
            if codes.size != rows * cols // 2 or scales.size != rows * cols // 16:
                return f"expert {e}: truncated NVFP4 matrix"
            out.append(C.nvfp4_rows(codes.reshape(rows, -1), scales.reshape(rows, -1)).tobytes())
            tail.append(1.0 / float(gs[0]))
        out.append(np.array(tail + [0.0], dtype="<f4").tobytes())
        out.append(bytes(pad))
    return b"".join(out)


class MiniCPMOPlan(M.MoePlan):
    GLOBALS = {k: v for k, v in M.MoePlan.GLOBALS.items() if not k.startswith("mtp.")}
    QWEN_VISION = False
    EXPERT_JOB = staticmethod(_packed_job)
    EXPERT_SOURCE = ("compressed-tensors NVFP4, E2M1 codes and UE4M3 group scales preserved, "
                     "1 / weight_global_scale as FP32, in gate, up, down order")

    def __init__(self, ck, head=None):
        super().__init__(language_model(ck), head)

    def _layer_experts(self, ck, prefix):
        for e in range(self.n_expert):
            for k, rows, cols in (("gate", self.ff, self.hidden), ("up", self.ff, self.hidden),
                                  ("down", self.hidden, self.ff)):
                base = f"{prefix}mlp.experts.{e}.{k}_proj.weight"
                ck.need(base + "_packed", "U8", (rows, cols // 2))
                ck.need(base + "_scale", "F8_E4M3", (rows, cols // 16))
                ck.need(base + "_global_scale", "F32", (1,))
        return prefix

    def _expert_mats(self, layer, e):
        prefix = f"{self.experts[layer]}mlp.experts.{e}."
        return tuple(tuple(self.ck.t[prefix + k + "_proj.weight_" + s][:2]
                           for s in ("packed", "scale", "global_scale")) for k in ("gate", "up", "down"))

    def make_kv(self, name):
        kv = super().make_kv(name)
        kv["general.basename"] = "MiniCPM-o-5_5"
        return kv


def build(a, Job, fingerprint, die):
    Q.build(a, Job, fingerprint, die, MiniCPMOPlan)
