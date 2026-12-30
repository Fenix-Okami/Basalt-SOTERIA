"""CPU coverage of MiniCPM-o 5.5's language subtree and compressed-tensors expert layout."""
import struct
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import checkpoint_minicpmo as O  # noqa: E402
import model_sections as S  # noqa: E402
import quant_codecs  # noqa: E402


def checkpoint():
    config = dict(model_type="minicpmo", version="5.5", text_model_type="qwen3_5_moe_text",
                  num_hidden_layers=40, mtp_num_hidden_layers=1,
                  layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 10,
                  quantization_config=dict(quant_method="compressed-tensors", format="nvfp4-pack-quantized"))
    tensors = {k: object() for k in ("apm.x", "tts.x", "vpm.x", "llm.model.embed_tokens.weight", "llm.lm_head.weight")}
    return SimpleNamespace(config=config, t=tensors, order=list(tensors))


class MiniCPMO(unittest.TestCase):
    def test_language_model(self):
        src = checkpoint()
        lm = O.language_model(src)
        self.assertEqual(lm.order, ["model.language_model.embed_tokens.weight", "lm_head.weight"])
        self.assertIs(lm.t[lm.order[0]], src.t["llm.model.embed_tokens.weight"])
        self.assertEqual(lm.text["mtp_num_hidden_layers"], 0)
        self.assertEqual(src.config["mtp_num_hidden_layers"], 1)
        self.assertEqual(lm.text["full_attention_interval"], 4)
        self.assertFalse(O.MiniCPMOPlan.QWEN_VISION)

    def test_reject_other_models(self):
        for key, value in (("version", "4.5"), ("quantization_config", {}), ("layer_types", [])):
            src = checkpoint()
            src.config[key] = value
            with self.assertRaises(S.ConvertError):
                O.language_model(src)
        for key in ("unknown.weight", "llm.mtp.weight"):
            src = checkpoint()
            src.order.append(key)
            with self.assertRaises(S.ConvertError):
                O.language_model(src)

    def test_expert(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "expert"
            with path.open("wb") as f:
                def store(data):
                    offset = f.tell()
                    f.write(data)
                    return path, offset

                mats = []
                source = []
                rng = np.random.default_rng(31)
                for gs in (4., 2., 8.):
                    codes = rng.integers(0, 256, (64, 32), dtype=np.uint8)
                    scales = rng.integers(0, 127, (64, 4), dtype=np.uint8)
                    mats.append((store(codes), store(scales), store(struct.pack("<f", gs))))
                    source.append((codes, scales))
            def pack():
                return O._packed_job(([(7, mats)], 64, 64, 8))

            data = pack()
            self.assertEqual(data[-24:], struct.pack("<4f8x", .25, .5, .125, 0.))
            for block, (codes, scales) in zip(np.frombuffer(data[:-24], np.uint8).reshape(3, 64, 36), source):
                np.testing.assert_array_equal(block[:, :4], scales)
                # Each 16-value group stores lanes i and i+8 in one byte in the Basalt layout.
                packed = block[:, 4:].reshape(-1, 8)
                lanes = np.concatenate((packed & 15, packed >> 4), axis=1)
                np.testing.assert_array_equal(lanes[:, ::2] | (lanes[:, 1::2] << 4), codes.reshape(-1, 8))
            with path.open("r+b") as f:
                f.seek(mats[0][-1][1])
                f.write(struct.pack("<f", float("nan")))
            self.assertIn("invalid NVFP4 scale", pack())

    def test_subnormal_q8_scales(self):
        with np.errstate(over="raise", invalid="raise"):
            self.assertEqual(quant_codecs.q8_0(np.full((1, 32), 1e-37, np.float32)), bytes(34))


if __name__ == "__main__":
    unittest.main()
