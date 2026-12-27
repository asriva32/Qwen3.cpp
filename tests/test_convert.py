"""convert.py must read rope_theta from both config layouts, validate it and
reject partial rotary embeddings.

Standard library only: torch and safetensors are replaced by empty stand-ins,
since reading the config needs neither.
"""

import sys
import types
import unittest
from pathlib import Path

torch = types.ModuleType("torch")
for name in ("float32", "float16", "bfloat16", "uint8", "int32"):
    setattr(torch, name, name)
sys.modules["torch"] = torch
sys.modules["safetensors"] = types.ModuleType("safetensors")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import convert  # noqa: E402

BASE = {
    "architectures": ["Qwen3ForCausalLM"],
    "hidden_act": "silu",
    "hidden_size": 40,
    "intermediate_size": 72,
    "head_dim": 12,
    "num_hidden_layers": 2,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 97,
    "max_position_embeddings": 4096,
    "bos_token_id": 0,
    "eos_token_id": 1,
    "rms_norm_eps": 1e-6,
}


def theta(**rope) -> float:
    return convert.Metadata.from_config({**BASE, **rope}, "bf16").rope_theta


class RopeThetaTest(unittest.TestCase):
    def test_flat_published_config(self):
        self.assertEqual(theta(rope_theta=1000000, rope_scaling=None), 1e6)

    def test_transformers_v5_config(self):
        parameters = {"rope_type": "default", "rope_theta": 1000000.0}
        self.assertEqual(theta(rope_parameters=parameters), 1e6)

    def test_default_rope_scaling_is_accepted(self):
        self.assertEqual(theta(rope_theta=5e5, rope_scaling={"type": "default"}), 5e5)

    def check_error(self, message, **rope):
        with self.assertRaisesRegex(ValueError, message):
            theta(**rope)

    def test_missing_theta(self):
        self.check_error("no rope_theta")
        self.check_error("no rope_theta", rope_parameters={"rope_type": "default"})

    def test_unsupported_rope_type(self):
        for key in ("rope_parameters", "rope_scaling"):
            self.check_error(
                "Unsupported RoPE type",
                **{key: {"rope_type": "yarn", "rope_theta": 1e6, "factor": 4.0}},
            )

    def test_per_layer_type_parameters(self):
        nested = {"full_attention": {"rope_type": "default", "rope_theta": 1e6}}
        self.check_error("Per-layer-type", rope_parameters=nested)

    def test_malformed_parameters(self):
        self.check_error("must be an object", rope_parameters=1e6)

    def test_conflicting_values(self):
        self.check_error(
            "conflicting",
            rope_theta=10000.0,
            rope_parameters={"rope_type": "default", "rope_theta": 1e6},
        )

    def test_invalid_theta_values(self):
        for value in (True, False, "1e6", 0, -1.0, float("nan"), float("inf")):
            with self.subTest(value=value):
                self.check_error("rope_theta must be", rope_theta=value)
                self.check_error(
                    "rope_theta must be",
                    rope_parameters={"rope_type": "default", "rope_theta": value},
                )

    def test_integer_theta_is_accepted(self):
        self.assertEqual(theta(rope_theta=1000000), 1e6)


class PartialRotaryTest(unittest.TestCase):
    def check_error(self, **config):
        with self.assertRaisesRegex(ValueError, "partial_rotary_factor"):
            theta(**config)

    def test_flat_config(self):
        for factor in (0.5, 0, 2.0, True, float("nan"), "1.0"):
            with self.subTest(factor=factor):
                self.check_error(rope_theta=1e6, partial_rotary_factor=factor)

    def test_transformers_v5_config(self):
        for factor in (0.5, 0, 2.0, True, float("nan"), "1.0"):
            with self.subTest(factor=factor):
                self.check_error(rope_parameters={
                    "rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": factor,
                })

    def test_full_rotary_is_accepted(self):
        self.assertEqual(theta(rope_theta=1e6, partial_rotary_factor=1.0), 1e6)
        self.assertEqual(theta(rope_theta=1e6, partial_rotary_factor=1), 1e6)
        parameters = {"rope_type": "default", "rope_theta": 1e6, "partial_rotary_factor": 1.0}
        self.assertEqual(theta(rope_parameters=parameters), 1e6)


if __name__ == "__main__":
    unittest.main()
