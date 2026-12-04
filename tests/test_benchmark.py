import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from silicon_diffusion.mps import load_benchmark_cases, profile_stages


class BenchmarkTests(unittest.TestCase):
    def test_case_names_colliding_on_macos_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cases.json"
            cases = [
                {"name": name, "prompt": "", "seed": 1} for name in ("Scene", "scene")
            ]
            path.write_text(json.dumps(cases), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "unique"):
                load_benchmark_cases(path)

    def test_phase_profiler_restores_methods_when_generation_fails(self):
        class Pipeline:
            def encode_prompt(self):
                return "encoded"

        pipe = Pipeline()
        pipe.unet = SimpleNamespace(forward=lambda: "output")
        pipe.vae = SimpleNamespace(decode=lambda: "decoded")
        original_forward = pipe.unet.forward
        stages = {}

        with self.assertRaisesRegex(RuntimeError, "generation failed"):
            with profile_stages(pipe, torch.device("cpu"), stages):
                self.assertEqual(pipe.encode_prompt(), "encoded")
                self.assertIn("text_encoder", stages)
                raise RuntimeError("generation failed")

        self.assertNotIn("encode_prompt", vars(pipe))
        self.assertIs(pipe.unet.forward, original_forward)


if __name__ == "__main__":
    unittest.main()
