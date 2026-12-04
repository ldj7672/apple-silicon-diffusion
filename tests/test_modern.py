import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from silicon_diffusion.metal import (
    MODELS,
    Model,
    Weight,
    build_command,
    read_profile,
    render,
    resolve_assets,
)


class ModernProfilesTests(unittest.TestCase):
    def test_distilled_qwen_keeps_its_published_step_schedule(self):
        model = MODELS["qwen-image-2.1-turbo"]
        weights = {role: Path(role) for role in ("diffusion", "encoder", "vae")}
        args = SimpleNamespace(prompt="A teapot", seed=47, width=512, height=512)
        cmd = build_command(
            Path("sd-cli"), model, weights, args, Path("out.png"), False
        )
        self.assertEqual(cmd[cmd.index("--steps") + 1], "8")
        self.assertEqual(cmd[cmd.index("--sigmas") + 1], "qwen-image-2.1-turbo")
        self.assertEqual(cmd[cmd.index("--cfg-scale") + 1], "1.0")

    def test_flux_comparison_varies_flash_attention_only(self):
        model = MODELS["flux3-klein"]
        weights = {role: Path(role) for role in ("diffusion", "encoder", "vae")}
        args = SimpleNamespace(prompt="Here's a teapot", seed=47, width=512, height=512)
        make_baseline = build_command(
            Path("sd-cli"), model, weights, args, Path("out.png"), False
        )
        make_flash = build_command(
            Path("sd-cli"), model, weights, args, Path("out.png"), True
        )
        idx = make_baseline.index("--flash-attn") + 1
        self.assertEqual(make_baseline[idx], "off")
        self.assertEqual(make_flash[idx], "off,diffusion=on")
        make_baseline[idx] = make_flash[idx]
        self.assertEqual(make_baseline, make_flash)

    def test_preview_only_replaces_the_qwen_decoder(self):
        model = MODELS["qwen-image-2.1-turbo"]
        weights = {
            role: Path(role) for role in ("diffusion", "encoder", "vae", "tiny_vae")
        }
        args = SimpleNamespace(prompt="A teapot", seed=47, width=512, height=512)
        original = build_command(
            Path("sd-cli"), model, weights, args, Path("out.png"), False
        )
        preview = build_command(
            Path("sd-cli"), model, weights, args, Path("out.png"), False, tiny=True
        )
        idx = original.index("--vae")
        self.assertEqual(preview[idx : idx + 2], ["--taesd", "tiny_vae"])
        original[idx : idx + 2] = preview[idx : idx + 2]
        self.assertEqual(original, preview)

    def test_recipe_resolves_local_weights_relative_to_profile(self):
        with TemporaryDirectory() as directory:
            profile = Path(directory) / "recipe.toml"
            profile.write_text(
                "steps = 8\n"
                'diffusion = "./weights/diffusion.gguf"\n'
                'encoder = "./weights/encoder.gguf"\n'
                '[vae]\nrepo = "owner/model"\nrevision = "a123"\nfilename = "vae.safetensors"\n',
                encoding="utf-8",
            )
            model = read_profile(str(profile))
        self.assertEqual(model.steps, 8)
        self.assertEqual(
            model.diffusion, profile.parent.resolve() / "weights/diffusion.gguf"
        )
        self.assertEqual(model.vae, Weight("owner/model", "a123", "vae.safetensors"))

    def test_success_status_without_an_image_cannot_reuse_a_previous_output(self):
        model = MODELS["flux3-klein"]
        weights = {role: Path(role) for role in ("diffusion", "encoder", "vae")}
        args = SimpleNamespace(
            model="flux3-klein", prompt="A teapot", seed=47, width=512, height=512
        )
        with (
            TemporaryDirectory() as directory,
            patch("silicon_diffusion.metal.subprocess.run"),
        ):
            output = Path(directory) / "result.png"
            output.write_bytes(b"previous output")
            with self.assertRaisesRegex(ValueError, "Generation failed"):
                render(Path("sd-cli"), model, weights, args, output, flash=False)
            self.assertEqual(output.read_bytes(), b"previous output")

    def test_preview_assets_skip_the_full_decoder(self):
        with TemporaryDirectory() as directory:
            diffusion, encoder, decoder = (
                (Path(directory) / name).resolve() for name in ("dit", "encoder", "tae")
            )
            for path in (diffusion, encoder, decoder):
                path.touch()
            model = Model(diffusion, encoder, Path("missing vae"), 8, tiny_vae=decoder)
            args = SimpleNamespace(
                diffusion=None, encoder=None, vae=None, tiny_vae=True
            )
            assets = resolve_assets(model, args, tiny=True, reference=False)
        self.assertEqual(
            assets, {"diffusion": diffusion, "encoder": encoder, "tiny_vae": decoder}
        )


if __name__ == "__main__":
    unittest.main()
