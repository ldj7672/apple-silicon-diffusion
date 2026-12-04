import tempfile
import unittest
from pathlib import Path

from silicon_diffusion.profiles import (
    MODELS,
    latent_metadata,
    resolve_latent_profile,
    resolve_profile,
)


class ProfileTests(unittest.TestCase):
    def test_builtin_latent_reopens_with_correct_model_and_size(self):
        for profile in MODELS.values():
            with self.subTest(model=profile.name):
                header = latent_metadata(profile, 384, 512)
                self.assertEqual(
                    resolve_latent_profile(header, None), (profile, 384, 512)
                )
                other = "sdxl-turbo" if profile.family == "sd" else "sd-turbo"
                with self.assertRaisesRegex(ValueError, "originating checkpoint"):
                    resolve_latent_profile(header, other)

    def test_legacy_sd_turbo_latent(self):
        profile = MODELS["sd-turbo"]
        header = {
            "model": profile.checkpoint.source,
            "revision": profile.checkpoint.revision,
        }
        self.assertEqual(resolve_latent_profile(header, None), (profile, 512, 512))

    def test_custom_profile_resolves_relative_checkpoint_and_requires_explicit_selection(
        self,
    ):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "example.toml"
            path.write_text(
                'name = "custom"\nfamily = "sdxl"\nwidth = 384\nsteps = 3\n'
                '[checkpoint]\nsource = "./snapshots/my-model"\n',
                encoding="utf-8",
            )
            profile = resolve_profile(str(path))
            self.assertEqual(
                profile.checkpoint.source,
                str(path.parent.resolve() / "snapshots/my-model"),
            )
            self.assertEqual(profile.steps, 3)
            header = latent_metadata(profile, profile.width, profile.height)
            with self.assertRaisesRegex(ValueError, "Specify --model"):
                resolve_latent_profile(header, None)
            self.assertEqual(
                resolve_latent_profile(header, str(path)), (profile, 384, 512)
            )

    def test_invalid_image_size_is_rejected(self):
        header = latent_metadata(MODELS["sd-turbo"], 513, 512)
        with self.assertRaisesRegex(ValueError, "dimensions"):
            resolve_latent_profile(header, None)


if __name__ == "__main__":
    unittest.main()
