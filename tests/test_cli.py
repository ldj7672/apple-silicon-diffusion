import unittest
from contextlib import redirect_stderr
from io import StringIO
from unittest.mock import patch

from silicon_diffusion.cli import main


class CliTests(unittest.TestCase):
    def test_metal_model_preserves_prompt_and_backend_options(self):
        args = ["generate", "A teapot", "--model", "flux3-klein", "--offline"]
        with patch("silicon_diffusion.cli.metal.main") as run:
            main(args)
        run.assert_called_once_with(
            ["generate", "--model=flux3-klein", "A teapot", "--offline"],
            prog="silicon-diffusion",
        )

    def test_conflicting_backend_has_actionable_error(self):
        stderr = StringIO()
        with redirect_stderr(stderr), self.assertRaises(SystemExit) as error:
            main(["generate", "--backend", "mps", "--model", "flux3-klein"])
        self.assertEqual(error.exception.code, 2)
        self.assertIn("flux3-klein requires the metal backend", stderr.getvalue())
