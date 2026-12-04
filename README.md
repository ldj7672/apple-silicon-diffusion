# SD-Turbo on Apple Silicon

Run the public [SD-Turbo checkpoint](https://huggingface.co/stabilityai/sd-turbo) at 512 × 512 on PyTorch MPS. The default uses the original decoder. Select `tiny-vae` for faster previews with [TAESD](https://huggingface.co/madebyollin/taesd).

## Setup

Use Apple Silicon macOS and Python 3.12. The first run downloads about 2.6 GB of FP16 weights to the Hugging Face cache. Add `--offline` whenever the weights are already cached.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python turbo.py generate "A research rover on a rocky shoreline"
```

## Preview a few seeds and finalize one image

```sh
.venv/bin/python turbo.py generate "A research rover on a rocky shoreline" \
  --mode tiny-vae --count 3 --seed 47 --save-latents --output outputs/rover.png
.venv/bin/python turbo.py decode outputs/rover-2.safetensors --output outputs/selected.png
```

The first command encodes the prompt once, uses a separate seed per image, and saves each denoised latent. The second command uses the original VAE alone to decode the selected latent. Both profiles run the base model's 1-step scheduler. TAESD changes image details, so use the original decoder to reproduce baseline output.

## M3 MacBook Air measurements

Apple M3, 16 GB, macOS 15.5, PyTorch 2.15.0 and Diffusers 0.43.0. Each median covers 15 warm images across three paired prompts and seeds. Generation uses FP16, 512 × 512, one denoising step and a guidance scale of zero. End-to-end timing starts after warmup and measures prompt encoding, denoising, decoding and conversion to an image. Stage measurements synchronize MPS separately.

| Mode | Median time per image | Median VAE time |
| --- | ---: | ---: |
| Original VAE | 1,029 ms | 713 ms |
| TAESD | 384 ms | 48 ms |
| Original VAE, channels-last | 1,189 ms | 775 ms |
| TAESD, channels-last | 454 ms | 45 ms |

TAESD reduced total latency by 63% on this run. Its pixel PSNR against the baseline ranged from 22.4 to 29.3 dB across the three examples. Use the paired PNGs to inspect changes in image details.

For six seeds on one prompt, caching its encoding changed TAESD's median generation time from 375 ms to 332 ms, with pixel-identical output for each pair. Decoding the saved latents with the original VAE reproduced the baseline pixels for all three benchmark prompts.

## Reproduce

```sh
.venv/bin/python turbo.py benchmark --repeats 5
```

The command saves the raw timings, phase measurements, prompts and paired PNGs under `outputs/benchmark`. The model and TAESD revisions are pinned in `turbo.py`.
