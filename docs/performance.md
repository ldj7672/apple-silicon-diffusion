# Apple Silicon performance

All measurements here use a MacBook Air with Apple M3, 16 GiB unified memory and macOS 15.5. Each comparison keeps the inference runtime fixed and changes the setting identified in the table. Metal results use stable-diffusion.cpp at `5fdf590e4aa4`. MPS results use PyTorch 2.15.0 and Diffusers 0.43.0.

## Runtime and project scope

| Path | Supplied by upstream | Supplied by this project |
| --- | --- | --- |
| FLUX.3 and Qwen Image 2.1 | stable-diffusion.cpp supplies Metal kernels, GGUF model execution, memory mapping, offload, Flash Attention and decoder selection. | One CLI configures the pinned runtime, Q4 components and model schedules, and reports the time, memory and pixel differences for paired runs. |
| SD and SDXL | Diffusers and PyTorch provide the model pipelines, MPS kernels, offload and decoder modules. | The workflow reuses prompt embeddings across seeds, saves and reloads a denoised latent, and runs the original decoder on the selected preview without repeating denoising. |

The reference for each comparison runs the same engine and hardware, with the original decoder or the stated reference setting. The public model authors supply the distilled checkpoints and tiny decoders. [stable-diffusion.cpp FLUX.3 guide](https://github.com/leejet/stable-diffusion.cpp/blob/5fdf590e4aa44598bdaeec3fbfa956aaed98b609/docs/models/flux3.md) · [stable-diffusion.cpp Qwen guide](https://github.com/leejet/stable-diffusion.cpp/blob/5fdf590e4aa44598bdaeec3fbfa956aaed98b609/docs/models/qwen_image_2.1.md) · [Diffusers MPS guide](https://huggingface.co/docs/diffusers/optimization/mps)

## Model generation

### Metal with Q4 GGUF

The measurements used cached weights, 512 × 512 images and seed 47. Each row is one pair of fresh processes, with the baseline first. Both runs use the original decoder. Whole-run time includes process startup, runtime initialization and model loading. Peak footprint is the macOS process counter from `/usr/bin/time -l`.

| Model | Steps | Whole run, baseline → Flash Attention | Sampling, baseline → Flash Attention | Process peak footprint, baseline → Flash Attention | RGB MAE |
| --- | ---: | ---: | ---: | ---: | ---: |
| FLUX.3 Image Klein | 16 | 187.60 → 187.18 s | 154.33 → 156.66 s | 3.19 → 3.20 GiB | 0.034 |
| Qwen-Image 2.1 Turbo | 8 | 212.83 → 136.54 s | 162.47 → 111.02 s | 4.38 → 4.36 GiB | 0.087 |

FLUX.3 whole-run time stayed within 0.3% in this pair. In the Qwen pair, prompt encoding itself changed from 34.82 s to 13.71 s, although the setting applies to the denoiser. Its first sampling step also changed from 64.35 s to 19.65 s. The observed differences include run-order effects such as cache warming. RGB MAE is on a 0–255 scale. [Raw samples and pinned weights](../examples/m3-16gb/results.json)

```sh
silicon-diffusion benchmark \
  "A teal ceramic teapot on a wooden table in a sunlit studio, side lighting, product photograph" \
  --model qwen-image-2.1-turbo --seed 47 --width 512 --height 512 --repeats 2 \
  --output-dir outputs/qwen-flash
```

Use the same command with `--model flux3-klein` for FLUX.3. The CLI alternates which configuration goes first across pairs, and records process and stage times, peak footprint and image differences in `benchmark.json`.

### SD-Turbo on MPS

Each median covers 15 warm images across three paired prompts and seeds. Generation uses FP16, 512 × 512, one denoising step and guidance zero. End-to-end timing covers prompt encoding, denoising, decoding and image conversion. Stage timings synchronize MPS separately.

| Configuration | Median per image | Median VAE time |
| --- | ---: | ---: |
| Original decoder | 1,029 ms | 713 ms |
| TAESD | 384 ms | 48 ms |
| Original decoder, channels-last | 1,189 ms | 775 ms |
| TAESD, channels-last | 454 ms | 45 ms |

Using TAESD cut median image time by 63% on this run, with 22.4–29.3 dB PSNR against the original decoder. For six seeds of the same prompt, reusing its encoding changed TAESD median generation time from 375 ms to 332 ms. Each pair had identical pixels. Using the original VAE on the saved latents reproduced the baseline pixels for all three prompts.

```sh
silicon-diffusion benchmark --model sd-turbo --repeats 5
```

## Decoder-only comparisons

| Model | Warm samples per decoder | Original median | Compact decoder median | RGB PSNR |
| --- | ---: | ---: | ---: | ---: |
| Qwen-Image 2.1 Turbo | 6 | 6.18 s | 0.19 s (TAEQI2.1) | 34.19 dB |
| SDXL-Turbo | 5 | 892 ms | 49 ms (TAESDXL) | 33.3 dB |

For Qwen, both decoders used the same saved DiT latent for a 512 × 512 image, with their respective native input conversions. Both ran in one Metal process, with one warmup per decoder and alternating pair order. The logged decode graph ranged from 6.10 to 6.24 s with the original decoder and from 0.18 to 0.22 s with TAEQI2.1. Its median was about 32.5× faster for this stage. This timer covers decoding and the runtime's output scaling. Prompt encoding, denoising, latent conversion and PNG writing are outside it. The original decode matched the RGB pixels from the normal generation command on this sample. [Raw times and image differences](../examples/m3-16gb/qwen-fixed-latent.json) · [TAEQI2.1 model](https://huggingface.co/madebyollin/taeqi2_1)

The SDXL test also alternated decoders on one saved 512 × 512 latent. The original VAE reproduced the full pipeline's pixels for that latent.

### Reproduce the Qwen fixed-latent comparison

After installing the Metal runtime, fetch the pinned components and run both scripts from the checkout. The first script runs the 8-step Turbo schedule once and saves the denoised DiT latent. The second applies each decoder's native latent conversion to the same saved tensor, then measures both decoders in one Metal process.

```sh
weights=$(silicon-diffusion prefetch --model qwen-image-2.1-turbo --tiny-vae)
weight_path() {
  printf '%s\n' "$weights" | sed -n "s/^${1}[[:space:]][[:space:]]*//p"
}
sd_cli="$HOME/.cache/silicon-diffusion/5fdf590e4aa4/bin/sd-cli"
out=outputs/qwen-fixed-latent
mkdir -p "$out"

"$sd_cli" -M dgl --backend MTL0 --mmap --script examples/m3-16gb/qwen-sample.dgl \
  --dgl-arg "model_path=$(weight_path diffusion)" \
  --dgl-arg "text_path=$(weight_path encoder)" \
  --dgl-arg "vae_path=$(weight_path vae)" \
  --dgl-arg "output_path=$out/latent.npy"

"$sd_cli" -M dgl --backend MTL0 --mmap --script examples/m3-16gb/qwen-decode.dgl \
  --dgl-arg "vae_path=$(weight_path vae)" \
  --dgl-arg "tiny_path=$(weight_path tiny_vae)" \
  --dgl-arg "latent_path=$out/latent.npy" \
  --dgl-arg "original_path=$out/original.png" \
  --dgl-arg "preview_path=$out/preview.png" > "$out/decode.log" 2>&1
```
