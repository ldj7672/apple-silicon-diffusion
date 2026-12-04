# Single-frame VAE convolution

This optional C++ patch targets causal convolutions in the Wan-family VAE. A single input frame with no cached frames and zero causal padding overlaps only the final temporal kernel tap. The patch passes that tap to the existing 2D convolution path and lets the convolution handle spatial zero padding. The existing path handles cached frames, circular padding and shapes outside those conditions. [Upstream one-frame convolution change](https://github.com/leejet/stable-diffusion.cpp/pull/2038)

## Results on a 16 GiB M3 MacBook Air

Both binaries used the same stable-diffusion.cpp revision, full VAE checkpoint and input latent. Each process ran one warmup before timing. The baseline and candidate ran in alternating pair order. For this experiment the patched C++ component was rebuilt and relinked with the other objects from the baseline Metal build.

| VAE | Output size | Warm decodes per version | Stock → patched median | Maximum 8-bit difference |
| --- | ---: | ---: | ---: | ---: |
| Qwen Image | 256 × 256 | 2 | 17.205 → 0.61 s | 2 / 255 |
| Qwen-Image 2.1 | 512 × 512 | 4 | 6.22 → 6.155 s | 0 / 255 |

The older Qwen Image VAE was about 28× faster for decoding in this sample. Qwen-Image 2.1 already benefits from upstream's 2D path and showed similar timings here, with bit-identical FP32 output. The measurements cover the decode graph. The rectangular circular-padding and CPU checks also preserved the Qwen-Image 2.1 FP32 output. A two-latent-frame check on the older VAE produced five frames with a maximum 8-bit difference of 1. [Raw times, model revisions and image differences](results.json)

## Build a candidate

Run this from the project root. The separate build lets you compare the candidate with the stock runtime installed by `silicon-diffusion setup-metal`.

```sh
src=outputs/native-vae-source
revision=5fdf590e4aa44598bdaeec3fbfa956aaed98b609
mkdir -p outputs
git init "$src"
git -C "$src" fetch --depth 1 https://github.com/leejet/stable-diffusion.cpp.git "$revision"
git -C "$src" checkout --detach "$revision"
git -C "$src" submodule update --init --recursive --depth 1 -- ggml thirdparty/libwebp thirdparty/libwebm
git -C "$src" apply "$PWD/experiments/wan-single-frame-vae/optimization.patch"
cmake -S "$src" -B outputs/native-vae-build -DCMAKE_BUILD_TYPE=Release \
  -DSD_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DSD_SERVER_BUILD_FRONTEND=OFF
cmake --build outputs/native-vae-build --target sd-cli --parallel 3
```

## Compare on one saved latent

For Qwen-Image 2.1 Turbo, use the pinned full VAE path from `silicon-diffusion prefetch --model qwen-image-2.1-turbo` and produce a denoised latent with [the Qwen sampling example](../../docs/performance.md#reproduce-the-qwen-fixed-latent-comparison). Set `VAE` and `LATENT` to those paths.

```sh
stock="$HOME/.cache/silicon-diffusion/5fdf590e4aa4/bin/sd-cli"
candidate=outputs/native-vae-build/bin/sd-cli
script=experiments/wan-single-frame-vae/benchmark.dgl
mkdir -p outputs/native-vae

run_decode() {
  "$1" -M dgl --mmap -v --script "$script" \
    --dgl-arg "vae_path=$VAE" --dgl-arg "latent_path=$LATENT" \
    --dgl-arg "output_path=outputs/native-vae/$2.npy" \
    --dgl-arg 'warm_samples=[1,2]' > "outputs/native-vae/$2.log" 2>&1
}

run_decode "$stock" stock-1
run_decode "$candidate" candidate-1
run_decode "$candidate" candidate-2
run_decode "$stock" stock-2
```

The script saves the FP32 image from the warmup. The next two `computing vae decode graph completed` entries give the timed samples. To reproduce the original Qwen Image experiment, use its pinned VAE, convert the original Qwen 2.1 decode to RGB, resize it to 256 × 256 with Pillow's Lanczos filter, and produce a latent with [the image fixture script](qwen-image-fixture.dgl). Pass `--dgl-arg family=qwen_image` and `--dgl-arg 'warm_samples=[1]'` to the benchmark.
