# CrowdGPT Web

Browser trainer for CrowdGPT, powered by WebGPU. It runs the real forward pass, backward pass and AdamW on packed bf16 model weights, then builds and uploads a sparse delta to the CrowdGPT coordinator.

## Run locally

Serve the folder with any static HTTP server:

```bash
python3 -m http.server 8080
```

Open `http://localhost:8080/` in a WebGPU-capable browser. Opening `index.html` directly with `file://` also works, without the browser weight cache.

On Linux, Chrome may need its Vulkan WebGPU flags:

```bash
google-chrome --enable-unsafe-webgpu --enable-features=Vulkan --use-angle=vulkan
```

## Tests

```bash
node --test tests/*.test.js
```

They need Node and no GPU or network. CI runs them on Node 24. They check the delta format, the order of the training windows, the weight layout, sign-in storage and the translations. `tests/fixtures/desktop.json` comes from the desktop client's own code, see `tests/make_fixtures.py`. The WebGPU kernels are not covered.

## How it works

Live tasks train Crowd-v1.7. The v1.6 code is still there for v1.6 tasks.

- `index.html` is the trainer page.
- `static/train.js` and `static/train.css` drive the page UI. `static/site.css` and `static/fonts/` hold the shared site look.
- `static/i18n.js` has the page translations.
- `static/webgpu_backend.js` creates the WebGPU device and tracks VRAM.
- `static/webgpu_kernels.js` contains the shared WGSL kernels.
- `static/webgpu_model.js` holds the v1.6 and v1.7 configs, the flat bf16 safetensors layout and the weight streaming.
- `static/webgpu_v17.js` and `static/webgpu_v17_backward.js` are the Crowd-v1.7 forward and backward passes.
- `static/webgpu_forward.js` and `webgpu_backward.js` hand v1.7 models to those two files. Their own forward and backward are the v1.6 path (legacy).
- `static/webgpu_optimizer.js` is AdamW with packed bf16 weights and dense moments, and sparse Engram rows with fp32 moments.
- `static/webgpu_trainer.js` runs the training loop. On v1.7 it uses the task's batch size, accumulation and warmup the way the desktop client does.
- `static/webgpu_delta.js` builds the sparse delta bundle (SPK1, or SPK3 when a v1.7 task asks for it).
- `static/webgpu_tokenizer.js` decodes token ids so the page can show predictions.
- `static/browser_client.js` handles the CrowdGPT account, coordinator API and dataset downloads.

The page is served at `https://train.crowdgpt.net`. The default coordinator is `https://server.crowdgpt.net`. Model weights and dataset chunks are fetched from Hugging Face.

## License

GPL-3.0. See [LICENSE](LICENSE).
