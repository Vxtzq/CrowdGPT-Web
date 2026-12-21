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

## How it works

- `index.html` is the trainer page.
- `static/webgpu_backend.js` creates the WebGPU device and tracks VRAM.
- `static/webgpu_kernels.js` contains the WGSL kernels.
- `static/webgpu_model.js`, `webgpu_forward.js`, `webgpu_backward.js` and `webgpu_optimizer.js` stream the weights and train the model.
- `static/webgpu_delta.js` builds the sparse delta bundle.
- `static/browser_client.js` handles the CrowdGPT account, coordinator API and dataset downloads.

The default coordinator is `https://server.crowdgpt.net`. Model weights and dataset chunks are fetched from Hugging Face.

## License

GPL-3.0. See [LICENSE](LICENSE).
