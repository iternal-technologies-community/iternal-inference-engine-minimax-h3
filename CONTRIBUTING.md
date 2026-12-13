# Contributing to Iternal Inference Engine: MiniMax H3 (`iie-h3-c`, `iie-gb10` & `HyperBridge-AV`)

Thank you for your interest in contributing to this research and bare-metal CUDA engineering project!

## Before You Contribute

> **Important License & CLA Notice:** This repository is governed by the [Iternal Community & Academic License Agreement](./LICENSE) (free for individuals and non-commercial academic research; commercial license required for all companies via `launch@iternal.ai`). By submitting a pull request, patch, or other contribution, you agree to the **Contribution License in Section 2.4 of `./LICENSE`**, granting Iternal Technologies, Inc. a perpetual, worldwide, non-exclusive, royalty-free, irrevocable license to use, modify, distribute, and incorporate your contribution in all products (including proprietary and commercial offerings). You also represent that you are the original author of your contribution or have sufficient rights to grant this license.

## Strict Zero-Weights & Zero-Secrets Policy

Pull requests will be rejected automatically if they include:
- Any model weights, LoRA files, ONNX models, or derived tensors (`*.safetensors`, `*.iie`, `*.iie_engram`, `*.iie_tok`, `*.pt`, `*.pth`, `*.onnx`, `*.gguf`)
- Any unattributed third-party vendored source files
- Any API keys, Hugging Face tokens, private LAN IPs, SSH credentials, or user-specific absolute paths (`/Users/...`, `/home/...`)
- Large raw media dumps (`*.mp4`, `*.wav`, raw per-frame PNG sequences)

## How to Contribute

1. Fork the repository and create a branch from `main`:
   ```bash
   git checkout -b feat/your-change
   ```
2. Keep pull requests focused (one kernel optimization, bug fix, or experiment per PR).
3. Parameterize all paths and service URLs via CLI arguments or environment variables (`IIE_URL`, `H3_PHASE_B_DIR`, `HF_HUB_CACHE`, `Path(__file__).resolve()`).
4. Run verification checks before opening a PR:
   ```bash
   # Verify all Python scripts compile cleanly
   python3 -m compileall -q experiments opt_h3_gb10 server iie-gb10/python iie-gb10/tools iie-h3-c/python iie-h3-c/tools scripts

   # Build bare-metal CUDA engines (on CUDA 13.0 / sm_121 host)
   make -C iie-gb10
   make -C iie-h3-c
   ```
5. Include measured latency, VRAM, and numerical parity metrics (cosine similarity / PSNR / max abs error) for any kernel or numerical optimization PR.

## Contact

- **Commercial & Enterprise Licensing:** [launch@iternal.ai](mailto:launch@iternal.ai)
- **Website:** [https://iternal.ai](https://iternal.ai)
