# Third-Party Notices & Upstream Licensing Disclaimer

## IMPORTANT: Upstream Third-Party Model Weights & Territorial License Notice

**ZERO third-party model weights, checkpoints, LoRA adapters, ONNX binaries, or derived model tensors are distributed in this repository.**

Specifically, Iternal Technologies, Inc. does **NOT** bundle, host, mirror, or redistribute:
- `MiniMaxAI/MiniMax-H3` checkpoints, DiT weights, VAEs, tokenizers, or derived weight/activation subspaces (including `e1_pure_music_basis.safetensors` — users who hold lawful local access to upstream weights may reproduce that basis locally via `opt_h3_gb10/exp_e1_audio_music_abliteration.py`);
- `Qwen/Qwen3-VL-32B-Instruct` or `Qwen/Qwen4-35B-A3B-FP8` model weights or packed `.iie` / `.iie_engram` / `.iie_tok` binary files;
- `NVlabs` `Sol-H3-VAE` weights or `Sol-Attn` compiled AOT objects;
- `OpenVDN` / `VDN-H3` checkpoints;
- Community LoRA weights or third-party upscaler models; or
- OpenCV Zoo ONNX weights (`face_detection_yunet_2023mar.onnx`).

All packers, runtime engines, and experiment scripts in this repository operate strictly on model weights independently acquired by the user directly from their respective upstream publishers. **You are solely responsible for reviewing and complying with every upstream model license, acceptable-use policy, export-control rule, and territorial restriction — including any geographic or commercial restrictions imposed by MiniMax on MiniMax-H3 weights.**

---

## External Frameworks, Toolchains & Research Dependencies

The code in this repository interfaces with or cites the following external projects, each governed exclusively by its own upstream license (none of their proprietary binaries or weights are redistributed here):

| Component | Upstream Project / Publisher | License | How Used |
| :--- | :--- | :--- | :--- |
| **FastVideo** | `hao-ai-lab/FastVideo` | Apache-2.0 | Reference PyTorch DiT/VAE pipeline & parity validation |
| **Diffusers / Transformers / Safetensors** | Hugging Face | Apache-2.0 | Tokenizer loading, tensor I/O, PyTorch pipeline helpers |
| **PyTorch** | PyTorch Foundation | BSD-3-Clause | Training, reference validation, server orchestration |
| **NVIDIA CUTLASS & CuTe DSL** | NVIDIA Corporation | BSD-3-Clause | Header-only C++ templates & AOT CuTe `sm_120` kernel runtime (externally installed) |
| **NVIDIA CUDA Toolkit, cuBLASLt, cuDNN 9** | NVIDIA Corporation | NVIDIA CUDA / cuDNN EULA | Externally installed GPU runtime & math libraries |
| **Sol-Attn & Sol-H3-VAE** | NVlabs | External (upstream NVlabs terms) | Optional external sparse-attention & fast VAE backends |
| **OpenVDN / VDN-H3 (`vdn-minimax-h3`)** | OpenVDN Authors | External (upstream repository terms) | External long-take Video DeltaNet architecture & weights accelerated by `libiie_h3_openvdn.so` |
| **Qwen3-VL & Qwen4 (`Qwen4-35B-A3B-FP8`)** | Alibaba / Qwen Team | Apache-2.0 | External VLM/LLM teacher & student weights |
| **OpenCV & OpenCV Zoo YuNet** | OpenCV Contributors | Apache-2.0 / MIT | Image processing (`cv2`) & optional externally downloaded YuNet ONNX face detector for Track 4.4 |
| **Community MiniMax-H3 LoRAs & Upscalers** | Hugging Face community authors (`fal`, `larryvrh`, `Imagineer13`, `vpakarinen`, `Efficient-Large-Model`, `LBH-123-AI`, `cinemagrade`) | External (per-model HF license) | Optional external adapters benchmarked in `opt_h3_gb10/` scripts; zero weights or unattributed third-party modules are bundled |
| **`inference-optimisation-skill`** | Sybil Solutions | MIT License | Roofline ceiling measurement & structured optimization ledger methodology referenced in `PLAN.md` / `THEORY.md` |

---

## Independent Clean-Room Trademark Disclaimer (ARRI / REVEAL)

`opt_h3_gb10/arri_filmic_grade.py` is an independent, clean-room mathematical implementation of scene-linear filmic tone mapping, highlight roll-off, chromatic halation, and fine 35mm-style grain finishing inspired by general digital-intermediate cinema workflows.

**"ARRI," "ALEXA," and "REVEAL"** are registered trademarks of **Arnold & Richter Cine Technik GmbH & Co. Betriebs KG**. Iternal Technologies, Inc. is not affiliated with, sponsored by, or endorsed by ARRI, and no proprietary ARRI LUTs, color science matrices, SDKs, or software components are included in this repository.

All other product names, logos, and trademarks are the property of their respective owners and are used strictly for technical identification and benchmark attribution.
