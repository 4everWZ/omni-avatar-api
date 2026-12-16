<div align="center">

# Omni Inference API

**Self-hosted multimodal inference gateway — `TP=2` `Qwen4-35B-A3B` (262K context), pure-CPU full-duplex voice/vision (`omni-duplex`), `Qwen3-TTS`, `faster-whisper`, and pluggable `FLUX.2-klein` + on-demand LoRA.**

English · [简体中文](README.zh-CN.md)

[![vLLM](https://img.shields.io/badge/vLLM-Qwen4_35B_A3B_TP2-7C3AED?style=flat-square)](docs/architecture.md)
[![OpenAI Compatible](https://img.shields.io/badge/API-OpenAI_Compatible-412991?style=flat-square&logo=openai&logoColor=fff)](docs/api.md)
[![Full-Duplex WS](https://img.shields.io/badge/Realtime-Full_Duplex_WS-0EA5E9?style=flat-square)](docs/api.md)
[![Docker Compose](https://img.shields.io/badge/Deploy-Docker_Compose-2496ED?style=flat-square&logo=docker&logoColor=fff)](docs/deployment/workstation.md)
[![Dual RTX 3090](https://img.shields.io/badge/Workstation-Dual_RTX_3090-76B900?style=flat-square&logo=nvidia&logoColor=fff)](docs/deployment/workstation.md)

[Documentation](docs/README.md) · [API Contract](docs/api.md) · [Architecture](docs/architecture.md) · [Workstation Guide](docs/deployment/workstation.md)

</div>

---

A self-hosted inference gateway providing pure-CPU full-duplex voice and vision (`omni-duplex` + `Qwen3-TTS` + `faster-whisper` ASR), dual-GPU `TP=2` `Qwen4-35B-A3B` W4A16-FP8PLE long-context inference (`vLLM 0.1.dev26393`), and pluggable `FLUX.2-klein` image generation with task-scoped LoRA adapters (`--target workstation-legacy` preserves single-GPU MiniCPM-o + Qwen3.5-9B rollback).

Calling applications own their users, conversation memory, persona orchestration, and tool execution. This repository stays 100% character-, channel-, and client-agnostic, exposing standard HTTP and WebSocket inference and media endpoints.

## Highlights

- **Real-time multimodal assistant:** CPU `omni-duplex` (`omni-engine` with Silero VAD ONNX, `OMNI_DUPLEX_CAP=4`) orchestrating `omni-asr` (`faster-whisper` `small` `int8`), `llm-engine` (`llm-default`, 262K window), and GPU 1 `Qwen3-TTS-12Hz-0.6B-Base` (`omni-tts`) for Chat Completions, full-duplex Realtime WebSocket, and ASR-verified reference-voice speech synthesis (`--target workstation-legacy` preserves MiniCPM-o 8K native duplex).
- **Long-context inference:** `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` (`TP=2` across dual RTX 3090s on `vllm/vllm-openai:qwen4`, `MTP=1` with `index_share=1`, `fp8` KV, `engram disk_offload=1`) with a `262144` per-request context window, up to `8` generation sequences under `LLM_TP2_TOKEN_BUDGET=262144`, `LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`, `xgrammar` + gateway `schema_compat` sanitizer, Responses SSE, structured output, function calls, and `LLM_EXTRA_MODEL_ALIASES` LoRA routing. Also provides a low-VRAM `TP=2` profile (`0.70` util, `131K` context, TTS on GPU 0).
- **Pluggable image generation + on-demand LoRA:** Base-model-agnostic `ImageBackend` / `AdapterRegistry` / `Flux2KleinBackend` running on GPU 0 (`IMAGE_GPU_DEVICE=0`, isolated from `omni-tts` on GPU 1) with automatic `TP=2` KV release / weight offload. Exposes `GET /v1/images/capabilities` and queued multi-size `POST /v1/images/jobs` (`1024x1024`, `1344x768`, `768x1344`, `896x1152`, `1152x896`) with task-scoped LoRA mounting/unmounting (`max_adapters = 2`).
- **Shared infrastructure:** Per-application bearer credentials, independent backend admission, bounded queues, cancellation, and caller-owned response continuation.
- **Pinned deployments:** Model revisions and inference images are fixed; asset fetches are decoupled from offline serving.

## Measured Workstation Throughput (Dual RTX 3090)

From [workstation qualification](docs/deployment/workstation.md#qwen4-35b-a3b-tp2-工作站实测-ab-门禁与验收2026-12-07) and [qualification JSON](evaluations/results/qwen4-35b-a3b-workstation.json) (`A0` `TP=2` `Qwen4-35B-A3B-W4A16-FP8PLE`, `fp8` KV, `MTP=1`, `engram disk_offload=1`, `Qwen3-TTS-12Hz-0.6B-Base` resident on GPU 1):

| Workload / Metric | Measured Result |
|---|---|
| 262K KV Cache Headroom (with TTS resident) | **`2.30x`** (`603,669` tokens) |
| Non-Thinking Single-Stream (Prose / Code) | **152.92 tok/s** / **176.39 tok/s** |
| Non-Thinking 4-Way Combined | **545.26 tok/s** |
| 90s CoT-Enabled Qualification (1-Way / 4-Way) | **176.80 tok/s** / **490.56 tok/s** |
| `omni-duplex` + `faster-whisper` VRAM | **0 MiB** (pure CPU) |

## Architecture

```mermaid
flowchart LR
    Client["Client Apps<br/>(Bearer Auth)"] --> GW["Gateway (:8000)<br/>Auth · Aliases · schema_compat · Admission"]
    GW --> LLM["llm-engine (GPU 0+1 · TP=2)<br/>Qwen4-35B-A3B (262K / Low-VRAM 131K)"]
    GW --> Omni["omni-engine (CPU)<br/>omni-duplex + Silero VAD"]
    Omni --> ASR["omni-asr (CPU)<br/>faster-whisper small int8"]
    Omni --> LLM
    Omni --> TTS["omni-tts (GPU 1 or GPU 0)<br/>Qwen3-TTS-12Hz-0.6B-Base"]
    GW --> IMG["omni-images (GPU 0 · Optional)<br/>Flux2KleinBackend + AdapterRegistry (LoRA)"]
```

| Component | Responsibility |
| --- | --- |
| Gateway | Public authentication, model aliases, schema compatibility, streaming proxies, image capability discovery, and independent backend admission. |
| Omni engine (`omni-duplex`) | Pure-CPU full-duplex voice/vision orchestrator (Silero VAD ONNX, `OMNI_DUPLEX_CAP=4`), routing turns to `llm-default` with `enable_thinking=false` and `reasoning.effort="none"`. |
| LLM engine | `TP=2` `Qwen4-35B-A3B` W4A16 (`vLLM 0.1.dev26393`, `MTP=1`, `fp8` KV, `engram disk_offload=1`, `262144` context, `8` seqs). |
| TTS worker (`omni-tts`) | Zero-shot voice-cloning `Qwen3-TTS-12Hz-0.6B-Base` (optional `1.7B-Base` or CPU `Genie-TTS`). |
| ASR worker (`omni-asr`) | Pure-CPU `faster-whisper` (`small` `int8`) offline transcription for `/v1/audio/transcriptions`, speech verification, and duplex turns. |
| Image worker (`omni-images`, optional) | Pluggable `ImageBackend` + `AdapterRegistry` (`Flux2KleinBackend`) on GPU 0 (draining TP=2 LLM KV/weights as needed) or on a dedicated node. |

The validated workstation layout uses **two RTX 3090s** (`--target workstation-legacy` and AGX Orin profiles provide rollback and edge hardware evaluation paths). See [architecture](docs/architecture.md) and [deployment profiles](docs/deployment/workstation.md).

## Quick start

Run the deployment on a Linux NVIDIA workstation with Docker Engine, a recent Docker Compose plugin, NVIDIA Container Toolkit, and Python 3.12+. Python drives the deployment entrypoint; service dependencies run inside containers.

From the repository root:

```sh
cp .env.example .env
```

Set **different random values** for `OMNI_GATEWAY_TOKEN`, `OMNI_GATEWAY_ADMIN_TOKEN`, `OMNI_ASR_INTERNAL_TOKEN`, and `OMNI_TTS_INTERNAL_TOKEN`. Set `OMNI_MODEL_DATA` to storage with enough space for the pinned model snapshots. The [.env example](.env.example) documents available settings.

Create the shared application network once, then build, download, and start:

```sh
docker network create omni-api
python tools/compose.py -- build llm-engine omni-tts omni-asr omni-engine omni-gateway
python tools/compose.py -- --profile assets run --rm llm-model-fetch
python tools/compose.py -- --profile assets run --rm tts-model-fetch
python tools/compose.py -- --profile assets run --rm vad-model-fetch
python tools/compose.py -- up -d --wait
```

For legacy single-GPU rollback use `--target workstation-legacy`; for independent nodes, the Compose entrypoint supports `--target gateway|omni|llm|images` (select one). Configure private endpoints and device placement in the [workstation guide](docs/deployment/workstation.md).

The API listens on **`http://127.0.0.1:8000`**, with a browser demo at `/`. Add `--vpn` to publish on `OMNI_GATEWAY_VPN_BIND`, or `--media` for optional MediaMTX transport.

## API

All inference endpoints require an application bearer token. Administrative credentials are separate.

| Base/path | Model | Use |
| --- | --- | --- |
| `/v1/chat/completions` | `omni-default` | Multimodal Chat, including streamed text. |
| `/v1/realtime?duplex=1&model=omni-default` | `omni-default` | Full-duplex WebSocket (CPU `omni-duplex` by default; native MiniCPM-o on `--target workstation-legacy`). |
| `/v1/audio/speech` | `omni-default` | Reads supplied text in a reference voice via `omni-tts` (or legacy Omni) and returns a WAV after ASR transcript verification. |
| `/v1/audio/transcriptions` | `omni-asr` | Offline CPU `faster-whisper` transcription (`multipart/form-data`, `verbose_json`/`json`/`text`) with segment timestamps. |
| `/llm/v1/responses` | `llm-default` | Long-context text and inline image inference with incremental Responses SSE (`LLM_EXTRA_MODEL_ALIASES` supported). |
| `/llm/v1/chat/completions` | `llm-default` | Chat-compatible clients. |
| `/v1/images/capabilities`, `/v1/images/jobs` | Klein 4B + LoRA | Optional queued multi-size image generation with reference images and task-scoped LoRA adapters. |
| `/healthz`, `/llm/healthz` | — | Authenticated backend identity, readiness, and admission. |

Example with the OpenAI Python SDK:

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/llm/v1",
    api_key=os.environ["OMNI_GATEWAY_TOKEN"],
)
with client.responses.stream(
    model="llm-default",
    input="Say hello in one sentence.",
    max_output_tokens=512,
    extra_body={"thinking_token_budget": 128},
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

See the [API contract](docs/api.md) and [gateway reference](services/gateway/README.md) for CoT defaults (`LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`), cancellation, and continuation ownership.

## Repository layout

```text
services/                 Independently built service boundaries
  gateway/                Authentication, schema_compat, and inference/media proxies
  llm/                    Long-context TP=2/TP=1 text engine and vLLM patches
  omni/                   CPU engineered full-duplex orchestrator (Silero VAD + workers)
  tts/                    Zero-shot voice-cloning Qwen3-TTS / Genie-TTS worker
  asr/                    CPU faster-whisper offline transcription worker
  inference/              Legacy MiniCPM-o / Orin launchers, configs, patches and images
  images/                 Pluggable ImageBackend, AdapterRegistry & Flux2KleinBackend worker
deploy/                   Compose layers and optional media configuration
tools/                    Deployment, qualification and diagnostic entrypoints
tests/                    Cross-service and deployment-tooling tests
docs/                     Architecture, API, development and deployment guides
evaluations/              Shared fixtures and retained real-device evidence
```

`data/`, `runtime/`, `tmp/`, and `.env` are local, ignored artifacts.

## Development & Sister Projects

See [development](docs/development.md) for dependency-isolated tests and [tools](tools/README.md) for real-device qualification commands (and [workstation acceptance](docs/plans/workstation-acceptance.md) for remaining 262K/audio checks).

Sister projects in the same ecosystem:
- [Tuber_Studio](https://github.com/4everWZ/Tuber_Studio) — Self-hosted AI creative partner & VTuber workbench (consumes these APIs)
- [AquaAvatar](https://github.com/4everWZ/AquaAvatar) — Lightweight Tauri 2 Windows multi-pet host & embeddable WebGL 2.5D avatar engine (uses its own Jetson edge runtime; shares its avatar runtime with `Tuber_Studio`)

## Documentation

- [Documentation Index](docs/README.md)
- [API contract](docs/api.md) · [Architecture and module boundaries](docs/architecture.md)
- [Workstation deployment and operations](docs/deployment/workstation.md)
- [AGX Orin evaluation](docs/deployment/orin.md) · [JetPack 6 / CUDA 12.9](docs/deployment/jetpack6-cu129.md)
- [Development](docs/development.md) · [Deployment and qualification tools](tools/README.md)
