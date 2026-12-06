# Omni Inference API

[English](README.md) | [简体中文](README.zh-CN.md)

A self-hosted gateway for CPU-engineered full-duplex voice and vision (`omni-duplex` + `Qwen3-TTS` + `faster-whisper` ASR), dual-GPU `TP=2` `Qwen4-35B-A3B` W4A16-FP8PLE long-context inference (`vLLM 0.1.dev26393`), and optional FLUX.2-klein image generation (`--target workstation-qwen38` retains `Swift-1.5-Qwen3.8-27b-INT4` TP=2 rollback, and `--target workstation-legacy` retains single-GPU MiniCPM-o + Qwen3.5-9B rollback).

Applications own their users, conversation memory, agent orchestration and tool execution. This repository provides the inference and media services those applications call.

## Features

- **Real-time multimodal assistant:** CPU `omni-duplex` (`omni-engine` with Silero VAD ONNX, `OMNI_DUPLEX_CAP=4`) orchestrating `omni-asr` (`faster-whisper` `small` `int8`), `llm-engine` (`llm-default`, 262K window), and GPU 1 `Qwen3-TTS-12Hz-0.6B-Base` (`omni-tts`) for Chat Completions, full-duplex Realtime WebSocket, and verified reference-voice speech synthesis (`--target workstation-legacy` preserves MiniCPM-o 8K native duplex).
- **Long-context inference:** `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` (`TP=2` across dual 3090s on `vllm/vllm-openai:qwen4`, `MTP=1` with `index_share=1`, `fp8` KV, `engram disk_offload=1`) with a `262144` per-request context window, up to `8` generation sequences under `LLM_QWEN4_TOKEN_BUDGET=262144`, `LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`, `xgrammar` + gateway `schema_compat` sanitizer, Responses, incremental SSE, structured output, function-call output, and optional LoRA `LLM_EXTRA_MODEL_ALIASES`. Chat Completions remains available for compatible clients.
- **Image generation** accepts text prompts and optional reference images. The optional Klein 4B worker runs on GPU 0 (`IMAGE_GPU_DEVICE=0`, away from `omni-tts` on GPU 1) with automatic TP=2 KV release / weight offload, or on a dedicated node.
- **Shared infrastructure:** per-application bearer credentials, independent backend admission, bounded queues, cancellation and caller-owned response continuation.
- **Pinned deployments:** model revisions and inference images are fixed; model downloads are separate from offline serving.

## Architecture

| Component | Responsibility |
| --- | --- |
| Gateway | Public authentication, model aliases, schema compatibility, streaming proxies and independent backend admission. |
| Omni engine (`omni-duplex`) | Pure-CPU full-duplex voice/vision orchestrator (Silero VAD ONNX, `OMNI_DUPLEX_CAP=4`), routing turns to `llm-default`. |
| LLM engine | `TP=2` `Qwen4-35B-A3B` W4A16 (`vLLM 0.1.dev26393`, `MTP=1`, `fp8` KV, `engram disk_offload=1`, `262144` context, `8` seqs) for external applications and orchestrators. |
| TTS worker (`omni-tts`) | Zero-shot voice-cloning `Qwen3-TTS-12Hz-0.6B-Base` on GPU 1 (optional `1.7B-Base` or CPU `Genie-TTS`). |
| ASR worker (`omni-asr`) | Pure-CPU `faster-whisper` (`small` `int8`) offline transcription for `/v1/audio/transcriptions`, speech verification and duplex turns. |
| Klein image worker (optional) | Generates 1024×1024 PNGs on GPU 0 (draining TP=2 LLM KV/weights as needed) or on a dedicated node. |

The validated workstation layout uses **two RTX 3090s**: `llm-engine` spans GPU 0 + GPU 1 (`TP=2`); `omni-tts` sits on GPU 1; `omni-engine` and `omni-asr` run on CPU (0 MiB VRAM); optional Klein images run on GPU 0. `--target workstation-qwen38`, `--target workstation-legacy`, and AGX Orin profiles provide rollback and edge hardware evaluation paths. See [architecture](docs/architecture.md) and [deployment profiles](docs/deployment/workstation.md).

## Quick start

Run the deployment on a Linux NVIDIA workstation with Docker Engine, a recent Docker Compose plugin, NVIDIA Container Toolkit and Python 3.12+. Python is used by the deployment entrypoint; application dependencies run inside containers.

From the repository root:

```sh
cp .env.example .env
```

Set **different random values** for `OMNI_GATEWAY_TOKEN`, `OMNI_GATEWAY_ADMIN_TOKEN`, `OMNI_ASR_INTERNAL_TOKEN` and `OMNI_TTS_INTERNAL_TOKEN`. Set `OMNI_MODEL_DATA` to storage with enough space for the pinned model snapshots. The [.env example](.env.example) documents the available settings.

Create the shared application network once, then build, download and start:

```sh
docker network create tuber-omni
python tools/compose.py -- build llm-engine omni-tts omni-asr omni-engine omni-gateway
python tools/compose.py -- --profile assets run --rm llm-model-fetch
python tools/compose.py -- --profile assets run --rm tts-model-fetch
python tools/compose.py -- --profile assets run --rm vad-model-fetch
python tools/compose.py -- up -d --wait
```

For Qwen3.8 TP=2 rollback use `--target workstation-qwen38`; for legacy single-GPU rollback use `--target workstation-legacy`; for independent nodes, the Compose entrypoint supports `--target gateway|omni|llm|images` (select one). Configure private endpoints and device placement in the [workstation guide](docs/deployment/workstation.md).

The default stack includes `llm-engine` (`TP=2`), `omni-tts`, `omni-asr`, `omni-engine` (CPU duplex) and `omni-gateway`. The API listens on **`http://127.0.0.1:8000`**. The browser demo is served at `/`. Remote microphone and screen capture need a trusted browser context.

The entrypoint anchors `.env`, build contexts and bind mounts to the repository root. Add `--vpn` to publish on `OMNI_GATEWAY_VPN_BIND`, or `--media` for optional MediaMTX transport. Alternative hardware/evaluation stacks use `--target`. See the [workstation guide](docs/deployment/workstation.md) for profile configuration and service updates.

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
| `/v1/images/jobs` | Klein 4B | Optional queued image generation with reference images. |
| `/healthz`, `/llm/healthz` | — | Authenticated backend identity, readiness and admission. |

For example, with the OpenAI Python SDK and an application token in the client environment:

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

The service implements the pinned engine's HTTP/SSE Responses subset. Function tools are returned for the caller to execute; response continuation is process-local. See the [API contract](docs/api.md) and [gateway reference](services/gateway/README.md) for supported operations, ownership and cancellation.

## Repository layout

```text
services/                 Independently built service boundaries
  gateway/                Authentication, schema_compat, and inference/media proxies
  llm/                    Long-context TP=2/TP=1 text engine and vLLM patches
  omni/                   CPU engineered full-duplex orchestrator (Silero VAD + workers)
  tts/                    Zero-shot voice-cloning Qwen3-TTS / Genie-TTS worker
  asr/                    CPU faster-whisper offline transcription worker
  inference/              Legacy MiniCPM-o / Orin launchers, configs, patches and images
  images/                 Klein image generation worker
deploy/                   Compose layers and optional media configuration
tools/                    Deployment, qualification and diagnostic entrypoints
tests/                    Cross-service and deployment-tooling tests
docs/                     Architecture, API, development and deployment guides
evaluations/              Shared fixtures and retained real-device evidence
```

`data/`, `runtime/`, `tmp/` and `.env` are local, ignored artifacts. Service dependencies are isolated by image; services communicate through HTTP and WebSocket contracts.

## Development and validation

See [development](docs/development.md) for dependency-isolated tests and local service entrypoints, and [tools](tools/README.md) for real-device qualification commands.

On the dual RTX 3090 workstation, the winning **A0** `TP=2` `Qwen4-35B-A3B-W4A16-FP8PLE` (`fp8` KV, `MTP=1` with `index_share=1`, `engram disk_offload=1`, `262144` context) configuration yielded **`2.30x`** 262K KV headroom (`603,669` tokens while `Qwen3-TTS-12Hz-0.6B-Base` remained resident on GPU 1), **152.92 tok/s** (prose), **176.39 tok/s** (code), and **545.26 tok/s** 4-way combined (non-thinking), plus **176.80 tok/s** single-stream and **490.56 tok/s** 4-way idle in the 90s CoT-enabled qualification run. [Workstation measurements](docs/deployment/workstation.md#qwen4-35b-a3b-tp2-工作站实测-ab-门禁与验收2026-12-07) · [Qualification evidence](evaluations/results/qwen4-35b-a3b-workstation.json)

Omni Chat and LLM Chat/Responses default to CoT (`enable_thinking=true`); for `/llm`, the gateway injects `LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384` when `thinking_token_budget` is omitted. CPU `omni-engine` explicitly sets `enable_thinking=false` and `reasoning.effort="none"` on voice duplex LLM turns to minimize first-token latency and routes to `llm-default` (`262144` context); on `--target workstation-legacy`, MiniCPM-o Realtime defaults to `basic` (8000/6000). Applications can override window policy (legacy) at session creation and text reasoning budgets per request. See the [API](docs/api.md#cot-默认与调用方预算).

The 256-token fixture measures total generation throughput and can spend its budget on reasoning. Separate checks cover completed CoT answers, budgets, JSON Schema (`xgrammar` + `schema_compat`) and tool continuation. See the [workstation guide](docs/deployment/workstation.md#并发与计算预算新默认-vs-legacy-基线) for concurrency budgets, A/B gate records and legacy baseline comparisons. The [acceptance plan](docs/plans/workstation-acceptance.md) tracks full 262K quality, sustained load and physical speaker/microphone playback.

## Documentation

- [API contract](docs/api.md)
- [Architecture and module boundaries](docs/architecture.md)
- [Workstation deployment and operations](docs/deployment/workstation.md)
- [AGX Orin evaluation](docs/deployment/orin.md) · [JetPack 6 / CUDA 12.9](docs/deployment/jetpack6-cu129.md)
- [Development](docs/development.md) · [Deployment and qualification tools](tools/README.md)
