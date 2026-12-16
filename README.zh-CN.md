<div align="center">

# Omni 推理 API

**自部署多模态推理网关——双卡 `TP=2` `Qwen4-35B-A3B`（262K 上下文）、纯 CPU 全双工语音视觉（`omni-duplex`）、`Qwen3-TTS`、`faster-whisper` 与可插拔 `FLUX.2-klein` + 按需 LoRA 生图。**

[English](README.md) · 简体中文

[![vLLM](https://img.shields.io/badge/vLLM-Qwen4_35B_A3B_TP2-7C3AED?style=flat-square)](docs/architecture.md)
[![OpenAI 兼容](https://img.shields.io/badge/API-OpenAI_兼容-412991?style=flat-square&logo=openai&logoColor=fff)](docs/api.md)
[![全双工 WS](https://img.shields.io/badge/Realtime-全双工_WebSocket-0EA5E9?style=flat-square)](docs/api.md)
[![Docker Compose](https://img.shields.io/badge/部署-Docker_Compose-2496ED?style=flat-square&logo=docker&logoColor=fff)](docs/deployment/workstation.md)
[![双卡 RTX 3090](https://img.shields.io/badge/工作站-双卡_RTX_3090-76B900?style=flat-square&logo=nvidia&logoColor=fff)](docs/deployment/workstation.md)

[文档索引](docs/README.md) · [API 契约](docs/api.md) · [系统架构](docs/architecture.md) · [工作站部署与运维](docs/deployment/workstation.md)

</div>

---

一个面向多应用的自部署多模态推理网关：提供纯 CPU 全双工实时语音与视觉交互（`omni-duplex` + `Qwen3-TTS` + `faster-whisper` ASR）、双卡 `TP=2` `Qwen4-35B-A3B` W4A16-FP8PLE 长上下文推理（`vLLM 0.1.dev26393`），以及可插拔、支持按任务按需挂载 LoRA 的 `FLUX.2-klein` 生图服务（`--target workstation-legacy` 保留单卡 MiniCPM-o + Qwen3.5-9B 回滚栈）。

调用方应用负责用户、会话记忆、角色编排和工具执行；本仓库保持 100% 角色无关、渠道无关与客户应用无关，仅提供标准化推理与媒体接口。

## 核心特性

- **实时多模态双工**：纯 CPU `omni-duplex`（`omni-engine` + Silero VAD ONNX，`OMNI_DUPLEX_CAP=4`）串联 `omni-asr`（`faster-whisper` `small` `int8`）、`llm-engine`（`llm-default`，262K 窗口）与 GPU 1 `Qwen3-TTS-12Hz-0.6B-Base`（`omni-tts`），提供 Chat Completions、全双工 Realtime WebSocket 与经 ASR 核对的参考音色朗读（`--target workstation-legacy` 保留 MiniCPM-o 8K 原生双工）。
- **长上下文推理（262K / 低显存 131K）**：`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（双 3090 `TP=2`、`vllm/vllm-openai:qwen4`、`MTP=1` + `index_share=1`、`fp8` KV、`engram disk_offload=1`），支持单请求 `262144` 窗口、`LLM_TP2_TOKEN_BUDGET=262144` 下最多 `8` 并发、`LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`、`xgrammar` + 网关 `schema_compat` 兼容清理、Responses SSE、结构化回复与可选 LoRA `LLM_EXTRA_MODEL_ALIASES`，并另提供低显存 `TP=2` 配置档（`0.70` 利用率、`131K` 上下文、`omni-tts` 迁至 GPU 0）。
- **可插拔生图与任务级 LoRA**：与底模/角色解耦的 `ImageBackend` / `AdapterRegistry` / `Flux2KleinBackend` 运行于 GPU 0（`IMAGE_GPU_DEVICE=0`，避开 GPU 1 的 `omni-tts`），作业期间自动协调释放 TP=2 KV 或卸载权重；提供 `GET /v1/images/capabilities` 与多画幅队列入口 `POST /v1/images/jobs`（`1024x1024`、`1344x768`、`768x1344`、`896x1152`、`1152x896`），支持任务级按需挂载/卸载 LoRA（`max_adapters = 2`）。
- **共享基础服务与固定版本**：应用独立 Bearer 凭据、后端独立准入、有界队列、取消以及按调用方归属隔离的响应续接；锁定模型快照和镜像，素材拉取与离线服务分离。

## 双卡 RTX 3090 实测吞吐

来自[工作站实测](docs/deployment/workstation.md#qwen4-35b-a3b-tp2-工作站实测-ab-门禁与验收2026-12-07)与[实测 JSON](evaluations/results/qwen4-35b-a3b-workstation.json)（胜出配置 `A0`：`TP=2` `Qwen4-35B-A3B-W4A16-FP8PLE`，`fp8` KV、`MTP=1`、`engram disk_offload=1`，`Qwen3-TTS-12Hz-0.6B-Base` 常驻 GPU 1）：

| 负载 / 指标 | 实测结果 |
|---|---|
| 262K KV 余量（含 TTS 常驻） | **`2.30x`**（`603,669` tokens） |
| Non-Thinking 单路（中文 / 代码） | **152.92 tok/s** / **176.39 tok/s** |
| Non-Thinking 4 路合计 | **545.26 tok/s** |
| 90 秒 CoT 全栈验收（单路 / 4 路空闲合计） | **176.80 tok/s** / **490.56 tok/s** |
| `omni-duplex` + `faster-whisper` 显存 | **0 MiB**（纯 CPU 运行） |

## 系统架构

```mermaid
flowchart LR
    Client["调用方应用<br/>（独立 Bearer 鉴权）"] --> GW["Gateway (:8000)<br/>鉴权 · 别名 · schema_compat · 准入"]
    GW --> LLM["llm-engine (GPU 0+1 · TP=2)<br/>Qwen4-35B-A3B (262K / 低显存 131K)"]
    GW --> Omni["omni-engine (CPU)<br/>omni-duplex + Silero VAD"]
    Omni --> ASR["omni-asr (CPU)<br/>faster-whisper small int8"]
    Omni --> LLM
    Omni --> TTS["omni-tts (GPU 1 或 GPU 0)<br/>Qwen3-TTS-12Hz-0.6B-Base"]
    GW --> IMG["omni-images (GPU 0 · 可选)<br/>Flux2KleinBackend + AdapterRegistry (LoRA)"]
```

| 组件 | 职责 |
| --- | --- |
| Gateway | 对外鉴权、模型别名、Schema 兼容清理、流式代理、图像能力发现与后端独立准入。 |
| Omni 引擎（`omni-duplex`） | 纯 CPU 全双工语音／视觉编排器（Silero VAD ONNX，`OMNI_DUPLEX_CAP=4`），语音轮次显式关闭思考以压低首字延迟并路由至 `llm-default`。 |
| LLM 引擎 | `TP=2` `Qwen4-35B-A3B` W4A16（`vLLM 0.1.dev26393`、`MTP=1`、`fp8` KV、`engram disk_offload=1`、`262144` 上下文、`8` 并发）。 |
| TTS 服务（`omni-tts`） | 零样本声音克隆 `Qwen3-TTS-12Hz-0.6B-Base`（可选 `1.7B-Base` 或 CPU `Genie-TTS`）。 |
| ASR 服务（`omni-asr`） | 纯 CPU `faster-whisper`（`small` `int8`）离线转写，服务 `/v1/audio/transcriptions`、朗读核对与双工转写。 |
| Klein 图像服务（`omni-images`，可选） | 可插拔 `ImageBackend` + `AdapterRegistry`（`Flux2KleinBackend`），在 GPU 0 执行多画幅与按需 LoRA 生图或部署于独立节点。 |

已验证的工作站布局使用**双 RTX 3090**（`--target workstation-legacy` 与 AGX Orin 提供回滚与边缘评估路径）。详见[架构](docs/architecture.md)与[部署配置](docs/deployment/workstation.md)。

## 快速开始

部署目标为 Linux NVIDIA 工作站，需要 Docker Engine、较新的 Docker Compose 插件、NVIDIA Container Toolkit 和 Python 3.12+。Python 驱动统一部署入口，服务依赖在容器内隔离运行。

在仓库根目录执行：

```sh
cp .env.example .env
```

为 `OMNI_GATEWAY_TOKEN`、`OMNI_GATEWAY_ADMIN_TOKEN`、`OMNI_ASR_INTERNAL_TOKEN` 和 `OMNI_TTS_INTERNAL_TOKEN` 设置**各自独立的随机值**，并将 `OMNI_MODEL_DATA` 指向有充足空间的存储目录。配置项说明见 [.env 示例](.env.example)。

首次部署创建共享应用网络，然后构建、拉取资产并启动：

```sh
docker network create omni-api
python tools/compose.py -- build llm-engine omni-tts omni-asr omni-engine omni-gateway
python tools/compose.py -- --profile assets run --rm llm-model-fetch
python tools/compose.py -- --profile assets run --rm tts-model-fetch
python tools/compose.py -- --profile assets run --rm vad-model-fetch
python tools/compose.py -- up -d --wait
```

回退旧版单卡栈可用 `--target workstation-legacy`；独立节点可用 `--target gateway|omni|llm|images` 选择。API 默认监听 **`http://127.0.0.1:8000`**，浏览器示例位于 `/`。添加 `--vpn` 可发布到 `OMNI_GATEWAY_VPN_BIND`，添加 `--media` 可启用可选 MediaMTX。

## API

推理接口均需应用 Bearer 鉴权，管理凭据单独配置。

| 入口 | 模型 | 用途 |
| --- | --- | --- |
| `/v1/chat/completions` | `omni-default` | 多模态 Chat，支持流式文本。 |
| `/v1/realtime?duplex=1&model=omni-default` | `omni-default` | 全双工 WebSocket（默认 CPU `omni-duplex`；`--target workstation-legacy` 为原生 MiniCPM-o 双工）。 |
| `/v1/audio/speech` | `omni-default` | 经 `omni-tts`（或旧版 Omni）以参考录音音色朗读台词，ASR 核对后返回 WAV。 |
| `/v1/audio/transcriptions` | `omni-asr` | CPU `faster-whisper` 离线转写（`multipart/form-data`，`verbose_json`/`json`/`text`）与分段时间戳。 |
| `/llm/v1/responses` | `llm-default` | 长上下文文本与内嵌图像推理，支持 Responses 增量 SSE（支持 `LLM_EXTRA_MODEL_ALIASES`）。 |
| `/llm/v1/chat/completions` | `llm-default` | 兼容 Chat 的客户端。 |
| `/v1/images/capabilities`、`/v1/images/jobs` | Klein 4B + LoRA | 可选多画幅生图队列，支持参考图与任务级按需 LoRA 挂载。 |
| `/healthz`、`/llm/healthz` | — | 需要鉴权的后端身份、就绪与准入查询。 |

使用 OpenAI Python SDK 示例：

```python
import os
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/llm/v1",
    api_key=os.environ["OMNI_GATEWAY_TOKEN"],
)
with client.responses.stream(
    model="llm-default",
    input="用一句话打个招呼。",
    max_output_tokens=512,
    extra_body={"thinking_token_budget": 128},
) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

CoT 默认思考预算（`LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`）、取消与续接归属语义见 [API 契约](docs/api.md)与[网关参考](services/gateway/README.md)。

## 仓库结构

```text
services/                 独立构建的服务边界
  gateway/                鉴权、`schema_compat`、生图能力查询与代理
  llm/                    长上下文 TP=2/TP=1 文本引擎及 vLLM 补丁
  omni/                   纯 CPU 全双工编排器（Silero VAD + worker 协调）
  tts/                    零样本声音克隆 Qwen3-TTS / Genie-TTS 服务
  asr/                    纯 CPU faster-whisper 离线转写服务
  inference/              遗留 MiniCPM-o / Orin 启动器、模型配置、补丁与镜像
  images/                 可插拔 ImageBackend、AdapterRegistry 与 Flux2KleinBackend
deploy/                   Compose 层与可选媒体配置
tools/                    部署、验收与诊断入口
tests/                    跨服务契约与部署工具测试
docs/                     架构、API、开发和部署指南
evaluations/              共享测试输入和保留的实机证据
```

`data/`、`runtime/`、`tmp/` 和 `.env` 为本地忽略内容。

## 开发、验证与姊妹项目

依赖隔离测试与实机验收见[开发指南](docs/development.md)、[工具说明](tools/README.md)与[后续验收计划](docs/plans/workstation-acceptance.md)。

同生态下的姊妹开源项目：
- [Tuber_Studio](https://github.com/4everWZ/Tuber_Studio) — 自部署 AI 创作搭档与虚拟直播工作台（通过标准 API 调用本网关）
- [AquaAvatar](https://github.com/4everWZ/AquaAvatar) — 轻量 Tauri 2 多桌宠宿主与可嵌入 WebGL 2.5D 角色引擎（独立使用 Jetson 边缘推理，并与 `Tuber_Studio` 共享角色运行时）

## 文档

- [文档索引](docs/README.md)
- [API 契约](docs/api.md) · [架构与模块边界](docs/architecture.md)
- [工作站部署与运维](docs/deployment/workstation.md)
- [AGX Orin 评估](docs/deployment/orin.md) · [JetPack 6／CUDA 12.9](docs/deployment/jetpack6-cu129.md)
- [开发指南](docs/development.md) · [部署与验收工具](tools/README.md)
