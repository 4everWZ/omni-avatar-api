# Omni 推理 API

[English](README.md) | [简体中文](README.zh-CN.md)

一个自托管网关提供纯 CPU 全双工实时语音与视觉交互（`omni-duplex` + `Qwen3-TTS` + `faster-whisper` ASR）、双卡 `TP=2` `Qwen4-35B-A3B` W4A16-FP8PLE 长上下文推理（`vLLM 0.1.dev26393`），以及可选的 FLUX.2-klein 生图（`--target workstation-qwen38` 保留 `Swift-1.5-Qwen3.8-27b-INT4` TP=2 回滚，`--target workstation-legacy` 保留单卡 MiniCPM-o + Qwen3.5-9B 回滚栈）。

调用应用负责用户、会话记忆、Agent 编排和工具执行；本仓库提供供这些应用调用的推理与媒体服务。

## 功能

- **实时多模态助手**：纯 CPU `omni-duplex`（`omni-engine` + Silero VAD ONNX，`OMNI_DUPLEX_CAP=4`）串联 `omni-asr`（`faster-whisper` `small` `int8`）、`llm-engine`（`llm-default`，262K 窗口）与 GPU 1 `Qwen3-TTS-12Hz-0.6B-Base`（`omni-tts`），提供 Chat Completions、全双工 Realtime WebSocket 与经 ASR 核对的参考音色朗读（`--target workstation-legacy` 保留 MiniCPM-o 8K 原生双工）。
- **长上下文推理**：`Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE`（双 3090 `TP=2`、`vllm/vllm-openai:qwen4`、`MTP=1` + `index_share=1`、`fp8` KV、`engram disk_offload=1`），保留单请求 `262144` 窗口，在 `LLM_QWEN4_TOKEN_BUDGET=262144` 下支持最多 `8` 个并发生成序列、`LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`、`xgrammar` + 网关 `schema_compat` 兼容清理、Responses、增量 SSE、结构化回复、函数调用输出与可选 LoRA `LLM_EXTRA_MODEL_ALIASES`，并保留 Chat Completions 兼容入口。
- **生图**支持文本提示和可选参考图。可选 Klein 4B 默认部署在 GPU 0（`IMAGE_GPU_DEVICE=0`，避开 GPU 1 的 `omni-tts`）并在作业期间自动释放 TP=2 KV 或休眠卸载权重，也可部署在独立节点。
- **共享基础服务**：应用独立 Bearer 凭据、后端独立准入、有界队列、取消以及按调用方归属隔离的响应续接。
- **固定部署版本**：锁定模型快照和推理镜像，将资产下载与离线服务分开。

## 架构

| 组件 | 职责 |
| --- | --- |
| Gateway | 对外鉴权、模型别名、Schema 兼容清理、流式代理和后端独立准入。 |
| Omni 引擎（`omni-duplex`） | 纯 CPU 全双工语音／视觉编排器（Silero VAD ONNX，`OMNI_DUPLEX_CAP=4`），将对话轮次路由至 `llm-default`。 |
| LLM 引擎 | `TP=2` `Qwen4-35B-A3B` W4A16（`vLLM 0.1.dev26393`、`MTP=1`、`fp8` KV、`engram disk_offload=1`、`262144` 上下文、`8` 并发）长上下文文本与视觉推理。 |
| TTS 服务（`omni-tts`） | GPU 1 常驻零样本声音克隆 `Qwen3-TTS-12Hz-0.6B-Base`（可选 `1.7B-Base` 或 CPU `Genie-TTS`）。 |
| ASR 服务（`omni-asr`） | 纯 CPU `faster-whisper`（`small` `int8`）离线转写，服务 `/v1/audio/transcriptions`、朗读核对与双工转写。 |
| Klein 图像服务（可选） | 在 GPU 0 执行 1024×1024 生图任务（按需协调 TP=2 释放 KV/休眠），或部署于独立节点。 |

已验证的工作站布局使用**双 RTX 3090**：`llm-engine` 横跨 GPU 0 + GPU 1（`TP=2`），`omni-tts` 常驻 GPU 1，`omni-engine` 与 `omni-asr` 纯 CPU 运行（零显存占用），可选 Klein 生图部署在 GPU 0。`--target workstation-qwen38`、`--target workstation-legacy` 与 AGX Orin 配置分别提供回滚与边缘硬件评估路径。详见[架构](docs/architecture.md)与[部署配置](docs/deployment/workstation.md)。

## 快速开始

部署目标为 Linux NVIDIA 工作站，需要 Docker Engine、较新的 Docker Compose 插件、NVIDIA Container Toolkit 和 Python 3.12+。Python 用于统一部署入口，服务依赖在容器内安装。

在仓库根目录执行：

```sh
cp .env.example .env
```

为 `OMNI_GATEWAY_TOKEN`、`OMNI_GATEWAY_ADMIN_TOKEN`、`OMNI_ASR_INTERNAL_TOKEN` 和 `OMNI_TTS_INTERNAL_TOKEN` 设置**各自独立的随机值**。将 `OMNI_MODEL_DATA` 指向有足够空间存放模型快照的目录。可用配置见 [.env 示例](.env.example)。

首次部署创建共享应用网络，然后构建、下载资产并启动：

```sh
docker network create tuber-omni
python tools/compose.py -- build llm-engine omni-tts omni-asr omni-engine omni-gateway
python tools/compose.py -- --profile assets run --rm llm-model-fetch
python tools/compose.py -- --profile assets run --rm tts-model-fetch
python tools/compose.py -- --profile assets run --rm vad-model-fetch
python tools/compose.py -- up -d --wait
```

回退 Qwen3.8 TP=2 栈可用 `--target workstation-qwen38`，回退旧版单卡栈可用 `--target workstation-legacy`；独立节点可用 `--target` 选择 gateway、omni、llm 或 images。私有端点与设备选择见[工作站指南](docs/deployment/workstation.md)。

默认组合包含 `llm-engine`（`TP=2`）、`omni-tts`、`omni-asr`、`omni-engine`（CPU 双工）和 `omni-gateway`。API 默认监听 **`http://127.0.0.1:8000`**，浏览器示例位于 `/`。远程麦克风和屏幕采集需要可信的浏览器上下文。

统一入口以仓库根目录解析 `.env`、构建上下文和绑定目录。添加 `--vpn` 可发布到 `OMNI_GATEWAY_VPN_BIND`，添加 `--media` 可启用 MediaMTX。其他硬件／评估配置使用 `--target` 选择。配置与服务更新方式见[工作站指南](docs/deployment/workstation.md)。

## API

推理接口均使用应用 Bearer 鉴权，管理凭据单独配置。

| 入口 | 模型 | 用途 |
| --- | --- | --- |
| `/v1/chat/completions` | `omni-default` | 多模态 Chat，支持流式文本。 |
| `/v1/realtime?duplex=1&model=omni-default` | `omni-default` | 全双工 WebSocket（默认 CPU `omni-duplex`；`--target workstation-legacy` 下为原生 MiniCPM-o 双工）。 |
| `/v1/audio/speech` | `omni-default` | 经 `omni-tts`（或旧版 Omni）以参考录音音色朗读指定台词，ASR 转写核对通过后返回 WAV。 |
| `/v1/audio/transcriptions` | `omni-asr` | CPU `faster-whisper` 离线转写（`multipart/form-data`，`verbose_json`/`json`/`text`）与分段时间戳。 |
| `/llm/v1/responses` | `llm-default` | 长上下文文本与内嵌图像推理，支持 Responses 增量 SSE（支持 `LLM_EXTRA_MODEL_ALIASES`）。 |
| `/llm/v1/chat/completions` | `llm-default` | 兼容 Chat 的客户端。 |
| `/v1/images/jobs` | Klein 4B | 可选生图队列，支持参考图。 |
| `/healthz`、`/llm/healthz` | — | 需要鉴权的后端身份、就绪与准入查询。 |

使用 OpenAI Python SDK，在客户端环境设置应用令牌后：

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

服务实现固定引擎支持的 HTTP／SSE Responses 子集。函数工具由调用方执行，响应续接保存在引擎进程内。支持范围、归属和取消语义见 [API 契约](docs/api.md)与[网关参考](services/gateway/README.md)。

## 仓库结构

```text
services/                 独立构建的服务边界
  gateway/                鉴权、`schema_compat` 与推理／媒体代理
  llm/                    长上下文 TP=2/TP=1 文本引擎及 vLLM 补丁
  omni/                   纯 CPU 全双工编排器（Silero VAD + worker 协调）
  tts/                    零样本声音克隆 Qwen3-TTS / Genie-TTS 服务
  asr/                    纯 CPU faster-whisper 离线转写服务
  inference/              遗留 MiniCPM-o / Orin 启动器、模型配置、固定补丁与镜像
  images/                 Klein 图像生成服务
deploy/                   Compose 层与可选媒体配置
tools/                    部署、验收与诊断入口
tests/                    跨服务契约与部署工具测试
docs/                     架构、API、开发和部署指南
evaluations/              共享测试输入和保留的实机证据
```

`data/`、`runtime/`、`tmp/` 和 `.env` 属于本地忽略内容。各服务依赖由自己的镜像隔离；服务间通过 HTTP 和 WebSocket 契约通信。

## 开发与验证

[开发指南](docs/development.md)说明依赖隔离的测试方式与本地服务入口；[工具说明](tools/README.md)提供实机验收命令。

在双 RTX 3090 工作站上，实测胜出配置 **A0**（`TP=2` `Qwen4-35B-A3B-W4A16-FP8PLE`、`fp8` KV、`MTP=1` + `index_share=1`、`engram disk_offload=1`、`262144` 上下文、`Qwen3-TTS-12Hz-0.6B-Base` 常驻 GPU 1）达到 **`2.30x`** 262K KV 余量（`603,669` tokens），non-thinking 单路中文 **152.92 tok/s**、单路代码 **176.39 tok/s**、4 路合计 **545.26 tok/s**；90 秒 CoT 开启全栈验收单路 **176.80 tok/s**、空闲 4 路合计 **490.56 tok/s**。[工作站实测](docs/deployment/workstation.md#qwen4-35b-a3b-tp2-工作站实测-ab-门禁与验收2026-12-07) · [实测报告](evaluations/results/qwen4-35b-a3b-workstation.json)

当前 Omni Chat 和后台 Chat／Responses 默认开启 CoT（`enable_thinking=true`）；后台 `/llm` 在未显式指定 `thinking_token_budget` 时默认注入 `LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384`。纯 CPU `omni-engine` 在全双工语音对话中显式设置 `enable_thinking=false` 与 `reasoning.effort="none"` 以压低首字延迟并路由至 `llm-default`（262K 窗口）；回滚目标 `--target workstation-legacy` 保留 MiniCPM-o 的 `basic`（8000／6000）实时窗口。外部应用可在请求中调整文本推理预算（或按需在 legacy 下创建会话时调整窗口），见 [API](docs/api.md#cot-默认与调用方预算)。

256-token 夹具覆盖思考＋正文总生成吞吐，额度可用于思考阶段；完整 CoT 答案、预算、JSON Schema（`xgrammar` + `schema_compat`）和工具续接由独立功能夹具验证。并发预算、A/B 实测记录与旧版基线见[工作站指南](docs/deployment/workstation.md#并发与计算预算新默认-vs-legacy-基线)。完整 262K 质量、持续负载与实物播放由[后续验收计划](docs/plans/workstation-acceptance.md)跟进。

## 文档

- [API 契约](docs/api.md)
- [架构与模块边界](docs/architecture.md)
- [工作站部署与运维](docs/deployment/workstation.md)
- [AGX Orin 评估](docs/deployment/orin.md) · [JetPack 6／CUDA 12.9](docs/deployment/jetpack6-cu129.md)
- [开发指南](docs/development.md) · [部署与验收工具](tools/README.md)
