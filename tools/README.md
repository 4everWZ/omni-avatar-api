# Repository tools

## 部署入口

`python tools/compose.py -- <Docker Compose 参数>` 默认选择双卡 Qwen4 工作站（`workstation`）。`--vpn`、`--media`、`--images` 开启可选层；`--target` 选择回退组合（`workstation-qwen38` 回退 Swift-1.5 Qwen3.8 TP=2，`workstation-legacy` 回退单卡 MiniCPM-o + Qwen3.5-9B）、独立服务（llm、images、gateway、omni）或硬件／评估配置，`--env-file` 指定环境文件，`--dry-run` 查看命令。入口选项写在 `--` 之前，Docker 参数放在之后。模型目录和构建上下文以仓库根目录解析。

## 工作站实机验证

验证器调用真实网关并读取原生 WebSocket 音频与字幕，依赖使用 `tools/qualification/requirements.txt`，隔离运行方式见[开发指南](../docs/development.md)。`.env` 配置主应用及独立的额外应用令牌；报告保存指标与验证结果。共享语音和长文输入由 `evaluations/fixtures/` 维护。

```sh
python -m tools.qualification.inference --env .env --seconds 1200 --report tmp/inference-functional.json
python -m tools.qualification.concurrency --env .env --report tmp/llm-concurrency.json
```

| 工具 | 验证内容 |
| --- | --- |
| `qualification.inference` | Omni 8192 与 LLM 262144 模型配置、Omni 约 7.9K 多轮检索与超限 400、Responses 约 22K 历史及归属续接、JSON Schema、function 输出与夹具结果回填、增量 SSE、后台取消及独立准入；随后进行 1200 秒原生双工 与每三十秒后台请求。 |
| `qualification.concurrency` | 四路输出区间重叠、约 28K 输入与三路短请求混跑、worker 独立续接、token 压力 429、短 Chat 准入及取消释放（默认 Qwen4 TP=2 `LLM_QWEN4_MAX_NUM_SEQS=8`、`262144` 上下文；`--target workstation-qwen38` 为 `LLM_TP2_MAX_NUM_SEQS=8`；`--target workstation-legacy` 为 `LLM_MAX_NUM_SEQS=4`）。 |
| `qualification.thinking` | 默认 CoT 完整答案、显式覆盖、思考预算、非法值、JSON Schema 和工具续接。完整答案夹具显式使用 4096 总输出额度。 |

`concurrency --engine-metrics http://<引擎私网地址>:8000/metrics` 可采样实际运行序列并要求至少达到 4（当前 Qwen4 TP=2 主线与 `workstation-qwen38` 默认上限均为 8 路，legacy 单卡基线为 4 路）；采样通过引擎私网进行。

`qualification.workstation_capacity` 测两路 Chat、Chat 与双工混跑、两个原生双工会话，以及单路／四路 Qwen。

`qualification.images --reference <portrait.png> --anime-reference <character.png>` 在工作站生成真人参考、动漫参考和文生图，保存 PNG、各阶段耗时、100 ms 间隔的整卡与主机内存峰值和 Responses 续接结果。按相同种子和输入进行目视对比。

## TPS 与混跑

```sh
python -m tools.qualification.throughput --env .env --seconds 90 --report tmp/throughput.json
python -m tools.qualification.omni_throughput --env .env --seconds 90 --sliding-window-mode basic --report tmp/omni-throughput.json
python -m tools.qualification.thinking --env .env --report tmp/thinking.json
```

`throughput` 测量后台空闲单路／四路，以及原生语音期间的单路／四路。空闲单路至少 45 TPS、通话四路每路至少 15 TPS 为对应负载的回归检查线。`omni_throughput` 测量前台空闲单路、两个同时提交请求，以及原生通话和四路 LLM 共驻期间的额外一路 Omni Chat。报告记录输出区间是否实际重叠。

两个工具默认 `--thinking enabled`，温度 0、相同短提示、每路 256-token 总输出，先预热 32 tokens；`--thinking disabled` 供显式策略对照。端到端 TPS 按引擎 usage 的思考＋正文 tokens 计量，包含预填充、传输与等待。报告分别保留思考／正文首增量、增量数、输出区间及重叠情况；256-token 夹具覆盖总生成吞吐，完整答复由 `thinking` 夹具验证。`thinking_token_budget=-1` 采用上游语义，由总输出和上下文额度约束思考；非法负值使用 -2。

全栈通过条件覆盖收到非静音 PCM、答复字幕及四路输出重叠。原生语音按音频块、答复内容及媒体时间线判定。实时窗口在 `--target workstation-legacy`（MiniCPM-o）下通过 `autostart=0` 后的首条会话更新配置，默认 `basic`；`context` 可用于策略对照。当前主线 Qwen4 TP=2 实测 TPS 与并发预算见[工作站指南](../docs/deployment/workstation.md#qwen4-35b-a3b-tp2-工作站实测-ab-门禁与验收2026-12-07)。

## 采集与验证范围

报告记录持续时间、音频块、非静音块、请求数、隔离及释放。`metrics_collector_host` 标明资源采集位置；工作站 GPU 数据应在工作站采集。可在工作站的隔离 Python 环境中运行采集器。

自动检查覆盖 API、媒体解码、时间线和资源生命周期。浏览器实物播放、麦克风／屏幕权限与持续满载 QoS 由[后续验收计划](../docs/plans/workstation-acceptance.md)维护。当前功能检查周期约半小时。

## 模型诊断

`tools/diagnostics/` 用于模型与硬件边界定位。`minicpmo_text` 从同一 BF16 快照严格加载 `llm.*` 文本骨干，使用 Transformers SDPA、BF16 KV 和贪心解码执行短问答与固定长文检索；报告以各 case 的 `correct` 表示答案判定。该探针覆盖直接文本骨干，服务接口由上述资格验证器覆盖。

```sh
python -m tools.diagnostics.minicpmo_text --checkpoint /models/<revision> --report tmp/text-reference.json
```

探针按层使用两张 GPU，运行于固定引擎镜像的 PyTorch、Transformers、Accelerate 与 safetensors 环境。运行前排空请求并停止占用 GPU 的引擎，挂载仓库与只读模型目录，结束后恢复 Compose 服务。
