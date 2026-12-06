# Omni inference gateway

Applications use a configured gateway URL and the `omni-default` model alias. On the shared Compose network, the URL is `http://omni-gateway:8000/v1`. The gateway translates the requested alias to the engine's configured model ID. Upstream response bodies and Realtime events keep their wire format. The workstation overlay registers a second backend at `/llm`: each backend has its own upstream session, health checks and admission counters. All callers of each engine share that engine’s admission.

| Endpoint | Behavior |
| --- | --- |
| `GET /livez` | Public, local process liveness. |
| `GET /healthz` | Bounded upstream `/health` and model discovery checks, plus engine identity, observed wire capabilities and admission. |
| `POST /v1/chat/prompt_tokens` | Authenticated text-only count using the same upstream Chat renderer and model alias. Returns `count` through a CPU template/tokenizer operation. |
| `GET /v1/models` | Advertises `omni-default` when the configured engine model matches. |
| `POST /v1/audio/speech` | Reads literal input with an inline reference WAV via `omni-tts` (`Qwen3-TTS-12Hz-0.6B-Base`) and verifies the transcript via `omni-asr` (or uses the legacy Omni Chat + Code2Wav path on `--target workstation-legacy`). Returns 24 kHz WAV with the verified transcript. [Speech contract](../../docs/api.md#参考音色朗读) |
| `POST /v1/audio/transcriptions` | Proxies `multipart/form-data` audio uploads (up to 25 MiB) to CPU `omni-asr` (`faster-whisper`) for `verbose_json` / `json` / `text` transcription with segment timestamps; returns `503 asr_unavailable` when ASR is not configured. |
| `POST /v1/chat/completions` | Forwards Chat Completions JSON, including an incremental SSE response when the engine streams. Omitted or null output modalities request text. Explicit modalities pass through. |
| `GET /v1/realtime?duplex=1&model=omni-default` | WebSocket relay for actual upstream duplex events. Forwards `autostart` and `resume` parameters. A media service session with `program=1` requests live admission for the lifetime of its socket. |
| `GET /api/mode` | Current admission mode, active lanes and queue occupancy. |
| `PUT /api/mode` | Admin-only mode update. Send `{"mode":"live"}` or `{"mode":"batch"}`. |

Except for liveness, requests require `Authorization: Bearer <token>`, including the WebSocket upgrade. The gateway attaches its own optional engine bearer and keeps it out of application responses. Use a different bearer for mode changes.

The current `--target workstation` profile (`deploy/compose/omni-duplex.yml`) defaults to `OMNI_DUPLEX_CAP=4` (passed as `OMNI_WORKSTATION_CAP=4`), providing four FIFO slots shared by Chat Completions and Realtime in both modes. Legacy single-GPU split targets (`--target workstation-legacy`, MiniCPM-o) default to two shared slots (`OMNI_WORKSTATION_CAP=2`), and legacy single-node profiles default to one shared slot in batch mode and one Realtime socket alongside one Chat request in live mode. Set the `media` entry in `OMNI_GATEWAY_TOKENS` to the media bridge's dedicated bearer for automatic mode changes. A manual live setting remains active when the program disconnects. Queued requests wait for capacity within the configured deadline, then receive `429`. Closing a client connection releases its admission after closing the upstream request or socket. The engine owns cancellation and any detached-session grace period.

| Environment | Default or meaning |
| --- | --- |
| `OMNI_ENGINE_URL` | `http://omni-engine:8000` |
| `OMNI_MODEL_ID` | Required exact ID in upstream `/v1/models`. |
| `OMNI_CHECKPOINT` | Required revision recorded by the deployment. |
| `OMNI_EXPECTED_MODEL_ROOT` | Optional exact upstream `root` value. When set, the model must match both ID and root. |
| `OMNI_ENGINE_VERSION` | Deployment image version for duplex profiles that report version through image provenance. |
| `OMNI_GATEWAY_TOKEN` | Required application bearer. |
| `OMNI_GATEWAY_ADMIN_TOKEN` | Required separate administrator bearer. |
| `OMNI_GATEWAY_TOKENS` | Optional JSON object mapping additional service names to their independent tokens. |
| `OMNI_ENGINE_TOKEN` | Optional bearer for upstream only. |
| `OMNI_BATCH_CAP` | `1` |
| `OMNI_WORKSTATION_CAP` | `4` shared Chat/Realtime slots on default workstation (`OMNI_DUPLEX_CAP=4`); `2` on `--target workstation-legacy`. |
| `OMNI_TTS_WORKER_URL` | Optional TTS worker origin (default `http://omni-tts:8000` on workstation) used by `/v1/audio/speech`. |
| `OMNI_TTS_INTERNAL_TOKEN` | Bearer token attached when calling `omni-tts`. |
| `OMNI_TTS_TIMEOUT` | `60` seconds for `omni-tts` synthesis calls. |
| `OMNI_ASR_WORKER_URL` | Optional CPU ASR worker origin (default `http://omni-asr:8000` on workstation) used by `/v1/audio/transcriptions` and `/v1/audio/speech` verification. |
| `OMNI_ASR_INTERNAL_TOKEN` | Bearer token attached when calling `omni-asr`. |
| `OMNI_ASR_TIMEOUT` | `180` seconds for `omni-asr` transcription calls. |
| `OMNI_QUEUE_LIMIT` | `16` queued requests |
| `OMNI_QUEUE_TIMEOUT` | `5` seconds |
| `OMNI_REQUEST_TIMEOUT` | `1200` seconds to receive the Chat request body. After admission, a fresh total deadline of the same duration covers the upstream request and complete SSE response. Set an explicit value to override both. |
| `OMNI_HEALTH_TIMEOUT` | `3` seconds for upstream probes, connects and WebSocket handshake. |
| `OMNI_REALTIME_IDLE_TIMEOUT` | `120` seconds of application-frame inactivity across both directions. |

Health checks confirm the engine serves the configured model ID and report the engine's registered root. `checkpoint_root_verified` indicates that root matched the configured expected value. The checkpoint revision remains deployment metadata. Capabilities update after an actual successful Chat Completions response and upstream Realtime `session.created`. Duplex profiles report the pinned engine version with deployment provenance. [vLLM-Omni duplex API](https://docs.vllm.ai/projects/vllm-omni/en/v0.32.0/serving/realtime_duplex_api/)

Run the loopback tests from the repository root. They use lightweight HTTP and WebSocket fixtures.

The browser demo at `/` streams microphone audio and optional screen frames over the native duplex WebSocket. Its authenticated `POST /v1/browser-tickets` request selects `/v1/realtime` and returns a short-lived, single-use ticket for the upgrade.

```sh
uv run --no-project --with-requirements services/gateway/requirements.txt python -B -m unittest discover -s services/gateway/tests -v
```

## Thinking defaults

Omni Chat and LLM Chat/Responses default thinking on (`enable_thinking=true`) before template counting and inference. `apply_thinking_default` recognizes both `'none'` and `'off'` across `reasoning.effort`, `reasoning_effort`, and `chat_template_kwargs.reasoning_effort`. When the caller explicitly provides `chat_template_kwargs.reasoning_effort` without `enable_thinking`, the gateway avoids injecting a conflicting `enable_thinking` flag and treats thinking as enabled whenever `reasoning_effort` is not `'none'`/`'off'`. Note for `/llm/v1/responses`: vLLM's OpenAI `Reasoning.effort` Pydantic `Literal` rejects `reasoning.effort="off"` with HTTP 400 — callers disabling thinking via Responses should pass `reasoning.effort="none"`, `chat_template_kwargs.enable_thinking=false`, or `chat_template_kwargs.reasoning_effort="off"`. For `/llm`, when thinking is enabled and the caller omits `thinking_token_budget`, the gateway injects `LLM_DEFAULT_THINKING_TOKEN_BUDGET=16384` (unset leaves upstream `None`). The pinned adapters forward `thinking_token_budget` (nonnegative, or `-1` for unlimited reasoning within the total output cap) to the sampler for Chat and Responses; reasoning and answer tokens share the total output cap. `include_reasoning: false` hides returned reasoning; generated reasoning continues to count toward usage. CPU `omni-engine` explicitly sets `enable_thinking=false` and `reasoning: {"effort": "none"}` on voice duplex LLM turns to minimize first-token latency. These text reasoning controls apply to Chat/Responses. On `--target workstation-legacy`, native MiniCPM-o Realtime uses the model's official duplex policy. See [request fields and budget boundaries](../../docs/api.md#cot-默认与调用方预算).

## Realtime window configuration

On the default `--target workstation` (`omni-duplex 1.0`, model ID `omni-duplex`), CPU `omni-engine` routes voice turns to `OMNI_DUPLEX_LLM_MODEL=llm-default` (`262144` context) with `OMNI_DUPLEX_CAP=4` concurrent sessions and ordered conversation items for prefix caching, without 8K MiniCPM-o watermark eviction. On `--target workstation-legacy` (MiniCPM-o 8K), keep the pinned serving default: `basic`, high/low watermarks 8000/6000; the gateway forwards `session.update.session.extra_body` unchanged, including `sliding_window_mode`, basic watermarks and context retention limits (connect with `duplex=1&autostart=0` before the initial update). See [wire example and mode boundaries](../../docs/api.md#omni-实时历史窗口).

## Long-context Responses backend

With `deploy/compose/llm-tp2-qwen4.yml` (default `--target workstation`), `deploy/compose/llm-tp2.yml` (`--target workstation-qwen38` rollback), or legacy `deploy/compose/inference.yml` (`--target workstation-legacy`), use `/llm/v1` and `llm-default` (plus any extra aliases configured via `LLM_EXTRA_MODEL_ALIASES`, advertised in `/llm/v1/models` and reported ready in `/llm/healthz` `extra_aliases`). The primary endpoint is `POST /llm/v1/responses`; Chat Completions remains compatible. `/llm/healthz`, `/llm/v1/models` and `/llm/api/mode` describe only this backend. LLM and Omni have separate admission capacity. Text-backend configuration uses `LLM_ENGINE_URL`, `LLM_MODEL_ID`, `LLM_CHECKPOINT`, optional `LLM_ENGINE_TOKEN`, `LLM_DEFAULT_THINKING_TOKEN_BUDGET`, `LLM_EXTRA_MODEL_ALIASES`, and LLM-only admission/deadline overrides; see the Compose overlay for pinned values.

```python
from openai import OpenAI
client = OpenAI(base_url="http://localhost:18080/llm/v1", api_key="<application bearer>")
with client.responses.stream(model="llm-default", input="你好", max_output_tokens=512) as stream:
    for event in stream:
        if event.type == "response.output_text.delta":
            print(event.delta, end="", flush=True)
```

The `llm-default` Responses route accepts inline JPEG, PNG and WebP `input_image` items. `POST /llm/v1/responses/prompt_tokens` counts the same Responses inputs without generating or creating history.

HTTP Responses supports incremental SSE (`stream: true`), JSON Schema (sanitized by `schema_compat.apply_xgrammar_schema_compat` to strip unsupported `multipleOf`/`uniqueItems` and string `minLength`/`maxLength` alongside `pattern`/`format` for vLLM `xgrammar`), function-call output, owned `previous_response_id`, retrieval via `GET /llm/v1/responses/{id}` and cancellation via `POST /llm/v1/responses/{id}/cancel`. The tool contract accepts function definitions and returns calls for application execution. These operations define the pinned engine's supported HTTP/SSE subset. `/llm/v1/chat/prompt_tokens` counts Chat templates; Responses admission separately renders the complete continuation lineage.

The gateway replaces caller-supplied request IDs with authenticated owner-bound response IDs. Foreign retrieval, cancellation and continuation return 404. Stored responses live in engine RAM and disappear on restart; callers retain durable business history. Foreground stream disconnection cancels upstream work. Background work, including `background: true` plus streaming, keeps its admission lease after disconnection until completion, cancellation or deadline. Keep the admin secret stable across gateway restarts to retain response ownership verification.

The deployed OpenAI Python SDK 3.35.1 also passed typed `responses.stream()`, `get_final_response()`, owned continuation and retrieval against the real backend. [SDK evidence](../../evaluations/results/responses-sdk-workstation.json).

## External orchestration clients

Multiple worker conversations can share this provider through `/llm/v1` and `llm-default` (or configured `LLM_EXTRA_MODEL_ALIASES` aliases). Keep each worker's input history or `previous_response_id` chain separate. Long-running controllers can use `store: false` and persist their own history; stored continuation is process-local and ephemeral. Responses/SSE, function-call output, caller-supplied tool results, JSON Schema, retrieval and cancellation remain inference operations; the caller owns worker scheduling, handoffs, memory, tools and workspace/Git actions.

On the default TP=2 workstation (`deploy/compose/llm-tp2-qwen4.yml`, `Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE` on `vLLM 0.1.dev26393 (qwen4)`), the text engine and gateway default to eight generation sequences (`LLM_QWEN4_MAX_NUM_SEQS=8`, `LLM_QWEN4_MAX_MODEL_LEN=262144`) sharing `LLM_QWEN4_TOKEN_BUDGET=262144`. The `--target workstation-qwen38` rollback (`deploy/compose/llm-tp2.yml`, `ukisai/Swift-1.5-Qwen3.8-27b-INT4` on `vLLM 0.34.0`) keeps eight sequences (`LLM_TP2_MAX_NUM_SEQS=8`, `LLM_TP2_TOKEN_BUDGET=262144`), and the legacy single-GPU `Qwen3.5-9B` target (`--target workstation-legacy` / `deploy/compose/llm.yml`) defaults to four generation sequences (`LLM_MAX_NUM_SEQS=4`) with 9 GiB BF16 KV and `2048` max batched tokens. Active requests reserve fully rendered input plus maximum output, including tools, instructions and stored continuation history. Chat choices consume separate sequence slots and conservative token reservations. A private engine endpoint uses the same renderer and output-limit calculation as generation. Access stays on the engine's private network.

Set explicit `max_output_tokens` (Chat: `max_completion_tokens` / `max_tokens`) for shorter requests. Omitting it preserves the engine's default output limit and can reserve the entire remaining window, serializing requests. FIFO queueing prevents a stream of short requests from starving a long request. Capacity waits time out with `429` and `Retry-After`; an individually impossible reservation returns `400`. `/llm/api/mode` exposes reserved/available tokens and active sequences. Foreground, background, disconnect and cancellation use the same resource lease. Qualification covers four short simultaneous generations under the shared budget. Multiple full-window requests require a separate capacity evaluation.

Optional `LLM_QUEUE_LIMIT`, `LLM_QUEUE_TIMEOUT` and `LLM_REQUEST_TIMEOUT` configure only this backend; unset/empty values inherit the parent gateway's values (normally 16 / 5 s / 1200 s). Omni admission remains independent. Raising sequence or token limits requires renewed GPU capacity qualification.

On the default Qwen4 TP=2 workstation, `llm-engine` defaults to `MTP=1` with `LLM_QWEN4_MTP_INDEX_SHARE=1`, `LLM_QWEN4_KV_CACHE_DTYPE=fp8`, `LLM_QWEN4_INDEXER_KV_DTYPE=bf16`, `LLM_QWEN4_ENGRAM_DISK_OFFLOAD=1`, `LLM_QWEN4_DISABLE_CUSTOM_ALL_REDUCE=1`, `LLM_QWEN4_TRUST_REMOTE_CODE=1`, `LLM_QWEN4_COMPILATION_MODE=0` (CUDA graphs for batches `1,2,4,8,16,32`), `LLM_QWEN4_MAX_NUM_BATCHED_TOKENS=4096`, `LLM_QWEN4_ASYNC_SCHEDULING=1`, `--reasoning-parser qwen4`, `--tool-call-parser qwen4`, and `xgrammar` structured outputs. The optional shared Klein worker defaults to GPU 0 (`IMAGE_GPU_DEVICE=0`, away from `omni-tts` on GPU 1) and drains text admission before releasing KV or offloading TP=2 LLM weights (`OMNI_IMAGE_LLM_SLEEP_STRATEGY=auto`). [Workstation deployment](../../docs/deployment/workstation.md)

Antigravity documents an [external OpenAI-compatible provider interface](https://antigravity.google/docs/sdk/local-models/#external-openai-compatible-servers); [Agent Orchestrator](https://github.com/OrchestratorInc/agent-orchestrator) manages agent clients as a separate layer. This service is validated as a provider, with two independently continued caller histories and concurrently submitted typed SSE requests. Application projects own integration with their selected orchestration client. [Provider fixture evidence](../../evaluations/results/orchestrator-provider-workstation.json).
