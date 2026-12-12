import os
from pathlib import Path
import re
import tempfile
import unittest

from tools.compose import COMPOSE, ROOT, TARGETS, command, main


class ComposeEntrypointTests(unittest.TestCase):
    def test_default_stack_and_persistent_paths_are_anchored_to_repository(self):
        previous = Path.cwd()
        with tempfile.TemporaryDirectory() as directory:
            try:
                os.chdir(directory)
                args = command('workstation', ['up', '-d', '--wait'])
            finally:
                os.chdir(previous)
        self.assertEqual(args[:6], ['docker', 'compose', '--project-directory', str(ROOT),
                                   '--env-file', str(ROOT / '.env')])
        files = [args[i+1] for i, item in enumerate(args) if item == '-f']
        self.assertEqual(files, [str(COMPOSE / f'{name}.yml') for name in
                                 ('base', 'workstation', 'llm', 'inference', 'asr', 'llm-tp2', 'tts', 'omni-duplex')])
        self.assertEqual(args[-3:], ['up', '-d', '--wait'])

    def test_workstation_legacy_preserves_original_four_file_stack(self):
        args = command('workstation-legacy', ['config', '--quiet'])
        files = [Path(args[i+1]).stem for i, item in enumerate(args) if item == '-f']
        self.assertEqual(files, ['base', 'workstation', 'llm', 'inference'])

    def test_all_deployment_targets_use_existing_compose_files(self):
        for target in TARGETS:
            with self.subTest(target=target):
                args = command(target, ['config', '--quiet'])
                for i, item in enumerate(args):
                    if item == '-f':
                        self.assertTrue(Path(args[i+1]).is_file())

    def test_dedicated_image_routing_does_not_deploy_text_or_gpu_services(self):
        args = command('gateway', ['up'], remote_images=True)
        files = [Path(args[i+1]).stem for i, item in enumerate(args) if item == '-f']
        self.assertEqual(files, ['gateway-node', 'remote-images'])

    def test_optional_layers_do_not_replace_base_stack_or_consume_docker_arguments(self):
        args = command('workstation', ['--profile', 'assets', 'run', '--rm', 'image-model-fetch'],
                       images=True, vpn=True, media=True)
        files = [Path(args[i+1]).stem for i, item in enumerate(args) if item == '-f']
        self.assertEqual(files, ['base', 'workstation', 'llm', 'inference', 'asr', 'llm-tp2', 'tts', 'omni-duplex',
                                 'images', 'vpn', 'media'])
        self.assertEqual(args[-5:], ['--profile', 'assets', 'run', '--rm', 'image-model-fetch'])

    def test_shared_images_allowed_on_workstation_targets_and_rejected_elsewhere(self):
        workstation_targets = ('workstation', 'workstation-legacy')
        for target in workstation_targets:
            with self.subTest(target=target):
                args = command(target, ['up'], images=True)
                files = [Path(args[i+1]).stem for i, item in enumerate(args) if item == '-f']
                self.assertEqual(files[-1], 'images')
        for target in set(TARGETS) - set(workstation_targets):
            with self.subTest(target=target), self.assertRaises(ValueError):
                command(target, ['up'], images=True)

    def test_asr_overlay_deduplicates_workstation_appends_legacy_and_rejects_non_gateway(self):
        workstation_args = command('workstation', ['up'], asr=True)
        workstation_files = [Path(workstation_args[i+1]).stem for i, item in enumerate(workstation_args) if item == '-f']
        self.assertEqual(workstation_files.count('asr'), 1)
        legacy_args = command('workstation-legacy', ['up'], asr=True, images=True)
        legacy_files = [Path(legacy_args[i+1]).stem for i, item in enumerate(legacy_args) if item == '-f']
        self.assertEqual(legacy_files, ['base', 'workstation', 'llm', 'inference', 'asr', 'images'])
        for target in ('images', 'llm', 'omni'):
            with self.subTest(target=target), self.assertRaises(ValueError):
                command(target, ['up'], asr=True)
        self.assertEqual(main(['--target', 'workstation-legacy', '--asr', '--dry-run', '--', 'config', '--quiet']), 0)

    def test_llm_tp2_overlay_configures_mtp_engram_attention_and_hooks(self):
        self.assertFalse((COMPOSE / 'llm-tp2-qwen4.yml').exists())
        tp2_text = (COMPOSE / 'llm-tp2.yml').read_text(encoding='utf-8')
        expected_snippets = [
            'LLM_MODEL_ID: ${LLM_TP2_MODEL_ID:-Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE}',
            'LLM_CHECKPOINT: ${LLM_TP2_CHECKPOINT:-ee8dacf40c7a45f43a4ede1843499e99cbfb09b1}',
            'LLM_BASE_IMAGE: vllm/vllm-openai:qwen4@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286',
            'image: ${LLM_IMAGE:-omni-api-llm}',
            'LLM_LORA_NAME: ${LLM_TP2_LORA_NAME:-}',
            'LLM_LORA_REPO_ID: ${LLM_TP2_LORA_REPO_ID:-}',
            'LLM_LORA_CHECKPOINT: ${LLM_TP2_LORA_CHECKPOINT:-}',
            'LLM_GPU_MEMORY_UTILIZATION: ${LLM_TP2_GPU_MEMORY_UTILIZATION:-0.70}',
            'LLM_KV_CACHE_DTYPE: ${LLM_TP2_KV_CACHE_DTYPE:-fp8}',
            'LLM_ATTENTION_INDEXER_KV_DTYPE: ${LLM_TP2_INDEXER_KV_DTYPE:-bf16}',
            'LLM_ENGRAM_DISK_OFFLOAD: ${LLM_TP2_ENGRAM_DISK_OFFLOAD:-1}',
            'LLM_DISABLE_CUSTOM_ALL_REDUCE: ${LLM_TP2_DISABLE_CUSTOM_ALL_REDUCE:-1}',
            'LLM_TRUST_REMOTE_CODE: ${LLM_TP2_TRUST_REMOTE_CODE:-1}',
            'LLM_MAX_MODEL_LEN: ${LLM_TP2_MAX_MODEL_LEN:-131072}',
            'LLM_MAX_NUM_SEQS: ${LLM_TP2_MAX_NUM_SEQS:-4}',
            'LLM_MAX_NUM_BATCHED_TOKENS: ${LLM_TP2_MAX_NUM_BATCHED_TOKENS:-2048}',
            'LLM_CUDAGRAPH_CAPTURE_SIZES: ${LLM_TP2_CUDAGRAPH_CAPTURE_SIZES:-1,2,4}',
            'LLM_SPECULATIVE_METHOD: ${LLM_TP2_SPECULATIVE_METHOD:-mtp}',
            'LLM_ENABLE_MTP: ${LLM_TP2_ENABLE_MTP:-1}',
            'LLM_MTP_NUM_SPECULATIVE_TOKENS: ${LLM_TP2_MTP_NUM_SPECULATIVE_TOKENS:-1}',
            'LLM_MTP_INDEX_SHARE: ${LLM_TP2_MTP_INDEX_SHARE:-1}',
            'LLM_REASONING_PARSER: ${LLM_TP2_REASONING_PARSER:-qwen4}',
            'LLM_TOOL_CALL_PARSER: ${LLM_TP2_TOOL_CALL_PARSER:-qwen4}',
            'LLM_STRUCTURED_OUTPUTS_BACKEND: ${LLM_TP2_STRUCTURED_OUTPUTS_BACKEND:-xgrammar}',
            'VLLM_SPARSE_INDEXER_MAX_LOGITS_MB: ${LLM_TP2_INDEXER_MAX_LOGITS_MB:-128}',
            'LLM_ENGINE_VERSION: vLLM 0.1.dev26393 (qwen4)',
            'LLM_MAX_NUM_SEQS: ${LLM_TP2_MAX_NUM_SEQS:-4}',
            'LLM_TOKEN_BUDGET: ${LLM_TP2_TOKEN_BUDGET:-131072}',
            'LLM_DEFAULT_THINKING_TOKEN_BUDGET: ${LLM_DEFAULT_THINKING_TOKEN_BUDGET:-16384}',
            'LLM_EXTRA_MODEL_ALIASES: ${LLM_TP2_EXTRA_MODEL_ALIASES:-}',
            '- ${OMNI_MODEL_DATA:-./data/models}:/models:ro',
            '- vllm-compile-cache:/root/.cache/vllm',
            '- triton-cache:/root/.triton',
            'start_period: 8m',
            'vllm-compile-cache: {}',
            'triton-cache: {}',
        ]
        for snippet in expected_snippets:
            with self.subTest(snippet=snippet):
                self.assertIn(snippet, tp2_text)
        self.assertNotIn('VLLM_USE_RUST_FRONTEND', tp2_text)
        self.assertIn('  llm-model-fetch:\n    image: ${LLM_IMAGE:-omni-api-llm}\n    environment: *llm-tp2', tp2_text)
        self.assertIn('    environment:\n      <<: *llm-tp2', tp2_text)

    def test_compose_uses_neutral_project_network_and_image_names(self):
        base_text = (COMPOSE / 'base.yml').read_text(encoding='utf-8')
        self.assertIn('name: omni-api', base_text)
        self.assertIn('name: ${OMNI_NETWORK:-omni-api}', base_text)
        forbidden_tags = (':qwen4', ':0.34.0', ':0.32.0', ':qwen3-0.6b', ':small-int8', ':klein4b', ':1.0')
        for compose_file in sorted(COMPOSE.glob('*.yml')):
            text = compose_file.read_text(encoding='utf-8')
            with self.subTest(file=compose_file.name):
                self.assertNotIn('tuber', text.lower())
                self.assertNotIn('LLM_QWEN4_', text)
                for line in text.splitlines():
                    match = re.match(r'^\s*image:\s*(.+?)\s*$', line)
                    if match and 'bluenviron/mediamtx' not in match.group(1):
                        for tag in forbidden_tags:
                            self.assertNotIn(tag, match.group(1))

    def test_omni_duplex_and_env_example_sync_tp2_defaults(self):
        duplex_text = (COMPOSE / 'omni-duplex.yml').read_text(encoding='utf-8')
        self.assertIn('OMNI_MODEL_ID: ${OMNI_DUPLEX_MODEL_ID:-omni-duplex}', duplex_text)
        self.assertIn('OMNI_LLM_MODEL: ${OMNI_DUPLEX_LLM_MODEL:-llm-default}', duplex_text)
        self.assertIn('OMNI_MAX_MODEL_LEN: ${LLM_TP2_MAX_MODEL_LEN:-131072}', duplex_text)
        tts_text = (COMPOSE / 'tts.yml').read_text(encoding='utf-8')
        self.assertIn('device_ids: ["${TTS_GPU_DEVICE:-0}"]', tts_text)

        env_text = (ROOT / '.env.example').read_text(encoding='utf-8')
        self.assertNotIn('LLM_QWEN4_', env_text)
        self.assertNotIn('TUBER_OMNI_NETWORK', env_text)

        env_lines = {}
        for line in env_text.splitlines():
            stripped = line.strip()
            if stripped and not stripped.startswith('#') and '=' in stripped:
                key, value = stripped.split('=', 1)
                env_lines[key] = value

        expected_env = {
            'OMNI_NETWORK': 'omni-api',
            'TTS_GPU_DEVICE': '0',
            'LLM_TP2_MODEL_ID': 'Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE',
            'LLM_TP2_CHECKPOINT': 'ee8dacf40c7a45f43a4ede1843499e99cbfb09b1',
            'LLM_TP2_GPU_MEMORY_UTILIZATION': '0.70',
            'LLM_TP2_KV_CACHE_BYTES': '',
            'LLM_TP2_KV_CACHE_DTYPE': 'fp8',
            'LLM_TP2_INDEXER_KV_DTYPE': 'bf16',
            'LLM_TP2_ENGRAM_DISK_OFFLOAD': '1',
            'LLM_TP2_DISABLE_CUSTOM_ALL_REDUCE': '1',
            'LLM_TP2_TRUST_REMOTE_CODE': '1',
            'LLM_TP2_MAX_MODEL_LEN': '131072',
            'LLM_TP2_MAX_NUM_SEQS': '4',
            'LLM_TP2_MAX_NUM_BATCHED_TOKENS': '2048',
            'LLM_TP2_COMPILATION_MODE': '0',
            'LLM_TP2_CUDAGRAPH_CAPTURE_SIZES': '1,2,4',
            'LLM_TP2_ASYNC_SCHEDULING': '1',
            'LLM_TP2_ENABLE_PREFIX_CACHING': '1',
            'LLM_TP2_MAMBA_CACHE_MODE': '',
            'LLM_TP2_MAMBA_BLOCK_SIZE': '4096',
            'LLM_TP2_MM_ENCODER_TP_MODE': 'weights',
            'LLM_TP2_SPECULATIVE_METHOD': 'mtp',
            'LLM_TP2_ENABLE_MTP': '1',
            'LLM_TP2_MTP_NUM_SPECULATIVE_TOKENS': '1',
            'LLM_TP2_MTP_INDEX_SHARE': '1',
            'LLM_TP2_DRAFT_MODEL_ID': '',
            'LLM_TP2_DRAFT_CHECKPOINT': '',
            'LLM_TP2_DRAFT_TENSOR_PARALLEL_SIZE': '2',
            'LLM_TP2_NUM_SPECULATIVE_TOKENS': '',
            'LLM_TP2_ENABLE_LORA': '0',
            'LLM_TP2_LORA_NAME': '',
            'LLM_TP2_LORA_REPO_ID': '',
            'LLM_TP2_LORA_CHECKPOINT': '',
            'LLM_TP2_EXTRA_MODEL_ALIASES': '',
            'LLM_TP2_MAX_LORAS': '2',
            'LLM_TP2_MAX_LORA_RANK': '32',
            'LLM_TP2_REASONING_PARSER': 'qwen4',
            'LLM_TP2_TOOL_CALL_PARSER': 'qwen4',
            'LLM_TP2_STRUCTURED_OUTPUTS_BACKEND': 'xgrammar',
            'LLM_TP2_INDEXER_MAX_LOGITS_MB': '128',
            'LLM_TP2_TOKEN_BUDGET': '131072',
            'OMNI_DUPLEX_MODEL_ID': 'omni-duplex',
            'OMNI_DUPLEX_LLM_MODEL': 'llm-default',
        }
        for key, value in expected_env.items():
            with self.subTest(key=key):
                self.assertEqual(env_lines.get(key), value)
