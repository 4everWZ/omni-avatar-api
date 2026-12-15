import asyncio
import base64
import hashlib
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from aiohttp import ClientError
from aiohttp.test_utils import TestClient, TestServer

from services.gateway.admission import Busy
from services.gateway.app import create_app
from services.gateway.config import Config
from services.gateway.image_jobs import ImageJobs, ImageQueue


class FixtureJobs(ImageJobs):
    engine_phase = 'awake'
    run_phase = 'idle'
    broken_wake = False
    broken_capabilities = False

    def __init__(self, text, root):
        super().__init__(text, root, root, 'http://worker', 'worker', 'engine', 1)
        self.calls = []
        self.last_prepare_payload = None
        self.capabilities_payload = {
            'backend': 'flux2_klein',
            'base_model': 'black-forest-labs/FLUX.2-klein-4B',
            'revision': 'rev-1',
            'default_size': '1024x1024',
            'supported_sizes': ['1024x1024', '1344x768', '768x1344', '896x1152', '1152x896'],
            'supports_reference_image': True,
            'max_adapters': 2,
            'scale_range': {'min_exclusive': 0.0, 'max': 1.5},
            'adapters': [
                {
                    'id': 'style-a',
                    'base_model': 'black-forest-labs/FLUX.2-klein-4B',
                    'weights_file': 'weights.safetensors',
                    'revision': hashlib.sha256(b'a').hexdigest(),
                    'default_scale': 0.85,
                    'supports_reference_image': True,
                    'trigger_words': ['token-a'],
                    'recommended_sizes': ['1024x1024'],
                    'notes': '',
                    'compatible': True,
                },
                {
                    'id': 'style-b',
                    'base_model': 'black-forest-labs/FLUX.2-klein-4B',
                    'weights_file': 'weights.safetensors',
                    'revision': hashlib.sha256(b'b').hexdigest(),
                    'default_scale': 1.0,
                    'supports_reference_image': False,
                    'trigger_words': [],
                    'recommended_sizes': [],
                    'notes': '',
                    'compatible': True,
                },
                {
                    'id': 'style-incompatible',
                    'base_model': 'other/base-model',
                    'weights_file': 'weights.safetensors',
                    'revision': hashlib.sha256(b'c').hexdigest(),
                    'default_scale': 1.0,
                    'supports_reference_image': True,
                    'trigger_words': [],
                    'recommended_sizes': [],
                    'notes': '',
                    'compatible': False,
                },
            ],
        }

    async def llm(self, action):
        self.calls.append(action)
        if action == 'wake' and self.broken_wake:
            raise OSError('fixture')
        self.engine_phase = {'wake': 'awake', 'release_kv': 'kv_released',
                             'offload': 'weights_offloaded'}[action]
        return self.engine_phase

    async def worker(self, method, path, **options):
        if path == '/capabilities':
            if self.broken_capabilities:
                raise ClientError('worker unreachable')
            return self.capabilities_payload
        if path == '/state':
            return {'busy': self.run_phase == 'running', 'id': getattr(self, 'worker_id', None),
                    'free_bytes': 4_000_000 if self.engine_phase == 'weights_offloaded' else 0}
        if method == 'PUT' and path.startswith('/prepare/'):
            self.worker_id = path.rsplit('/', 1)[1]
            self.last_prepare_payload = options.get('json')
            self.run_phase = 'prepared'
        elif method == 'PUT':
            self.worker_id = path.rsplit('/', 1)[1]
            self.run_phase = 'running'
        if path.endswith('/cancel'):
            self.run_phase = 'cancelled'
        adapters_by_id = {a['id']: a for a in self.capabilities_payload.get('adapters', [])}
        payload = self.last_prepare_payload or {}
        adapters_used = [
            {
                'id': item['id'],
                'scale': item['scale'],
                'revision': adapters_by_id[item['id']]['revision'],
            }
            for item in payload.get('adapters', [])
            if item['id'] in adapters_by_id
        ]
        return {
            'state': self.run_phase,
            'output': {
                'png': base64.b64encode(b'test pixels').decode(),
                'width': payload.get('width', 1024),
                'height': payload.get('height', 1024),
                'adapters_used': adapters_used,
                'timing': {'inference': .02},
                'worker_peak_reserved_bytes': 42,
            },
        }


class ImageJobTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        root = self.enterContext(tempfile.TemporaryDirectory())
        root_config = Config('http://engine', 'model', 'pin', ('client', 'other'), 'admin')
        llm = Config('http://text', 'text', 'pin', ('client', 'other'), 'admin',
                     realtime_enabled=False, batch_cap=4, token_budget=1000, queue_timeout=.025)

        def image_factory(text):
            self.jobs = FixtureJobs(text, root)
            return self.jobs

        app = create_app(root_config, llm, image_factory=image_factory)
        self.client = TestClient(TestServer(app))
        await self.client.start_server()
        self.addAsyncCleanup(self.client.close)
        self.auth = {'Authorization': 'Bearer client'}
        await self.until(lambda: self.jobs.text.admission.paused is None)

    async def until(self, predicate):
        async with asyncio.timeout(3):
            while not predicate():
                await asyncio.sleep(.005)

    async def submit(self, payload=None):
        body = {'prompt': 'anime portrait', 'seed': 7} if payload is None else payload
        async with await self.client.post('/v1/images/jobs', headers=self.auth, json=body) as reply:
            self.assertEqual(reply.status, 202)
            return reply.headers['Location']

    async def test_image_job_drains_llm_and_restores_after_completion(self):
        self.jobs.calls.clear()
        admission = self.jobs.text.admission
        async with admission.hold('chat', tokens=1):
            path = await self.submit()
            await self.until(lambda: admission.paused)
            self.assertFalse(self.jobs.calls)
            with self.assertRaises(Busy):
                async with admission.hold('chat', tokens=1):
                    self.fail('Generation entered during a drain')
        await self.until(lambda: self.jobs.run_phase == 'running')
        self.assertEqual(self.jobs.calls, ['release_kv', 'offload'])
        self.jobs.run_phase = 'completed'
        await self.until(lambda: self.jobs.active is None)
        self.assertEqual(self.jobs.engine_phase, 'awake')
        self.assertIsNone(admission.paused)
        self.assertFalse(self.jobs.marker.exists())
        async with await self.client.get(path, headers=self.auth) as reply:
            data = await reply.json()
            self.assertEqual(data['state'], 'completed')
            self.assertEqual(data['gpu_release'], 'weights_and_kv')
            self.assertEqual((data['width'], data['height']), (1024, 1024))
            self.assertEqual(data['adapters_used'], [])
        async with await self.client.get(data['result_url'], headers=self.auth) as reply:
            self.assertEqual(await reply.read(), b'test pixels')
        async with await self.client.get(data['result_url'], headers={'Authorization': 'Bearer other'}) as reply:
            self.assertEqual(reply.status, 404)

    async def test_cancel_is_terminal_only_after_worker_drains_and_llm_wakes(self):
        path = await self.submit()
        await self.until(lambda: self.jobs.run_phase == 'running')
        async with await self.client.post(path + '/cancel', headers=self.auth) as reply:
            self.assertEqual((await reply.json())['state'], 'cancelling')
        await self.until(lambda: self.jobs.active is None)
        async with await self.client.get(path, headers=self.auth) as reply:
            self.assertEqual((await reply.json())['state'], 'cancelled')
        self.assertEqual(self.jobs.engine_phase, 'awake')
        self.assertFalse(list(Path(self.jobs.root).glob('*.png')))

    async def test_failed_restore_holds_admission_until_confirmed_recovery(self):
        path = await self.submit()
        await self.until(lambda: self.jobs.run_phase == 'running')
        self.jobs.broken_wake = True
        self.jobs.run_phase = 'completed'
        await self.until(lambda: self.jobs.active is None)
        async with await self.client.get(path, headers=self.auth) as reply:
            data = await reply.json()
            self.assertEqual((data['state'], data['error']), ('failed', 'llm_restore_failed'))
        self.assertEqual(self.jobs.text.admission.paused, 'image_gpu_recovery_failed')
        self.assertTrue(self.jobs.marker.exists())
        self.jobs.broken_wake = False
        await self.until(lambda: self.jobs.text.admission.paused is None)
        self.assertFalse(self.jobs.marker.exists())

    async def test_offload_strategy_skips_release_kv(self):
        self.jobs.sleep_strategy = 'offload'
        self.jobs.calls.clear()
        path = await self.submit()
        await self.until(lambda: self.jobs.run_phase == 'running')
        self.assertEqual(self.jobs.calls, ['offload'])
        self.jobs.run_phase = 'completed'
        await self.until(lambda: self.jobs.active is None)
        async with await self.client.get(path, headers=self.auth) as reply:
            data = await reply.json()
            self.assertEqual(data['state'], 'completed')
            self.assertEqual(data['gpu_release'], 'weights_and_kv')

    async def test_capabilities_endpoint_auth_and_unavailable_fallback(self):
        async with await self.client.get('/v1/images/capabilities') as reply:
            self.assertEqual(reply.status, 401)
        async with await self.client.get('/v1/images/capabilities', headers=self.auth) as reply:
            self.assertEqual(reply.status, 200)
            caps = await reply.json()
            self.assertEqual(caps['backend'], 'flux2_klein')
            self.assertEqual(len(caps['adapters']), 3)
        self.jobs.broken_capabilities = True
        async with await self.client.get('/v1/images/capabilities', headers=self.auth) as reply:
            self.assertEqual(reply.status, 503)
            self.assertEqual((await reply.json())['error']['code'], 'image_worker_unavailable')

    async def test_multisize_and_adapters_submit_and_receipt(self):
        path = await self.submit({
            'prompt': 'wide scene',
            'seed': 11,
            'width': 1344,
            'height': 768,
            'adapters': [{'id': 'style-a'}, {'id': 'style-b', 'scale': 1.25}],
        })
        await self.until(lambda: self.jobs.run_phase == 'running')
        self.assertEqual(self.jobs.last_prepare_payload['width'], 1344)
        self.assertEqual(self.jobs.last_prepare_payload['height'], 768)
        self.assertEqual(self.jobs.last_prepare_payload['adapters'], [
            {'id': 'style-a', 'scale': 0.85},
            {'id': 'style-b', 'scale': 1.25},
        ])
        self.jobs.run_phase = 'completed'
        await self.until(lambda: self.jobs.active is None)
        async with await self.client.get(path, headers=self.auth) as reply:
            data = await reply.json()
            self.assertEqual(data['state'], 'completed')
            self.assertEqual((data['width'], data['height']), (1344, 768))
            self.assertEqual(data['adapters_used'], [
                {'id': 'style-a', 'scale': 0.85, 'revision': hashlib.sha256(b'a').hexdigest()},
                {'id': 'style-b', 'scale': 1.25, 'revision': hashlib.sha256(b'b').hexdigest()},
            ])

    async def test_submit_rejects_invalid_sizes_and_adapters(self):
        cases = [
            ({'prompt': 'test', 'width': 512, 'height': 512}, 400, 'invalid_image_request'),
            ({'prompt': 'test', 'width': 1024}, 400, 'invalid_image_request'),
            ({'prompt': 'test', 'adapters': [{'id': 'unknown'}]}, 400, 'invalid_image_adapter'),
            ({'prompt': 'test', 'adapters': [{'id': 'style-incompatible'}]}, 400, 'incompatible_image_adapter'),
            ({'prompt': 'test', 'reference_image_base64': 'AAAA', 'adapters': [{'id': 'style-b'}]},
             400, 'incompatible_image_adapter'),
            ({'prompt': 'test', 'adapters': [{'id': 'style-a', 'scale': 0.0}]}, 400, 'invalid_image_adapter'),
            ({'prompt': 'test', 'adapters': [{'id': 'style-a', 'scale': 1.6}]}, 400, 'invalid_image_adapter'),
            ({'prompt': 'test', 'adapters': [{'id': 'style-a', 'scale': True}]}, 400, 'invalid_image_adapter'),
            ({'prompt': 'test', 'adapters': [{'id': 'style-a'}, {'id': 'style-a'}]}, 400, 'invalid_image_adapter'),
            ({'prompt': 'test', 'adapters': [{'id': 'style-a'}, {'id': 'style-b'}, {'id': 'style-c'}]},
             400, 'invalid_image_adapter'),
        ]
        for body, status, code in cases:
            with self.subTest(body=body):
                async with await self.client.post('/v1/images/jobs', headers=self.auth, json=body) as reply:
                    self.assertEqual(reply.status, status)
                    self.assertEqual((await reply.json())['error']['code'], code)

        self.jobs.broken_capabilities = True
        async with await self.client.post('/v1/images/jobs', headers=self.auth, json={
            'prompt': 'test', 'adapters': [{'id': 'style-a'}],
        }) as reply:
            self.assertEqual(reply.status, 503)
            self.assertEqual((await reply.json())['error']['code'], 'image_worker_unavailable')


class ImageJobsEnvTests(unittest.TestCase):
    def test_legacy_job_view_defaults(self):
        legacy = {'id': 'abc', 'owner': 'secret', 'state': 'completed', 'seed': 7, 'created_at': 1.0}
        view = ImageQueue.view(legacy)
        self.assertNotIn('owner', view)
        self.assertEqual((view['width'], view['height']), (1024, 1024))
        self.assertEqual(view['adapters_used'], [])
        self.assertEqual(view['result_url'], '/v1/images/jobs/abc/result')

    def test_from_env_allows_zero_or_empty_kv_bytes_and_sleep_strategy(self):
        text = SimpleNamespace(config=Config('http://text', 'text', 'pin', ('client',), 'admin'))
        base_env = {
            'OMNI_IMAGE_DATA': '/tmp/img-data',
            'OMNI_GPU_SWITCH_ROOT': '/tmp/gpu-switch',
            'OMNI_IMAGE_WORKER_URL': 'http://omni-images:8000',
            'OMNI_IMAGE_INTERNAL_TOKEN': 'img-token',
            'LLM_GPU_CONTROL_TOKEN': 'llm-token',
        }
        for extra in ({}, {'LLM_KV_CACHE_BYTES': ''}, {'LLM_KV_CACHE_BYTES': '0'}):
            with self.subTest(extra=extra), patch.dict(os.environ, base_env | extra, clear=True):
                jobs = ImageJobs.from_env(text)
                self.assertEqual(jobs.kv_bytes, 0)
                self.assertEqual(jobs.sleep_strategy, 'auto')

        with patch.dict(os.environ, base_env | {
            'LLM_KV_CACHE_BYTES': '9663676416',
            'OMNI_IMAGE_LLM_SLEEP_STRATEGY': 'offload',
        }, clear=True):
            jobs = ImageJobs.from_env(text)
            self.assertEqual(jobs.kv_bytes, 9663676416)
            self.assertEqual(jobs.sleep_strategy, 'offload')

        for bad_env in (
            {'LLM_KV_CACHE_BYTES': '-1'},
            {'OMNI_IMAGE_MIN_FREE_MIB': '0'},
            {'OMNI_IMAGE_LLM_SLEEP_STRATEGY': 'invalid'},
        ):
            with self.subTest(bad_env=bad_env), patch.dict(os.environ, base_env | bad_env, clear=True):
                with self.assertRaises(ValueError):
                    ImageJobs.from_env(text)
