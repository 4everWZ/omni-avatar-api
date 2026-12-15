import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from threading import Event
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

from services.images.app import create_app
from services.images.backends import (
    AdapterRegistry,
    Cancelled,
    Flux2KleinBackend,
    ImageValidationError,
    MODEL,
    SUPPORTED_SIZES,
    create_backend,
)
from services.images.model import Klein


def _write_adapter(root: Path, adapter_id: str, *, base_model: str = MODEL,
                   weights_file: str = 'weights.safetensors', weights_bytes: bytes = b'lora-bytes',
                   default_scale: float = 0.85, supports_reference_image: bool = True,
                   trigger_words=None, recommended_sizes=None, notes: str = 'neutral note') -> Path:
    adapter_dir = root / adapter_id
    adapter_dir.mkdir(parents=True, exist_ok=True)
    weights_path = adapter_dir / weights_file
    weights_path.parent.mkdir(parents=True, exist_ok=True)
    weights_path.write_bytes(weights_bytes)
    manifest = {
        'id': adapter_id,
        'base_model': base_model,
        'weights_file': weights_file,
        'default_scale': default_scale,
        'supports_reference_image': supports_reference_image,
        'trigger_words': ['token-a'] if trigger_words is None else trigger_words,
        'recommended_sizes': ['1024x1024', '896x1152'] if recommended_sizes is None else recommended_sizes,
        'notes': notes,
    }
    (adapter_dir / 'adapter.json').write_text(json.dumps(manifest), encoding='utf-8')
    return weights_path


class AdapterRegistryTests(unittest.TestCase):
    def test_unset_or_missing_adapters_dir_returns_empty(self):
        with patch.dict(os.environ, {}, clear=True):
            registry = AdapterRegistry(base_model=MODEL)
            self.assertEqual(registry.list_adapters(), [])

        missing = Path('/tmp/nonexistent-omni-image-adapters-dir-xyz')
        registry = AdapterRegistry(missing, base_model=MODEL)
        self.assertEqual(registry.list_adapters(), [])

    def test_valid_adapters_hash_and_compatibility(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w1 = _write_adapter(root, 'style-a', weights_bytes=b'alpha-weights')
            _write_adapter(root, 'style-other', base_model='other/base-model', weights_bytes=b'beta-weights')

            registry = AdapterRegistry(root, base_model=MODEL)
            adapters = {a.id: a for a in registry.list_adapters()}
            self.assertEqual(set(adapters), {'style-a', 'style-other'})

            self.assertTrue(adapters['style-a'].compatible)
            self.assertEqual(adapters['style-a'].revision, hashlib.sha256(b'alpha-weights').hexdigest())
            self.assertEqual(adapters['style-a'].weights_path, w1.resolve())
            self.assertEqual(adapters['style-a'].default_scale, 0.85)
            self.assertTrue(adapters['style-a'].supports_reference_image)

            self.assertFalse(adapters['style-other'].compatible)
            cap_dict = adapters['style-a'].to_dict()
            self.assertNotIn('weights_path', cap_dict)
            self.assertEqual(cap_dict['revision'], hashlib.sha256(b'alpha-weights').hexdigest())

    def test_rejects_path_traversal_and_symlink_escape(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outside = root / 'outside.safetensors'
            outside.write_bytes(b'secret')

            # Relative parent traversal in weights_file
            trav_dir = root / 'trav-adapter'
            trav_dir.mkdir()
            (trav_dir / 'adapter.json').write_text(json.dumps({
                'id': 'trav-adapter',
                'base_model': MODEL,
                'weights_file': '../outside.safetensors',
                'default_scale': 1.0,
                'supports_reference_image': True,
            }), encoding='utf-8')

            # Symlink escape inside adapter directory
            sym_dir = root / 'sym-adapter'
            sym_dir.mkdir()
            (sym_dir / 'weights.safetensors').symlink_to(outside)
            (sym_dir / 'adapter.json').write_text(json.dumps({
                'id': 'sym-adapter',
                'base_model': MODEL,
                'weights_file': 'weights.safetensors',
                'default_scale': 1.0,
                'supports_reference_image': True,
            }), encoding='utf-8')

            # Mismatched id
            bad_id_dir = root / 'bad-id'
            bad_id_dir.mkdir()
            (bad_id_dir / 'weights.safetensors').write_bytes(b'x')
            (bad_id_dir / 'adapter.json').write_text(json.dumps({
                'id': 'different-id',
                'base_model': MODEL,
                'weights_file': 'weights.safetensors',
            }), encoding='utf-8')

            registry = AdapterRegistry(root, base_model=MODEL)
            self.assertEqual(registry.list_adapters(), [])
            self.assertIn('trav-adapter', registry.errors)
            self.assertIn('sym-adapter', registry.errors)
            self.assertIn('bad-id', registry.errors)


class _DummyModule:
    def __init__(self, name):
        self.name = name
        self.device = 'cpu'
        self.loaded_state = None
        self.restored_buffers = []
        self.state = {f'{name}.weight': object()}

    def to(self, device):
        self.device = device
        return self

    def state_dict(self):
        return self.state

    def load_state_dict(self, weights, assign=True):
        self.device = 'cpu'
        self.loaded_state = (weights, assign)

    def modules(self):
        return []


class _FakePipe:
    def __init__(self, *, fail_inference=False, fail_unload=False):
        self.transformer = _DummyModule('transformer')
        self.vae = _DummyModule('vae')
        self.fail_inference = fail_inference
        self.fail_unload = fail_unload
        self.events = []

    def load_lora_weights(self, path, adapter_name=None, local_files_only=False):
        self.events.append(('load_lora', path, adapter_name, local_files_only))

    def set_adapters(self, adapter_names, adapter_weights=None):
        self.events.append(('set_adapters', list(adapter_names), list(adapter_weights)))

    def unload_lora_weights(self):
        self.events.append(('unload_lora',))
        if self.fail_unload:
            raise RuntimeError('unload failure')

    def __call__(self, **kwargs):
        self.events.append(('infer', kwargs['width'], kwargs['height']))
        if self.fail_inference:
            raise Cancelled()
        return SimpleNamespace(images=[Image.new('RGB', (kwargs['width'], kwargs['height']), color=(10, 20, 30))])


class Flux2KleinBackendTests(unittest.TestCase):
    def test_factory_and_reexport(self):
        self.assertIs(Klein, Flux2KleinBackend)
        with patch.dict(os.environ, {'OMNI_IMAGE_BACKEND': 'flux2_klein', 'OMNI_IMAGE_STEPS': '6'}, clear=True):
            backend = create_backend(model_path='/tmp/model')
            self.assertIsInstance(backend, Flux2KleinBackend)
            self.assertEqual(backend.num_inference_steps, 6)
        with patch.dict(os.environ, {'OMNI_IMAGE_BACKEND': 'unknown_driver'}, clear=True):
            with self.assertRaises(ValueError):
                create_backend(model_path='/tmp/model')

    def test_validation_rejects_bad_size_and_adapters_before_cpu_or_gpu_load(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_adapter(root, 'style-a', supports_reference_image=False)
            _write_adapter(root, 'style-b')
            _write_adapter(root, 'style-c')
            _write_adapter(root, 'style-other', base_model='other/base')

            backend = Flux2KleinBackend(Path('/models/test'), adapters_dir=root)
            backend.load_cpu = MagicMock(side_effect=AssertionError('load_cpu must not run on invalid request'))

            # Valid default capabilities
            caps = backend.capabilities()
            self.assertEqual(caps['backend'], 'flux2_klein')
            self.assertEqual(caps['base_model'], MODEL)
            self.assertEqual(caps['supported_sizes'], list(SUPPORTED_SIZES))
            self.assertEqual(caps['max_adapters'], 2)

            invalid_cases = [
                ({'prompt': 'test', 'seed': 1, 'width': 512, 'height': 512}, 'invalid_image_request'),
                ({'prompt': 'test', 'seed': 1, 'width': 1024}, 'invalid_image_request'),
                ({'prompt': 'test', 'seed': 1, 'adapters': [{'id': 'missing'}]}, 'invalid_image_adapter'),
                ({'prompt': 'test', 'seed': 1, 'adapters': [{'id': 'style-other'}]}, 'incompatible_image_adapter'),
                ({'prompt': 'test', 'seed': 1, 'adapters': [{'id': 'style-b', 'scale': 0.0}]}, 'invalid_image_adapter'),
                ({'prompt': 'test', 'seed': 1, 'adapters': [{'id': 'style-b', 'scale': 1.6}]}, 'invalid_image_adapter'),
                ({'prompt': 'test', 'seed': 1, 'adapters': [{'id': 'style-b'}, {'id': 'style-b'}]}, 'invalid_image_adapter'),
                ({'prompt': 'test', 'seed': 1, 'adapters': [
                    {'id': 'style-a'}, {'id': 'style-b'}, {'id': 'style-c'}
                ]}, 'invalid_image_adapter'),
                ({'prompt': 'test', 'seed': 1, 'reference_image_base64': 'AAAA',
                  'adapters': [{'id': 'style-a'}]}, 'incompatible_image_adapter'),
            ]
            for payload, expected_code in invalid_cases:
                with self.subTest(payload=payload):
                    with self.assertRaises(ImageValidationError) as ctx:
                        backend.prepare(payload, Event())
                    self.assertEqual(ctx.exception.code, expected_code)
            backend.load_cpu.assert_not_called()

    def _run_generate(self, backend, pipe, prepared):
        fake_cuda = SimpleNamespace(
            reset_peak_memory_stats=MagicMock(),
            synchronize=MagicMock(),
            max_memory_reserved=MagicMock(return_value=123456),
            empty_cache=MagicMock(),
        )
        fake_torch = SimpleNamespace(
            inference_mode=lambda: _NullContext(),
            cuda=fake_cuda,
            Generator=lambda device=None: SimpleNamespace(manual_seed=lambda s: f'gen-{s}'),
        )
        backend.pipe = pipe
        backend.cpu_weights = [
            (pipe.transformer, pipe.transformer.state_dict(), []),
            (pipe.vae, pipe.vae.state_dict(), []),
        ]
        with patch.dict('sys.modules', {'torch': fake_torch}):
            return backend.generate(prepared, Event()), fake_cuda

    def test_generate_task_scoped_lora_load_and_unload_lifecycle(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            w_a = _write_adapter(root, 'style-a', weights_bytes=b'a', default_scale=0.7)
            w_b = _write_adapter(root, 'style-b', weights_bytes=b'b', default_scale=1.0)

            backend = Flux2KleinBackend(Path('/models/test'), adapters_dir=root)
            width, height, resolved = backend.validate_request({
                'prompt': 'landscape study',
                'seed': 42,
                'width': 1344,
                'height': 768,
                'adapters': [{'id': 'style-a'}, {'id': 'style-b', 'scale': 1.2}],
            })
            pipe = _FakePipe()
            embeds = SimpleNamespace(to=lambda device: 'cuda-embeds')
            prepared = (None, embeds, 42, width, height, resolved, {'load_cpu': 0.1, 'encode_cpu': 0.2})

            result, fake_cuda = self._run_generate(backend, pipe, prepared)
            self.assertEqual((result['width'], result['height']), (1344, 768))
            self.assertEqual(len(result['adapters_used']), 2)
            self.assertEqual(result['adapters_used'][0]['id'], 'style-a')
            self.assertEqual(result['adapters_used'][0]['scale'], 0.7)
            self.assertEqual(result['adapters_used'][0]['revision'], hashlib.sha256(b'a').hexdigest())
            self.assertEqual(result['adapters_used'][1]['id'], 'style-b')
            self.assertEqual(result['adapters_used'][1]['scale'], 1.2)

            self.assertEqual(pipe.events, [
                ('load_lora', str(w_a.resolve()), 'style-a', True),
                ('load_lora', str(w_b.resolve()), 'style-b', True),
                ('set_adapters', ['style-a', 'style-b'], [0.7, 1.2]),
                ('infer', 1344, 768),
                ('unload_lora',),
            ])
            self.assertIsNotNone(pipe.transformer.loaded_state)
            self.assertIsNotNone(pipe.vae.loaded_state)
            fake_cuda.empty_cache.assert_called_once()

    def test_generate_without_adapters_skips_lora_calls(self):
        backend = Flux2KleinBackend(Path('/models/test'))
        width, height, resolved = backend.validate_request({'prompt': 'plain', 'seed': 9})
        pipe = _FakePipe()
        embeds = SimpleNamespace(to=lambda device: 'cuda-embeds')
        prepared = (None, embeds, 9, width, height, resolved, {'load_cpu': 0.1, 'encode_cpu': 0.2})
        result, fake_cuda = self._run_generate(backend, pipe, prepared)
        self.assertEqual((result['width'], result['height']), (1024, 1024))
        self.assertEqual(result['adapters_used'], [])
        self.assertEqual(pipe.events, [('infer', 1024, 1024)])
        fake_cuda.empty_cache.assert_called_once()

    def test_generate_unloads_lora_in_finally_on_error_and_exits_if_unload_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_adapter(root, 'style-a')
            backend = Flux2KleinBackend(Path('/models/test'), adapters_dir=root)
            width, height, resolved = backend.validate_request({
                'prompt': 'study',
                'seed': 5,
                'adapters': [{'id': 'style-a', 'scale': 0.9}],
            })
            embeds = SimpleNamespace(to=lambda device: 'cuda-embeds')
            prepared = (None, embeds, 5, width, height, resolved, {'load_cpu': 0.1, 'encode_cpu': 0.2})

            # Inference cancelled/fails -> unload_lora_weights still called in finally
            pipe = _FakePipe(fail_inference=True)
            with self.assertRaises(Cancelled):
                self._run_generate(backend, pipe, prepared)
            self.assertEqual(pipe.events[-1], ('unload_lora',))
            self.assertIsNotNone(pipe.transformer.loaded_state)

            # Unload fails -> os._exit(1) called before worker can report idle
            broken_pipe = _FakePipe(fail_unload=True)
            with patch('os._exit', side_effect=SystemExit(1)) as exit_mock:
                with self.assertRaises(SystemExit):
                    self._run_generate(backend, broken_pipe, prepared)
                exit_mock.assert_called_once_with(1)


class WorkerAppTests(unittest.IsolatedAsyncioTestCase):
    async def test_capabilities_and_prepare_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_adapter(root, 'style-a')
            backend = Flux2KleinBackend(Path('/models/test'), adapters_dir=root)
            app = create_app(backend, 'secret-token', None)
            async with TestClient(TestServer(app)) as client:
                # Capabilities requires bearer auth
                unauth = await client.get('/capabilities')
                self.assertEqual(unauth.status, 401)

                auth = {'Authorization': 'Bearer secret-token'}
                caps_res = await client.get('/capabilities', headers=auth)
                self.assertEqual(caps_res.status, 200)
                caps = await caps_res.json()
                self.assertEqual(caps['backend'], 'flux2_klein')
                self.assertEqual([a['id'] for a in caps['adapters']], ['style-a'])

                # Invalid adapter rejected synchronously with 400
                bad_res = await client.put('/prepare/' + 'a' * 32, headers=auth, json={
                    'prompt': 'hello',
                    'seed': 1,
                    'adapters': [{'id': 'nonexistent', 'scale': 1.0}],
                })
                self.assertEqual(bad_res.status, 400)
                bad_body = await bad_res.json()
                self.assertEqual(bad_body['error']['code'], 'invalid_image_adapter')


class _NullContext:
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False
