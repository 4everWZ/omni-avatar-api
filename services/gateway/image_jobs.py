"""Caller-owned image jobs and the workstation GPU switch."""
import asyncio
import base64
import binascii
from collections import deque
import json
import logging
import math
import os
from pathlib import Path
import secrets
from time import monotonic, time

from aiohttp import ClientError, ClientSession, ClientTimeout, web

TERMINAL = {'completed', 'failed', 'cancelled'}
IO_ERRORS = (ClientError, TimeoutError, OSError, ValueError, KeyError, TypeError)
MAX_QUEUE = 8
MAX_RECORDS = 256
RETENTION = 24 * 3600
QUEUE_TIMEOUT = 1200
DEFAULT_SUPPORTED_SIZES = ('1024x1024', '1344x768', '768x1344', '896x1152', '1152x896')
MAX_ADAPTERS = 2
MAX_ADAPTER_SCALE = 1.5
CAPABILITIES_TIMEOUT = 5.0


class Cancelled(Exception):
    pass


class ImageQueue:
    def __init__(self, root, worker_url, worker_token, timeout):
        self.root = Path(root)
        self.worker_url, self.worker_token = worker_url, worker_token
        self.timeout = timeout
        self.jobs, self.cancelled = {}, {}
        self.queue = deque()
        self.changed = asyncio.Event()
        self.active = None
        self.stopping = False

    @staticmethod
    def atomic(path, data):
        temporary = path.with_suffix('.new')
        temporary.write_bytes(data)
        temporary.replace(path)

    def save(self, job, **fields):
        job.update(fields)
        self.atomic(self.root / (job['id'] + '.json'), json.dumps(job).encode())

    def prune(self):
        for identifier, job in tuple(self.jobs.items()):
            if job['state'] in TERMINAL and time() - job['finished_at'] >= RETENTION:
                (self.root / (identifier + '.json')).unlink(missing_ok=True)
                (self.root / (identifier + '.png')).unlink(missing_ok=True)
                del self.jobs[identifier]

    @staticmethod
    def view(job):
        result = {key: value for key, value in job.items() if key != 'owner'}
        result.setdefault('width', 1024)
        result.setdefault('height', 1024)
        result.setdefault('adapters_used', [])
        if job['state'] == 'completed':
            result['result_url'] = f"/v1/images/jobs/{job['id']}/result"
        return result

    async def fetch_capabilities(self):
        return await self.worker(
            'GET',
            '/capabilities',
            timeout=ClientTimeout(total=min(CAPABILITIES_TIMEOUT, self.timeout), connect=3),
        )

    async def capabilities(self, request):
        try:
            caps = await self.fetch_capabilities()
        except IO_ERRORS:
            return web.json_response(
                {'error': {'code': 'image_worker_unavailable',
                           'message': 'Image worker capabilities are unavailable.'}},
                status=503,
            )
        if not isinstance(caps, dict):
            return web.json_response(
                {'error': {'code': 'image_worker_unavailable',
                           'message': 'Image worker returned invalid capabilities.'}},
                status=503,
            )
        return web.json_response(caps, headers={'Cache-Control': 'no-store'})

    @staticmethod
    def _error(status, code, message):
        return web.json_response({'error': {'code': code, 'message': message}}, status=status)

    async def submit(self, request):
        try:
            body = await request.json()
            if not isinstance(body, dict):
                raise ValueError()
            prompt = body['prompt']
            seed = body.get('seed', secrets.randbits(32))
            reference = body.get('reference_image_base64')
            if (not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 4096
                    or type(seed) is not int or not 0 <= seed < 2 ** 32):
                raise ValueError()
            if reference is not None and (not isinstance(reference, str) or not reference
                    or len(reference) > 5592408 or len(base64.b64decode(reference, validate=True)) > 4194304):
                raise ValueError()
            raw_width = body.get('width')
            raw_height = body.get('height')
            if raw_width is None and raw_height is None:
                width, height = 1024, 1024
            elif raw_width is None or raw_height is None or type(raw_width) is not int or type(raw_height) is not int:
                raise ValueError()
            else:
                width, height = raw_width, raw_height
        except (TypeError, KeyError, ValueError, binascii.Error):
            return self._error(400, 'invalid_image_request', 'Invalid image generation request.')

        raw_adapters = body.get('adapters')
        if raw_adapters is None:
            raw_adapters = []
        if not isinstance(raw_adapters, list):
            return self._error(400, 'invalid_image_adapter', 'adapters must be a list.')
        if len(raw_adapters) > MAX_ADAPTERS:
            return self._error(400, 'invalid_image_adapter', f'At most {MAX_ADAPTERS} adapters are supported.')

        seen_ids = set()
        parsed_adapters = []
        for item in raw_adapters:
            if not isinstance(item, dict):
                return self._error(400, 'invalid_image_adapter', 'Each adapter entry must be an object.')
            adapter_id = item.get('id')
            if not isinstance(adapter_id, str) or not adapter_id.strip():
                return self._error(400, 'invalid_image_adapter', 'Adapter id must be a non-empty string.')
            if adapter_id in seen_ids:
                return self._error(400, 'invalid_image_adapter', f'Duplicate adapter {adapter_id!r}.')
            seen_ids.add(adapter_id)
            raw_scale = item.get('scale')
            if raw_scale is not None:
                if not isinstance(raw_scale, (int, float)) or type(raw_scale) is bool:
                    return self._error(400, 'invalid_image_adapter', f'Invalid scale for adapter {adapter_id!r}.')
                scale = float(raw_scale)
                if not math.isfinite(scale) or not (0.0 < scale <= MAX_ADAPTER_SCALE):
                    return self._error(
                        400,
                        'invalid_image_adapter',
                        f'Adapter scale must be in (0.0, {MAX_ADAPTER_SCALE}].',
                    )
            else:
                scale = None
            parsed_adapters.append((adapter_id, scale))

        caps = None
        normalized_adapters = []
        if parsed_adapters:
            try:
                caps = await self.fetch_capabilities()
            except IO_ERRORS:
                return self._error(503, 'image_worker_unavailable', 'Image worker capabilities are unavailable.')
            if not isinstance(caps, dict):
                return self._error(503, 'image_worker_unavailable', 'Image worker returned invalid capabilities.')
            cap_max = caps.get('max_adapters', MAX_ADAPTERS)
            if isinstance(cap_max, int) and len(parsed_adapters) > cap_max:
                return self._error(400, 'invalid_image_adapter', f'At most {cap_max} adapters are supported.')
            raw_cap_adapters = caps.get('adapters')
            if not isinstance(raw_cap_adapters, list):
                raw_cap_adapters = []
            adapter_map = {
                entry['id']: entry
                for entry in raw_cap_adapters
                if isinstance(entry, dict) and isinstance(entry.get('id'), str)
            }
            for adapter_id, scale in parsed_adapters:
                entry = adapter_map.get(adapter_id)
                if entry is None:
                    return self._error(400, 'invalid_image_adapter', f'Unknown adapter {adapter_id!r}.')
                if not entry.get('compatible', True):
                    return self._error(
                        400,
                        'incompatible_image_adapter',
                        f'Adapter {adapter_id!r} is incompatible with the active image backend.',
                    )
                if reference is not None and not entry.get('supports_reference_image', True):
                    return self._error(
                        400,
                        'incompatible_image_adapter',
                        f'Adapter {adapter_id!r} does not support reference images.',
                    )
                resolved_scale = scale if scale is not None else float(entry.get('default_scale', 1.0))
                if not math.isfinite(resolved_scale) or not (0.0 < resolved_scale <= MAX_ADAPTER_SCALE):
                    return self._error(
                        400,
                        'invalid_image_adapter',
                        f'Adapter scale must be in (0.0, {MAX_ADAPTER_SCALE}].',
                    )
                normalized_adapters.append({'id': adapter_id, 'scale': resolved_scale})

        size_key = f'{width}x{height}'
        if caps is not None and isinstance(caps.get('supported_sizes'), list):
            allowed_sizes = set(caps['supported_sizes'])
        elif size_key not in DEFAULT_SUPPORTED_SIZES:
            try:
                probed = await self.fetch_capabilities()
            except IO_ERRORS:
                probed = None
            if isinstance(probed, dict) and isinstance(probed.get('supported_sizes'), list):
                allowed_sizes = set(probed['supported_sizes'])
            else:
                allowed_sizes = set(DEFAULT_SUPPORTED_SIZES)
        else:
            allowed_sizes = set(DEFAULT_SUPPORTED_SIZES)
        if size_key not in allowed_sizes:
            return self._error(400, 'invalid_image_request', f'Unsupported image size {size_key}.')

        self.prune()
        if len(self.queue) >= MAX_QUEUE or len(self.jobs) >= MAX_RECORDS:
            return web.json_response({'error': {'code': 'image_queue_full'}}, status=429,
                                     headers={'Retry-After': '1'})
        identifier = secrets.token_hex(16)
        job = {
            'id': identifier,
            'owner': request['owner'],
            'state': 'queued',
            'seed': seed,
            'width': width,
            'height': height,
            'adapters_used': [],
            'created_at': time(),
        }
        self.save(job)
        self.jobs[identifier] = job
        self.cancelled[identifier] = asyncio.Event()
        self.queue.append((job, {
            'prompt': prompt,
            'seed': seed,
            'reference_image_base64': reference,
            'width': width,
            'height': height,
            'adapters': normalized_adapters,
        }))
        self.changed.set()
        return web.json_response(self.view(job), status=202, headers={'Location': f'/v1/images/jobs/{identifier}'})

    async def detail(self, request):
        self.prune()
        job = self.jobs.get(request.match_info['id'])
        if job is None or job['owner'] != request['owner']:
            raise web.HTTPNotFound()
        identifier = job['id']
        if request.method == 'POST' and job['state'] not in TERMINAL:
            self.cancelled[identifier].set()
            if any(item[0] is job for item in self.queue):
                self.queue = deque(item for item in self.queue if item[0] is not job)
                self.save(job, state='cancelled', finished_at=time())
                del self.cancelled[identifier]
            else:
                self.save(job, state='cancelling')
        if request.path.endswith('/result'):
            if job['state'] != 'completed':
                raise web.HTTPConflict()
            return web.FileResponse(self.root / (identifier + '.png'), headers={'Cache-Control': 'private, no-store'})
        return web.json_response(self.view(job), headers={'Cache-Control': 'no-store'})

    async def worker(self, method, path, **options):
        async with self.http.request(method, self.worker_url + path,
                headers={'Authorization': 'Bearer ' + self.worker_token},
                allow_redirects=False, **options) as response:
            response.raise_for_status()
            return await response.json()

    async def await_worker(self, path, cancel, *, success):
        async with asyncio.timeout(self.timeout):
            while True:
                if cancel.is_set():
                    await self.worker('POST', path + '/cancel')
                job = await self.worker('GET', path)
                if job['state'] in TERMINAL or job['state'] == success:
                    if cancel.is_set() or job['state'] == 'cancelled':
                        raise Cancelled()
                    return job
                await asyncio.sleep(.25)

    async def recover(self):
        pass

    async def after_job(self):
        pass

    def initializing(self):
        pass

    async def process(self):
        while not self.stopping:
            while self.queue and time() - self.queue[0][0]['created_at'] >= QUEUE_TIMEOUT:
                job, _ = self.queue.popleft()
                self.save(job, state='failed', error='image_queue_timeout', finished_at=time())
                self.cancelled.pop(job['id'], None)
            await self.recover()
            if self.stopping:
                break
            if not self.queue:
                self.changed.clear()
                await self.changed.wait()
                continue
            self.active, payload = self.queue.popleft()
            await self.run_job(self.active, payload)
            self.active = None
            await self.after_job()

    async def lifecycle(self, app):
        self.root.mkdir(parents=True, exist_ok=True)
        for path in self.root.glob('*.json'):
            job = json.loads(path.read_text())
            if job['state'] not in TERMINAL:
                self.save(job, state='failed', error='image_coordinator_restarted', finished_at=time())
                path.with_suffix('.png').unlink(missing_ok=True)
            self.jobs[job['id']] = job
        self.prune()
        self.initializing()
        async with ClientSession(timeout=ClientTimeout(total=15, connect=3), trust_env=False) as session:
            self.http = session
            task = asyncio.create_task(self.process())
            try:
                yield
            finally:
                self.stopping = True
                self.changed.set()
                if self.active:
                    if cancel := self.cancelled.get(self.active['id']):
                        cancel.set()
                    try:
                        await asyncio.wait_for(asyncio.shield(task), 10)
                    except TimeoutError:
                        pass
                task.cancel()
                await asyncio.gather(task, return_exceptions=True)


class ImageJobs(ImageQueue):
    def __init__(self, text, root, switch_root, worker_url, worker_token, llm_token, minimum_mib,
                 kv_bytes=0, sleep_strategy='auto'):
        super().__init__(root, worker_url, worker_token, text.config.request_timeout)
        if sleep_strategy not in ('auto', 'kv_first', 'offload'):
            raise ValueError('Unknown LLM sleep strategy')
        self.text = text
        self.marker = Path(switch_root) / 'image-active'
        self.llm_token = llm_token
        self.minimum_free = minimum_mib * 1024 ** 2
        self.kv_bytes = kv_bytes
        self.sleep_strategy = sleep_strategy

    @classmethod
    def from_env(cls, text):
        minimum_mib = int(os.environ.get('OMNI_IMAGE_MIN_FREE_MIB', '13312'))
        raw_kv = os.environ.get('LLM_KV_CACHE_BYTES', '').strip()
        kv_bytes = int(raw_kv) if raw_kv else 0
        if minimum_mib <= 0 or kv_bytes < 0:
            raise ValueError('Image GPU memory threshold must be positive and LLM KV allocation non-negative')
        sleep_strategy = os.environ.get('OMNI_IMAGE_LLM_SLEEP_STRATEGY', 'auto').strip() or 'auto'
        if sleep_strategy not in ('auto', 'kv_first', 'offload'):
            raise ValueError('OMNI_IMAGE_LLM_SLEEP_STRATEGY must be auto, kv_first, or offload')
        return cls(text, os.environ['OMNI_IMAGE_DATA'], os.environ['OMNI_GPU_SWITCH_ROOT'],
                   os.environ['OMNI_IMAGE_WORKER_URL'], os.environ['OMNI_IMAGE_INTERNAL_TOKEN'],
                   os.environ['LLM_GPU_CONTROL_TOKEN'], minimum_mib, kv_bytes, sleep_strategy=sleep_strategy)

    async def llm(self, action):
        async with self.http.post(self.text.config.engine_url + '/internal/gpu-control/' + action,
                headers={'X-GPU-Control': self.llm_token}, allow_redirects=False,
                timeout=ClientTimeout(total=self.text.config.request_timeout, connect=3)) as response:
            response.raise_for_status()
            return (await response.json())['phase']

    async def restore(self):
        if self.marker.exists():
            # Invalidate delayed dispatches before querying the worker.
            self.atomic(self.marker, b'blocked')
            async with asyncio.timeout(self.text.config.request_timeout):
                while (state := await self.worker('GET', '/state'))['busy']:
                    await self.worker('POST', f"/render/{state['id']}/cancel")
                    await asyncio.sleep(.25)
        if await self.llm('wake') != 'awake':
            raise ValueError('LLM did not restore its GPU allocation')
        self.marker.unlink(missing_ok=True)
        self.text.admission.pause(None)

    async def wait_until_drained(self, cancel):
        drain = asyncio.create_task(self.text.admission.drain())
        stop = asyncio.create_task(cancel.wait())
        try:
            async with asyncio.timeout(self.text.config.request_timeout):
                await asyncio.wait((drain, stop), return_when=asyncio.FIRST_COMPLETED)
            if cancel.is_set():
                raise Cancelled()
        finally:
            drain.cancel()
            stop.cancel()
            await asyncio.gather(drain, stop, return_exceptions=True)

    async def run_job(self, job, payload):
        identifier = job['id']
        cancel = self.cancelled[identifier]
        timing = {}
        owned = False
        result = {}
        preparing = False
        path = '/render/' + identifier
        try:
            if time() - job['created_at'] >= QUEUE_TIMEOUT:
                result.update(state='failed', error='image_queue_timeout')
                return
            if cancel.is_set():
                raise Cancelled()
            started = monotonic()
            preparing = True
            await self.worker('PUT', '/prepare/' + identifier, json=payload)
            response = await self.await_worker(path, cancel, success='prepared')
            timing['prepare'] = monotonic() - started
            if response['state'] != 'prepared':
                result.update(state='failed', error=response.get('error', 'image_prepare_failed'))
                return
            self.text.admission.pause('image_gpu_switch')
            started = monotonic()
            await self.wait_until_drained(cancel)
            timing['drain_llm'] = monotonic() - started
            # Fence delayed worker dispatches and record the lease before releasing LLM memory.
            self.atomic(self.marker, b'blocked')
            owned = True
            timing['queue'] = max(0, time() - job['created_at'] - timing['drain_llm'] - timing['prepare'])
            self.save(job, state='running')
            started = monotonic()
            if self.sleep_strategy == 'offload':
                await self.llm('offload')
                strategy = 'weights_and_kv'
            else:
                free_before = (await self.worker('GET', '/state'))['free_bytes']
                check_kv_first = not self.kv_bytes or free_before + self.kv_bytes >= self.minimum_free
                if check_kv_first:
                    await self.llm('release_kv')
                if (not check_kv_first or (not cancel.is_set() and
                        (await self.worker('GET', '/state'))['free_bytes'] < self.minimum_free)):
                    await self.llm('offload')
                    strategy = 'weights_and_kv'
                else:
                    strategy = 'kv_only'
            timing['release_llm'] = monotonic() - started
            result['gpu_release'] = strategy
            if cancel.is_set():
                raise Cancelled()
            if (await self.worker('GET', '/state'))['free_bytes'] < self.minimum_free:
                result.update(state='failed', error='insufficient_gpu_memory')
                return
            self.atomic(self.marker, identifier.encode('ascii'))
            await self.worker('PUT', path)
            rendered = await self.await_worker(path, cancel, success='completed')
            if rendered['state'] == 'completed':
                output = rendered['output']
                self.atomic(self.root / (identifier + '.png'), base64.b64decode(output['png'], validate=True))
                timing.update(output['timing'])
                result['worker_peak_reserved_bytes'] = output['worker_peak_reserved_bytes']
                result['width'] = output.get('width', job.get('width', 1024))
                result['height'] = output.get('height', job.get('height', 1024))
                result['adapters_used'] = output.get('adapters_used', payload.get('adapters', []))
            result.update(state=rendered['state'])
            if 'error' in rendered:
                result['error'] = rendered['error']
        except Cancelled:
            result.update(state='cancelled')
        except IO_ERRORS:
            logging.exception('Image job %s failed', identifier)
            result.update(state='failed', error='image_worker_or_switch_failed')
        finally:
            if preparing and (not result or result.get('state') != 'completed'):
                try:
                    await self.worker('POST', path + '/cancel')
                except IO_ERRORS:
                    logging.warning('Could not signal cancellation to image worker for %s', identifier)
            if owned:
                started = monotonic()
                try:
                    await self.restore()
                except IO_ERRORS:
                    logging.exception('GPU recovery failed after image job %s', identifier)
                    self.text.admission.pause('image_gpu_recovery_failed')
                    result.update(state='failed', error='llm_restore_failed')
                timing['restore_llm'] = monotonic() - started
            elif self.text.admission.paused == 'image_gpu_switch':
                self.text.admission.pause(None)
            if result:
                if cancel.is_set() and not self.text.admission.paused:
                    result.update(state='cancelled')
                    result.pop('error', None)
                if result.get('state') != 'completed':
                    (self.root / (identifier + '.png')).unlink(missing_ok=True)
                finished = time()
                timing['total'] = finished - job['created_at']
                self.save(job, **result, timing=timing, finished_at=finished)
            self.cancelled.pop(identifier, None)

    def initializing(self):
        self.text.admission.pause('image_gpu_initializing')

    async def recover(self):
        while self.text.admission.paused and not self.stopping:
            try:
                await self.restore()
            except IO_ERRORS:
                self.text.admission.pause('image_gpu_recovery_failed')
                await asyncio.sleep(2)

    async def after_job(self):
        # Resume the current head before another image can close admission.
        head = self.text.admission.waiters[0] if self.text.admission.waiters else None
        while head is not None and head in self.text.admission.waiters:
            await self.text.admission.changed.wait()


class DedicatedImageJobs(ImageQueue):
    @classmethod
    def from_env(cls, text=None):
        return cls(os.environ['OMNI_IMAGE_DATA'], os.environ['OMNI_IMAGE_WORKER_URL'],
                   os.environ['OMNI_IMAGE_INTERNAL_TOKEN'], float(os.environ.get('OMNI_REQUEST_TIMEOUT', 1200)))

    async def run_job(self, job, payload):
        identifier = job['id']
        path = '/render/' + identifier
        cancel = self.cancelled[identifier]
        result = {'state': 'failed', 'error': 'image_worker_unavailable'}
        try:
            self.save(job, state='running')
            await self.worker('PUT', '/prepare/' + identifier, json=payload)
            prepared = await self.await_worker(path, cancel, success='prepared')
            if prepared['state'] != 'prepared':
                result['error'] = prepared.get('error', 'image_prepare_failed')
                return
            await self.worker('PUT', path)
            rendered = await self.await_worker(path, cancel, success='completed')
            if rendered['state'] == 'completed':
                output = rendered['output']
                self.atomic(self.root / (identifier + '.png'), base64.b64decode(output['png'], validate=True))
                result = {
                    'state': 'completed',
                    'timing': output['timing'],
                    'worker_peak_reserved_bytes': output['worker_peak_reserved_bytes'],
                    'width': output.get('width', job.get('width', 1024)),
                    'height': output.get('height', job.get('height', 1024)),
                    'adapters_used': output.get('adapters_used', payload.get('adapters', [])),
                }
            else:
                result['error'] = rendered.get('error', 'image_inference_failed')
        except Cancelled:
            result = {'state': 'cancelled'}
        except IO_ERRORS:
            logging.exception('Dedicated image worker failed for %s', identifier)
            try:
                await self.worker('POST', path + '/cancel')
            except IO_ERRORS:
                pass
        finally:
            self.save(job, **result, finished_at=time())
            self.cancelled.pop(identifier, None)
