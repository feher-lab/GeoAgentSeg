"""Run the full agent pipeline with local open-weight vision-language models (Ollama).

    python -m sinus_vlm.baselines.local_vlm --n 5        # pilot on 5 random cases
    python -m sinus_vlm.baselines.local_vlm --all        # every case

    python -m sinus_vlm.baselines.local_vlm --models-dir D:\\ollama_models --setup-only

With ``--models-dir`` every model is stored in that folder: the Ollama server is (re)started
with ``OLLAMA_MODELS`` set to it, the setting is also saved for the user (Windows ``setx``) so
the Ollama app keeps using it, and after each download the model is checked to be there.

For every model in the list:
1. the model is downloaded if it is missing (``ollama pull``), after a free-space check;
2. it must report the "vision" capability - a text-only model is refused, because the
   pipeline shows the model CT images;
3. a copy with a larger context window is created (``<name>-sinus``, num_ctx 32768) -
   Ollama's default context would silently cut off the images; models with a thinking
   mode get it switched off (``reasoning_effort: none``), the same for every local model;
4. a test call with four 1344-px images must come back with text (catches HTTP 400s,
   empty answers and context overflow before hours of benchmark);
5. a model JSON is written to ``config/local_vlm/`` and the normal benchmark runs on it.

Results go to ``benchmarks/full_local_vlm`` and resume like every benchmark: start the same
command again and finished cases are not repeated. Nothing leaves this computer.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SERVER = 'http://127.0.0.1:11434'
CONTEXT = 32768          # 4 CT views at 1344 px are ~7k tokens for Qwen; room for the answer
# Local protocol, written next to the results. 2: thinking switched off for every model that has
# it (reasoning_effort "none"), 32k context, a test call before a model is used. Results of an
# older protocol are moved aside, not mixed in.
PROTOCOL = 2
PROTOCOL_NOTE = ('thinking off for models with a thinking mode (reasoning_effort "none"); num_ctx 32768; '
                 'each model must answer a 4-image test call first')
# (Ollama tag, approx. GPU memory in GB with a 16k context, approx. download in GB, family)
# Vision-capable open-weight models of the Ollama library (checked 2026-11-17), in run order.
# Left out: models above ~70 GB (llama4, qwen3-vl:235b, qwen2.5vl:72b, qwen3.5:122b,
# llama3.2-vision:90b) and OCR-only models (deepseek-ocr, glm-ocr).
MODELS = (
    # Qwen: three generations, several sizes
    ('qwen3.5:9b', 10, 7, 'Qwen3.5'),
    ('qwen3.5:35b', 26, 22, 'Qwen3.5 MoE (same weights as the qwen3.5-35b API run)'),
    ('qwen3-vl:8b', 9, 6, 'Qwen3-VL'),
    ('qwen3.6:27b', 22, 19, 'Qwen3.6'),
    ('qwen3.6:35b', 26, 23, 'Qwen3.6 MoE'),
    ('qwen3.5:4b', 7, 4, 'Qwen3.5'),
    ('qwen3.5:27b', 20, 17, 'Qwen3.5'),
    ('qwen3-vl:4b', 6, 3.3, 'Qwen3-VL'),
    ('qwen3-vl:30b', 23, 19, 'Qwen3-VL MoE'),
    ('qwen3-vl:32b', 25, 21, 'Qwen3-VL'),
    ('qwen2.5vl:7b', 9, 6, 'Qwen2.5-VL'),
    ('qwen2.5vl:32b', 25, 21, 'Qwen2.5-VL'),
    # Google: Gemma 4 and 3, and the medical MedGemma
    ('gemma4:e4b', 12, 9.5, 'Gemma 4'),
    ('gemma4:31b', 24, 20, 'Gemma 4'),
    ('gemma4:26b', 22, 19, 'Gemma 4 MoE'),
    ('gemma3:12b', 11, 8.2, 'Gemma 3'),
    ('gemma3:27b', 21, 17, 'Gemma 3'),
    ('medgemma:4b', 6, 3.3, 'MedGemma (medical)'),
    ('medgemma:27b', 21, 17, 'MedGemma (medical)'),
    ('medgemma1.5:4b', 6, 3.3, 'MedGemma 1.5 (medical, 3D CT/MRI training)'),
    # Mistral
    ('mistral-small3.2:24b', 19, 15, 'Mistral Small 3.2'),
    ('ministral-3:8b', 9, 6, 'Ministral 3'),
    ('ministral-3:14b', 12, 9.1, 'Ministral 3'),
    # other vendors
    ('nemotron3:33b', 31, 28, 'NVIDIA Nemotron 3 Nano Omni'),
    ('llama3.2-vision:11b', 11, 7.8, 'Llama 3.2 Vision (Ollama: one image per message)'),
    ('minicpm-v:8b', 8, 5.5, 'MiniCPM-V'),
    ('granite3.2-vision:2b', 5, 2.4, 'IBM Granite Vision'),
    ('llava:7b', 7, 4.7, 'LLaVA 1.6 (2024 reference point)'),
)
# the core set: one small and one large model per main family, plus the medical models
CORE = ('qwen3.5:9b', 'qwen3.5:35b', 'qwen3-vl:8b', 'gemma4:e4b', 'gemma4:31b', 'medgemma:4b', 'medgemma:27b',
        'mistral-small3.2:24b')
SPACE_RESERVE_GB = 5
BUSY_GPU_GB = 3          # more GPU memory in use than this before the run: another job is running


class OllamaError(RuntimeError):
    pass


class WrongFolder(OllamaError):
    """The server stores models outside the chosen folder: stop everything."""


def _call(path, body=None, *, server=SERVER, timeout=30):
    data = None if body is None else json.dumps(body).encode()
    request = urllib.request.Request(server + path, data=data, headers={'Content-Type': 'application/json'},
                                     method='GET' if body is None else 'POST')
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode() or '{}')
    except urllib.error.HTTPError as error:
        raise OllamaError(f'{path}: HTTP {error.code} {error.read().decode(errors="replace")[:200]}') from None
    except (urllib.error.URLError, OSError) as error:
        raise OllamaError(f'Ollama is not reachable at {server} ({error}).') from None


def server_version(server=SERVER):
    return _call('/api/version', server=server).get('version')


def stop_ollama(progress=print):
    """Stop a running Ollama (app + server), so it can be started again with another model folder."""
    if os.name != 'nt':
        raise OllamaError('Ollama is already running: stop it, then run this again (it is started with the model folder).')
    progress('stopping the running Ollama, to start it again with the model folder ...')
    for image in ('ollama app.exe', 'ollama.exe'):
        subprocess.run(['taskkill', '/f', '/im', image], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    import time
    time.sleep(3)


def remember_models_dir(models_dir, progress=print):
    """Keep the folder for the Ollama app too (Windows user environment), so it does not use C: later."""
    if os.name != 'nt' or os.environ.get('OLLAMA_MODELS', '').rstrip('\\/').lower() == str(models_dir).rstrip('\\/').lower():
        return
    if subprocess.run(['setx', 'OLLAMA_MODELS', str(models_dir)], stdout=subprocess.DEVNULL).returncode == 0:
        progress(f'OLLAMA_MODELS={models_dir} saved for your user (the Ollama app will use it from now on)')


def ensure_server(server=SERVER, progress=print, models_dir=None):
    """A running Ollama server; with ``models_dir`` one that stores its models there."""
    import time
    exe = shutil.which('ollama')
    try:
        version = server_version(server)
        if models_dir is None:
            return version
        have = installed(server)
        if have and all(stored_in(models_dir, t) for t in have):
            return version                      # already serving from that folder
        if not exe:
            raise OllamaError('The ollama program is not on PATH, so the server cannot be restarted with the model folder.')
        stop_ollama(progress)
    except OllamaError:
        if not exe:
            raise
    env = dict(os.environ)
    if models_dir is not None:
        Path(models_dir).mkdir(parents=True, exist_ok=True)
        env['OLLAMA_MODELS'] = str(models_dir)
        remember_models_dir(models_dir, progress)
    progress('starting the Ollama server' + (f' (models in {models_dir})' if models_dir else '') + ' ...')
    flags = getattr(subprocess, 'CREATE_NO_WINDOW', 0) | getattr(subprocess, 'CREATE_NEW_PROCESS_GROUP', 0)
    subprocess.Popen([exe, 'serve'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, creationflags=flags, env=env)
    for _ in range(30):
        time.sleep(1)
        try:
            return server_version(server)
        except OllamaError:
            pass
    raise OllamaError(f'Ollama did not start at {server}.')


def manifest_path(models_dir, tag):
    """Where Ollama keeps the manifest of a library model inside its model folder."""
    name, _, size = tag.partition(':')
    parts = name.split('/')
    if len(parts) == 1:
        parts = ['registry.ollama.ai', 'library'] + parts
    elif len(parts) == 2 or '.' not in parts[0]:
        parts = ['registry.ollama.ai'] + parts
    return Path(models_dir, 'manifests', *parts, size or 'latest')


def stored_in(models_dir, tag):
    """Is the model's manifest in this folder? Ollama 0.40+ keeps a second layout,
    ``manifests-v2/ollama.com/...``, and writes models made with /api/create only there."""
    root = Path(models_dir)
    host, *rest = manifest_path(models_dir, tag).relative_to(root / 'manifests').parts
    hosts = (host, 'ollama.com') if host == 'registry.ollama.ai' else (host,)
    return any((root / layout / h).joinpath(*rest).exists() for layout in ('manifests', 'manifests-v2') for h in hosts)


def free_gb(folder):
    folder = Path(folder)
    while not folder.exists() and folder != folder.parent:
        folder = folder.parent
    return shutil.disk_usage(folder).free / 1024 ** 3


def ollama_loaded_gb(server=SERVER):
    """GPU memory held by models the Ollama server still keeps loaded (they are ours, not another job)."""
    try:
        return sum(m.get('size_vram', 0) for m in _call('/api/ps', server=server).get('models', [])) / 1024 ** 3
    except OllamaError:
        return 0.0


def prepare_out(out, progress=print):
    """Results of an older local protocol are moved aside (renamed), so they are never mixed in."""
    out = Path(out)
    marker = out / 'local_protocol.json'
    if out.exists() and any(out.iterdir()):
        try:
            version = json.loads(marker.read_text(encoding='utf-8')).get('protocol')
        except (OSError, ValueError):
            version = 1
        if version != PROTOCOL:
            target = out.with_name(f'{out.name}_old_protocol_v{version}')
            index = 2
            while target.exists():
                target, index = out.with_name(f'{out.name}_old_protocol_v{version}_{index}'), index + 1
            out.rename(target)
            progress(f'earlier results (protocol {version}) moved to {target.name}; this run starts fresh')
    out.mkdir(parents=True, exist_ok=True)
    marker.write_text(json.dumps(dict(protocol=PROTOCOL, note=PROTOCOL_NOTE, context=CONTEXT), indent=2), encoding='utf-8')
    return out


def gpu_used_gb():
    """GPU memory in use right now (all processes), in GB, or None."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        text = subprocess.run([exe, '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=20).stdout
        values = [float(v) for v in text.split() if v.replace('.', '', 1).isdigit()]
        return round(max(values) / 1024, 1) if values else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def installed(server=SERVER):
    return {m.get('name') for m in _call('/api/tags', server=server).get('models', [])}


def capabilities(tag, server=SERVER):
    return set(_call('/api/show', {'model': tag}, server=server).get('capabilities') or [])


def pull(tag, server=SERVER, progress=print):
    """Download with the ollama program (shows its own progress) or, without it, through the API."""
    exe = shutil.which('ollama')
    if exe:
        if subprocess.run([exe, 'pull', tag]).returncode:
            raise OllamaError(f'ollama pull {tag} failed.')
        return
    progress(f'downloading {tag} (this can take a while) ...')
    result = _call('/api/pull', {'model': tag, 'stream': False}, server=server, timeout=24 * 3600)
    if result.get('status') != 'success':
        raise OllamaError(f'pull {tag}: {result}')


def local_name(tag):
    return re.sub(r'[^a-z0-9.\-]+', '-', tag.lower()).strip('-') + '-sinus'


def make_context_copy(tag, server=SERVER, context=CONTEXT):
    """``<tag>-sinus`` = the same weights with a context window large enough for the CT views."""
    name = local_name(tag)
    _call('/api/create', {'model': name, 'from': tag, 'parameters': {'num_ctx': context}, 'stream': False},
          server=server, timeout=600)
    return name


def extra_body(caps):
    """The same switch for every local model: no thinking where the model has a thinking mode."""
    return {'reasoning_effort': 'none'} if 'thinking' in caps else None


def write_config(folder, tag, name, server=SERVER, extra=None):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f'{name}.json'
    config = dict(provider='ollama', api_format='chat-completions', base_url=server + '/v1', model=name,
                  json_mode=False, timeout=900, max_images=4, max_image_side=1344)
    if extra:
        config['extra_body'] = extra
    path.write_text(json.dumps(config, indent=2), encoding='utf-8')
    return path


def test_png(side=1344, seed=0):
    """A grey CT-like test picture (rings and noise) as base64 PNG, without any imaging library."""
    import base64
    import random as _random
    import struct
    import zlib
    rng = _random.Random(seed)
    centre = side / 2
    rows = []
    for y in range(side):
        row = bytearray([0])
        for x in range(0, side, 8):
            r = ((x - centre) ** 2 + (y - centre) ** 2) ** 0.5
            value = 40 + int(80 * (int(r / 60) % 2)) + rng.randint(0, 30) if r < side * 0.45 else 0
            row.extend([value] * 8)
        rows.append(bytes(row[:side + 1]))
    raw = zlib.compress(b''.join(rows), 6)

    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    png = b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', side, side, 8, 0, 0, 0, 0)) + \
        chunk(b'IDAT', raw) + chunk(b'IEND', b'')
    return base64.b64encode(png).decode()


def test_call(name, server=SERVER, extra=None, images=4):
    """One request shaped like the pipeline's (text + four 1344-px PNGs); returns seconds.

    Raises OllamaError with the server's own message (HTTP 400 body), or when the answer is empty.
    """
    import time
    content = [dict(type='text', text=f'You see {images} grey test images. Reply with JSON only: '
                                      '{"images": <how many images you see>, "ok": true}')]
    content += [dict(type='image_url', image_url=dict(url='data:image/png;base64,' + test_png(seed=i)))
                for i in range(images)]
    body = dict(model=name, messages=[dict(role='user', content=content)])
    body.update(extra or {})
    started = time.perf_counter()
    response = _call('/v1/chat/completions', body, server=server, timeout=900)
    seconds = time.perf_counter() - started
    choice = (response.get('choices') or [{}])[0]
    text = (choice.get('message') or {}).get('content') or ''
    if not text.strip():
        reasoning = (choice.get('message') or {}).get('reasoning') or ''
        raise OllamaError(f'empty answer to the 4-image test call (finish_reason={choice.get("finish_reason")}, '
                          f'{len(reasoning)} characters of thinking, {seconds:.0f} s)')
    return seconds


def gpu_memory_gb():
    """Largest NVIDIA GPU memory in GB, or None."""
    exe = shutil.which('nvidia-smi')
    if not exe:
        return None
    try:
        text = subprocess.run([exe, '--query-gpu=memory.total', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=20).stdout
        values = [float(v) for v in text.split() if v.replace('.', '', 1).isdigit()]
        return round(max(values) / 1024, 1) if values else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def choose(models, memory, *, every_size=False):
    """The default list, minus models that would not fit on the GPU (they would run mostly on the CPU)."""
    if every_size or memory is None:
        return list(models)
    return [m for m in models if m[1] <= memory]


def setup(models, folder, *, server=SERVER, progress=print, models_dir=None, test=True):
    """Pull, check vision, create the context copy, write the JSON. Returns (ready, refused)."""
    version = ensure_server(server, progress, models_dir)
    progress(f'Ollama {version} at {server}' + (f'; models in {models_dir}' if models_dir else ''))
    have = installed(server)
    if models_dir is not None:
        elsewhere = sorted(t for t in have if not stored_in(models_dir, t))
        if elsewhere:
            raise OllamaError(f'The Ollama server lists models that are not in {models_dir} ({", ".join(elsewhere[:3])}): '
                              'it is not using that folder. Quit Ollama (tray icon) and run this again.')
    missing = [m for m in models if m[0] not in have and m[0] + ':latest' not in have]
    if models_dir is not None and missing:
        progress(f'to download: {len(missing)} models, about {sum(m[2] for m in missing):.0f} GB; '
                 f'free in {models_dir}: {free_gb(models_dir):.0f} GB')
    ready, refused = [], []
    for tag, _, size_gb, family in models:
        try:
            if tag not in have and tag + ':latest' not in have:
                if models_dir is not None and size_gb + SPACE_RESERVE_GB > free_gb(models_dir):
                    raise OllamaError(f'not enough space in {models_dir} (needs about {size_gb:.0f} GB + '
                                      f'{SPACE_RESERVE_GB} GB reserve, {free_gb(models_dir):.0f} GB free)')
                pull(tag, server, progress)
                if models_dir is not None and not stored_in(models_dir, tag):
                    raise WrongFolder(f'{tag} was downloaded, but not into {models_dir} - stopping, so nothing more lands elsewhere.')
            caps = capabilities(tag, server)
            if 'vision' not in caps:
                refused.append((tag, 'no vision capability (' + ', '.join(sorted(caps)) + ')'))
                progress(f'{tag}: refused - it cannot read images')
                continue
            name = make_context_copy(tag, server)
            extra = extra_body(caps)
            if test:
                seconds = test_call(name, server, extra)
                progress(f'{tag}: test call answered in {seconds:.0f} s' + (' (thinking off)' if extra else ''))
            path = write_config(folder, tag, name, server, extra)
            ready.append(dict(tag=tag, family=family, name=name, config=str(path), thinking_off=bool(extra)))
            progress(f'{tag}: ready as {name}')
        except WrongFolder:
            raise
        except OllamaError as error:
            refused.append((tag, str(error)))
            progress(f'{tag}: skipped - {error}')
    return ready, refused


def main(argv=None):
    parser = argparse.ArgumentParser(description='Benchmark local vision-language models (Ollama) on the sinus pipeline.')
    parser.add_argument('--dataset', default=str(ROOT / 'NasalSeg'))
    parser.add_argument('--models', help='Comma-separated Ollama tags instead of the default list')
    parser.add_argument('--set', choices=('core', 'all'), default='all',
                        help=f'core: {len(CORE)} models (one small + one large per family); all: {len(MODELS)} models')
    parser.add_argument('--every-size', action='store_true', help='also models larger than the GPU memory (slow)')
    parser.add_argument('--n', type=int, default=5, help='random cases (pilot); ignored with --all')
    parser.add_argument('--all', action='store_true', help='every case of the dataset')
    parser.add_argument('--seed', type=int, default=20261110, help='the same seed as the other benchmarks')
    parser.add_argument('--server', default=SERVER)
    parser.add_argument('--configs', default=str(ROOT / 'config' / 'local_vlm'))
    parser.add_argument('--out', help='default: benchmarks/full_local_vlm (--all) or benchmarks/pilot_local_vlm')
    parser.add_argument('--setup-only', action='store_true', help='download and check the models, do not run')
    parser.add_argument('--models-dir', help='folder for the downloaded models, e.g. D:\\ollama_models')
    parser.add_argument('--force', action='store_true', help='run even when another job is using the GPU')
    args = parser.parse_args(argv)
    if args.models:
        known = {m[0]: m for m in MODELS}
        models = [known.get(t.strip(), (t.strip(), 0, 0, 'custom')) for t in args.models.split(',') if t.strip()]
    else:
        memory = gpu_memory_gb()
        pool = [m for m in MODELS if args.set == 'all' or m[0] in CORE]
        models = choose(pool, memory, every_size=args.every_size)
        print(f'GPU memory: {memory if memory is not None else "unknown"} GB -> models: ' + ', '.join(m[0] for m in models))
        left_out = [m[0] for m in pool if m not in models]
        if left_out:
            print('Left out (need more GPU memory; add --every-size to run them anyway, slowly): ' + ', '.join(left_out))
    from .. import oplog
    models_dir = None
    if args.models_dir:
        models_dir = Path(args.models_dir)
        if not Path(models_dir.anchor or '.').exists():
            print(f'The drive of {models_dir} does not exist.', file=sys.stderr)
            return 1
    used = gpu_used_gb()
    if used is not None:
        used = round(max(0.0, used - ollama_loaded_gb(args.server)), 1)
    if not args.setup_only and not args.force and used is not None and used > BUSY_GPU_GB:
        print(f'{used} GB of GPU memory are already in use (another training?). The models would not fit and the timing '
              'would not be comparable. Wait for it to finish, or choose "download only" now. (--force runs anyway)',
              file=sys.stderr)
        return 1
    try:
        ready, refused = setup(models, args.configs, server=args.server, models_dir=models_dir,
                               test=not args.setup_only)   # the test call uses the GPU
    except OllamaError as error:
        print(f'{error}\nOllama: https://ollama.com', file=sys.stderr)
        return 1
    # only the models of this run, also when the folder holds JSONs of earlier runs
    keep = [Path(r['config']).stem for r in ready]
    oplog.log('local_vlm_setup', ready=[r['tag'] for r in ready], refused=refused, protocol=PROTOCOL,
              models_dir=str(models_dir) if models_dir else None)
    if refused:
        print('Not used: ' + '; '.join(f'{t} ({why})' for t, why in refused))
    if not ready or args.setup_only:
        return 0 if ready else 1
    from ..benchmark import run
    out = args.out or ROOT / 'benchmarks' / ('full_local_vlm' if args.all else 'pilot_local_vlm')
    try:
        out = prepare_out(out)
    except OSError as error:
        print(f'Could not move the earlier results aside ({error}). Is another benchmark window still open?',
              file=sys.stderr)
        return 1
    try:
        run(args.dataset, args.configs, out, count=10 ** 9 if args.all else args.n, seed=args.seed, only=keep)
    except (OSError, ValueError) as error:
        print('Benchmark failed: ' + str(error), file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
