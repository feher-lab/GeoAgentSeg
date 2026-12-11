"""Script tool: the model writes a small Python script to answer a free question; it runs here.

Example: "what is the patient's name?", "how many slices does this CT have?", "mean HU
inside the left sinus?". The model gets a description of THIS computer's environment
(Python version, operating system, which packages are installed) and of the case files,
writes a script, and the script's printed output is the evidence for the answer.

Execution mechanism
- The script runs in a separate process with the same Python that runs the workstation
  (so the installed packages are exactly the ones announced to the model), isolated mode,
  UTF-8 output, its own scratch folder as working directory, and a time limit.
- Before it runs it is checked (imports must be on the allowed list; no eval/exec; no
  process, network or delete calls). While it runs, a guard blocks network sockets, child
  processes, deleting/renaming, and writing anywhere except its scratch folder.
- If it fails, the error is given back to the model once to repair the script (typical
  causes: a package that is not installed here, a wrong path, a header field that does not
  exist). Missing packages are never installed automatically.
- Nothing of this is a hard security sandbox: it is a careful guard for scripts the user
  has seen. That is why the user confirms each script before it runs (unless they turned
  the confirmation off).

Privacy: for questions about the patient's identity the printed output is shown locally and
is NOT sent back to the model.
"""
import ast
import importlib.util
import json
import os
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

TIMEOUT_SECONDS = 90
MAX_OUTPUT = 6000
MAX_CODE = 12000
OPTIONAL_PACKAGES = ('numpy', 'scipy', 'nibabel', 'skimage', 'PIL', 'pandas', 'pydicom', 'SimpleITK', 'matplotlib', 'trimesh')
STDLIB_ALLOWED = {'math', 'statistics', 'json', 'csv', 'os', 'os.path', 'pathlib', 're', 'datetime', 'collections',
                  'itertools', 'functools', 'gzip', 'struct', 'io', 'glob', 'fnmatch', 'textwrap', 'typing', 'time',
                  'dataclasses', 'decimal', 'fractions', 'operator', 'string', 'zlib', 'hashlib', 'pprint', 'warnings'}
BANNED_CALLS = {'eval', 'exec', 'compile', '__import__', 'input', 'breakpoint', 'exit', 'quit'}
# Only names that are unambiguous; common method names such as .replace/.remove/.rename
# (str, list, pandas) are left to the runtime guard, which blocks the os-level functions.
BANNED_ATTRIBUTES = {'system', 'popen', 'unlink', 'rmdir', 'removedirs', 'startfile', 'chmod', 'chown', 'rmtree',
                     'spawnl', 'spawnv', 'execv', 'execl', 'fork', 'putenv', 'symlink', 'write_text', 'write_bytes',
                     '__subclasses__', '__globals__', '__builtins__'}
IDENTITY = re.compile(r"patient'?s? (name|id|identity|birth|age|sex|gender)|\b(name|dob|birth ?date|mrn)\b of (the|this) patient|"
                      r"who is (the|this) patient|姓名|名字|出生|生日|身份证|病历号|住院号|患者是谁|病人是谁|性别|年龄", re.I)

WRITER_PROMPT = '''SCRIPT AGENT of a CT workstation.
Write ONE self-contained Python script that finds the answer to the user's question from the
case files on this computer and PRINTS it. The printed text is the only thing that is read.

Rules
- Use only the Python standard library and the packages listed as installed. Do not install anything.
- Read-only: do not delete, rename or modify any file. Files may only be written inside OUT_DIR.
- No network, no subprocess, no eval/exec, no user input. Finish well within {timeout} seconds.
- These names already exist when the script starts (do not redefine them):
    CT_PATH, MASK_PATH (may be None), CASE_DIR (folder of the CT), RESULT_DIR (may be None), OUT_DIR  -> strings
    load_ct()    -> (array in HU as numpy float32, spacing_mm (x, y, z), affine 4x4)   canonical RAS orientation
    load_mask()  -> (array uint8: 1 = patient left sinus, 2 = patient right sinus, 0 = other) or None
    read_header(path=CT_PATH) -> dict of every header / metadata field found in the file
    list_case_files() -> names of the files in CASE_DIR
- Print short, labelled lines (for example "slices: 201"). If the information does not exist in the
  files, print exactly what was looked at and that it was not found - never guess.
- Patient identity fields are usually absent from NIfTI/NRRD files; DICOM files or sidecar JSON
  files in CASE_DIR may contain them (use pydicom only if it is listed as installed).
Reply with ONLY the script in one ```python code block.

Environment of this computer (DATA):
{environment}

Case (DATA):
{case}

Question: {question}
'''
REPAIR_NOTE = '''
Your previous script failed or was rejected. Fix it and reply with ONLY the corrected script.
Previous script:
```python
{code}
```
Problem:
{problem}
'''
ANSWER_PROMPT = '''SCRIPT AGENT - final answer.
Answer the user's question in one to four sentences using ONLY the script output below.
If the output says something was not found, say so plainly - do not guess what it might be.
Speak naturally, in first person, like a colleague who just looked it up. Reply in the language of the question.
Question: {question}
Script output (DATA):
{output}
'''

GUARD = r'''
# ---- guard and helpers injected by the workstation (not written by the model) ----
import builtins as _b, os as _os, sys as _sys
CT_PATH, MASK_PATH, CASE_DIR, RESULT_DIR, OUT_DIR, _OFFSET = __PATHS__
_OUT = _os.path.realpath(OUT_DIR)
def _deny(*a, **k): raise PermissionError('not allowed in a workstation script (read-only, no network, no processes)')
_open = _b.open
def _guarded_open(file, mode='r', *a, **k):
    if any(c in str(mode) for c in 'wax+') and not _os.path.realpath(str(file)).startswith(_OUT + _os.sep):
        raise PermissionError('scripts may only write inside OUT_DIR')
    return _open(file, mode, *a, **k)
_b.open = _guarded_open
import io as _io; _io.open = _guarded_open
for _n in ('remove','unlink','rmdir','removedirs','rename','replace','renames','system','popen','startfile','chmod','kill','truncate','symlink','link'):
    if hasattr(_os, _n): setattr(_os, _n, _deny)
import socket as _s
for _n in ('connect', 'connect_ex', 'bind', 'sendto'): setattr(_s.socket, _n, _deny)
_s.create_connection = _deny; _s.getaddrinfo = _deny
import subprocess as _sp; _sp.Popen = _deny; _sp.run = _deny; _sp.call = _deny; _sp.check_output = _deny
def load_ct():
    import numpy as np, nibabel as nib
    _sys.path.insert(0, __PROJECT__)
    from sinus_vlm.ct_io import load_image
    image = nib.as_closest_canonical(load_image(CT_PATH))
    data = np.asarray(image.dataobj, dtype=np.float32) + np.float32(_OFFSET)
    return data, tuple(float(v) for v in nib.affines.voxel_sizes(image.affine)), image.affine
def load_mask():
    if not MASK_PATH: return None
    import numpy as np, nibabel as nib
    return np.asarray(nib.as_closest_canonical(nib.load(MASK_PATH)).dataobj).astype(np.uint8)
def list_case_files():
    return sorted(_os.listdir(CASE_DIR))
def read_header(path=None):
    path = path or CT_PATH; low = str(path).lower(); out = {}
    if low.endswith('.nrrd') or low.endswith('.nhdr'):
        with _open(path, 'rb') as f:
            for raw in f:
                line = raw.decode('utf-8', 'replace').rstrip('\r\n')
                if not line: break
                if ':' in line and not line.startswith('#'):
                    k, _, v = line.partition(':'); out[k.strip()] = v.lstrip('=').strip()
        return out
    if low.endswith('.nii') or low.endswith('.nii.gz'):
        import nibabel as nib
        h = nib.load(path).header
        for k in h.keys():
            v = h[k]
            try: v = v.tolist()
            except Exception: pass
            out[k] = v.decode('utf-8', 'replace').strip('\x00 ') if isinstance(v, bytes) else v
        return out
    try:
        import pydicom
        ds = pydicom.dcmread(path, stop_before_pixels=True)
        return {e.keyword or str(e.tag): str(e.value)[:200] for e in ds if e.keyword != 'PixelData'}
    except Exception as error:
        return {'error': 'unsupported file type or unreadable: ' + type(error).__name__}
# ---- end of guard; the model's script follows ----
'''


def environment():
    """What the model may rely on, measured on this computer."""
    installed = [name for name in OPTIONAL_PACKAGES if importlib.util.find_spec(name) is not None]
    return dict(python=platform.python_version(), operating_system=f'{platform.system()} {platform.release()}',
                installed_packages=installed, not_installed=[n for n in OPTIONAL_PACKAGES if n not in installed],
                standard_library='allowed: ' + ', '.join(sorted(STDLIB_ALLOWED)), time_limit_seconds=TIMEOUT_SECONDS,
                path_separator=os.sep)


def is_identity_question(text):
    return bool(IDENTITY.search(text))


def extract_code(reply):
    match = re.search(r'```(?:python|py)?\s*\n(.*?)```', str(reply), re.S)
    code = (match.group(1) if match else str(reply)).strip()
    if not code or len(code) > MAX_CODE:
        raise ValueError('The model did not return a usable script.')
    return code


def check(code, env=None):
    """Static check. Returns a list of problems (empty = acceptable)."""
    env = env or environment()
    allowed = STDLIB_ALLOWED | set(env['installed_packages']) | {'sinus_vlm'}
    problems = []
    try:
        tree = ast.parse(code)
    except SyntaxError as error:
        return [f'syntax error on line {error.lineno}: {error.msg}']
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            names = [node.module or '']
        for name in names:
            top = name.split('.')[0]
            if name not in allowed and top not in allowed:
                hint = ' (not installed on this computer)' if top in env['not_installed'] else ''
                problems.append(f'import of "{name}" is not allowed{hint}')
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BANNED_CALLS:
            problems.append(f'call to {node.func.id}() is not allowed')
        if isinstance(node, ast.Attribute) and node.attr in BANNED_ATTRIBUTES:
            problems.append(f'use of .{node.attr} is not allowed (scripts are read-only)')
    return sorted(set(problems))


def run(code, *, ct_path, mask_path=None, result_dir=None, work_dir, intensity_offset=0.0, timeout=TIMEOUT_SECONDS):
    """Execute a checked script. Returns dict(ok, output, error, seconds, script_path, timed_out)."""
    work_dir = Path(work_dir)
    out_dir = work_dir / 'out'
    out_dir.mkdir(parents=True, exist_ok=True)
    project = str(Path(__file__).resolve().parents[2])
    paths = (str(ct_path), str(mask_path) if mask_path else None, str(Path(ct_path).parent),
             str(result_dir) if result_dir else None, str(out_dir), float(intensity_offset))
    source = GUARD.replace('__PATHS__', repr(paths)).replace('__PROJECT__', repr(project)) + '\n' + code + '\n'
    script = work_dir / 'script.py'
    script.write_text(source, encoding='utf-8')
    (work_dir / 'model_script.py').write_text(code, encoding='utf-8')
    env = {k: v for k, v in os.environ.items() if 'proxy' not in k.lower() and 'key' not in k.lower() and 'token' not in k.lower()}
    env.update(PYTHONIOENCODING='utf-8', PYTHONUTF8='1', PYTHONDONTWRITEBYTECODE='1', MPLBACKEND='Agg')
    started = time.monotonic()
    try:
        done = subprocess.run([sys.executable, '-X', 'utf8', '-s', str(script)], cwd=str(out_dir), env=env,
                              stdin=subprocess.DEVNULL, capture_output=True, timeout=timeout,
                              creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        output = done.stdout.decode('utf-8', 'replace').strip()
        error = done.stderr.decode('utf-8', 'replace').strip()
        ok, timed_out = done.returncode == 0, False
    except subprocess.TimeoutExpired as late:
        output = (late.stdout or b'').decode('utf-8', 'replace').strip()
        error, ok, timed_out = f'The script did not finish within {timeout} seconds and was stopped.', False, True
    if not ok and error:
        # keep the last lines: they hold the exception; hide the injected guard's line offset
        error = '\n'.join(error.splitlines()[-12:])
    result = dict(ok=ok, output=output[:MAX_OUTPUT], error=error[:2000] if not ok else '', timed_out=timed_out,
                  seconds=round(time.monotonic() - started, 1), script_path=str(work_dir / 'model_script.py'))
    (work_dir / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
    return result


class ScriptAgent:
    """Writes, repairs and summarises; execution and confirmation are driven by the caller."""
    role = 'script'

    def __init__(self, ask):
        self.ask = ask        # ask(prompt) -> text, one text-only model call

    def write(self, question, case, previous=None, problem=None):
        env = environment()
        prompt = WRITER_PROMPT.format(timeout=TIMEOUT_SECONDS, environment=json.dumps(env, ensure_ascii=False),
                                      case=json.dumps(case, ensure_ascii=False), question=question)
        if previous:
            prompt += REPAIR_NOTE.format(code=previous, problem=problem)
        code = extract_code(self.ask(prompt))
        return code, check(code, env)

    def write_checked(self, question, case):
        """A script that passes the static check (one repair attempt), or raises ValueError."""
        code, problems = self.write(question, case)
        if problems:
            code, problems = self.write(question, case, previous=code, problem='; '.join(problems))
        if problems:
            raise ValueError('The script the model wrote was not acceptable: ' + '; '.join(problems[:4]))
        return code

    def answer(self, question, output):
        return str(self.ask(ANSWER_PROMPT.format(question=question, output=output[:MAX_OUTPUT]))).strip()
