"""Model-written scripts: environment description, static check, guarded execution, repair."""
import gzip

import nibabel as nib
import numpy as np
import pytest

from sinus_vlm.assistant import scripts


def case(tmp_path):
    data = np.full((20, 24, 12), 40, np.int16); data[5:9, 5:9, 3:7] = -1000
    header = (b'NRRD0004\ntype: int16\ndimension: 3\nspace: right-anterior-superior\nsizes: 20 24 12\n'
              b'space directions: (0.5,0,0) (0,0.5,0) (0,0,1.5)\nkinds: domain domain domain\nendian: little\n'
              b'encoding: gzip\nspace origin: (0,0,0)\npatient_name:=DOE^JANE\n\n')
    ct = tmp_path / 'data' / 'P900_img.nrrd'; ct.parent.mkdir(exist_ok=True)
    ct.write_bytes(header + gzip.compress(data.astype('<i2').tobytes(order='F')))
    mask = np.zeros((20, 24, 12), np.uint8); mask[5:9, 5:9, 3:7] = 1
    image = nib.Nifti1Image(mask, np.diag([0.5, 0.5, 1.5, 1])); image.header.set_xyzt_units('mm')
    mask_path = tmp_path / 'mask.nii.gz'; nib.save(image, mask_path)
    return ct, mask_path


def go(tmp_path, code, **kwargs):
    ct, mask = case(tmp_path)
    return scripts.run(code, ct_path=ct, mask_path=mask, work_dir=tmp_path / 'work', **kwargs)


def test_environment_tells_the_model_what_is_installed_here():
    env = scripts.environment()
    assert 'numpy' in env['installed_packages'] and 'nibabel' in env['installed_packages']
    assert set(env['installed_packages']).isdisjoint(env['not_installed']) and env['python'].count('.') == 2


def test_script_reads_the_header_and_the_volume_with_the_provided_helpers(tmp_path):
    result = go(tmp_path, "h = read_header()\nprint('name:', h.get('patient_name'))\n"
                          "ct, spacing, _ = load_ct()\nm = load_mask()\n"
                          "print('shape:', ct.shape, 'spacing:', spacing)\nprint('mean HU in left sinus:', float(ct[m == 1].mean()))\n"
                          "print('files:', list_case_files())")
    assert result['ok'], result['error']
    assert 'name: DOE^JANE' in result['output'] and 'mean HU in left sinus: -1000.0' in result['output']
    assert "files: ['P900_img.nrrd']" in result['output'] and '(0.5, 0.5, 1.5)' in result['output']


def test_static_check_rejects_dangerous_or_unavailable_code_but_not_ordinary_python():
    assert scripts.check("import numpy as np\ns = 'a-b'.replace('-', '_')\nitems = [1, 2]; items.remove(1)\nprint(s, items)") == []
    problems = ' '.join(scripts.check("import subprocess, requests\nimport os\nos.system('dir')\neval('1')\n"
                                      "from pathlib import Path\nPath('x').unlink()"))
    for word in ('subprocess', 'requests', '.system', 'eval()', '.unlink'):
        assert word in problems
    env = dict(scripts.environment(), installed_packages=['numpy'], not_installed=['pydicom'])
    assert 'not installed on this computer' in scripts.check('import pydicom', env)[0]
    assert scripts.check('def broken(:')[0].startswith('syntax error')


def test_runtime_guard_blocks_writes_outside_the_scratch_folder_network_and_deletion(tmp_path):
    ct, _ = case(tmp_path)
    code = ("import os, socket\nresults = []\n"
            "for name, action in (('write', lambda: open(CT_PATH, 'wb')), ('delete', lambda: os.remove(CT_PATH)),\n"
            "                     ('network', lambda: socket.socket().connect(('127.0.0.1', 9))), ('rename', lambda: os.rename(CT_PATH, CT_PATH + 'x'))):\n"
            "    try:\n        action(); results.append(name + ' ALLOWED')\n    except PermissionError:\n        results.append(name + ' blocked')\n"
            "open(os.path.join(OUT_DIR, 'note.txt'), 'w').write('ok')\nprint(results, os.path.exists(os.path.join(OUT_DIR, 'note.txt')))")
    before = ct.read_bytes()
    result = scripts.run(code, ct_path=ct, work_dir=tmp_path / 'work')
    assert result['ok'], result['error']
    assert "['write blocked', 'delete blocked', 'network blocked', 'rename blocked'] True" in result['output']
    assert ct.read_bytes() == before


def test_errors_and_timeouts_are_reported_not_raised(tmp_path):
    failed = go(tmp_path, "import numpy as np\nprint('before')\nraise KeyError('PatientName')")
    assert not failed['ok'] and 'KeyError' in failed['error'] and failed['output'] == 'before'
    slow = go(tmp_path, 'while True:\n    pass', timeout=2)
    assert not slow['ok'] and slow['timed_out'] and 'stopped' in slow['error']


def test_agent_repairs_a_rejected_script_once_and_gives_up_cleanly():
    replies = iter(["```python\nimport requests\nprint(1)\n```", "```python\nprint(read_header().get('patient_name'))\n```"])
    prompts = []
    def ask(prompt):
        prompts.append(prompt); return next(replies)
    agent = scripts.ScriptAgent(ask)
    code = agent.write_checked("what is the patient's name?", dict(ct='P900_img.nrrd'))
    assert code.startswith('print(read_header()') and 'installed_packages' in prompts[0]
    assert 'import of "requests" is not allowed' in prompts[1]
    with pytest.raises(ValueError, match='not acceptable'):
        scripts.ScriptAgent(lambda prompt: "```python\nimport socket\n```").write_checked('q', {})


def test_identity_questions_are_recognised():
    for text in ("what is the patient's name?", '这个患者的姓名是什么', 'who is this patient', '患者年龄多大'):
        assert scripts.is_identity_question(text), text
    assert not scripts.is_identity_question('how many slices does the CT have?')
