"""Dataset downloader: resume, checksum, extraction and the open-access check, against a local server."""
import hashlib
import io
import json
import threading
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

import importlib
from pathlib import Path
from agentic_seg import download as dl


def make_zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, 'w') as bundle:
        for name, data in files.items():
            bundle.writestr(name, data)
    return buffer.getvalue()


@pytest.fixture
def zenodo(monkeypatch):
    """A stand-in for Zenodo: /api/records/<id> and /records/<id>/files/<name> with Range support."""
    state = dict(files={}, records={}, ranges=True, cut_after=None, requests=[], status=None)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            path = self.path.split('?')[0]
            state['requests'].append((path, self.headers.get('Range')))
            if path.startswith('/api/records/'):
                body = json.dumps(state['records'].get(path.rsplit('/', 1)[1], {})).encode()
                self.send_response(200 if path.rsplit('/', 1)[1] in state['records'] else 404)
                self.send_header('Content-Length', str(len(body))); self.end_headers(); self.wfile.write(body)
                return
            if state['status']:
                self.send_response(state['status']); self.send_header('Content-Length', '0'); self.end_headers()
                return
            data = state['files'].get(path.rsplit('/', 1)[1])
            if data is None:
                self.send_response(404); self.send_header('Content-Length', '0'); self.end_headers()
                return
            start = 0
            if state['ranges'] and self.headers.get('Range'):
                start = int(self.headers['Range'].split('=')[1].rstrip('-'))
                if start >= len(data):
                    self.send_response(416); self.send_header('Content-Length', '0'); self.end_headers()
                    return
                self.send_response(206)
            else:
                self.send_response(200)
            body = data[start:]
            self.send_header('Content-Length', str(len(body))); self.end_headers()
            if state['cut_after'] is not None:                 # drop the connection once, mid-file
                body, state['cut_after'] = body[:state['cut_after']], None
            self.wfile.write(body)

    server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    state['base'] = f'http://127.0.0.1:{server.server_address[1]}'
    yield state
    server.shutdown()


@pytest.fixture
def catalog(zenodo, monkeypatch):
    payload = make_zip({'Data/images/a.nii.gz': b'i' * 3000, 'Data/labels/a.nii.gz': b'l' * 2000, 'Data/readme.txt': b'x'})
    extra = b'case,source\n' * 50
    zenodo['files'] = {'data.zip': payload, 'info.csv': extra}
    md5 = lambda b: hashlib.md5(b).hexdigest()
    sources = (
        dl.Source('demo', 'Demo set', 11, (('data.zip', md5(payload), 0.001), ('info.csv', md5(extra), 0.0)), 'CC BY 4.0', 'test'),
        dl.Source('closed', 'Closed set', 12, (('data.zip', md5(payload), 0.001),), 'CC BY 4.0', 'test'),
        dl.Source('extra', 'Optional set', 13, (('info.csv', md5(extra), 0.0),), 'CC BY 4.0', 'test', default=False),
    )
    monkeypatch.setattr(dl, 'CATALOG', sources)
    monkeypatch.setattr(dl, 'BY_NAME', {s.name: s for s in sources})
    listing = lambda names: [dict(key=n, size=len(zenodo['files'][n]), checksum='md5:x') for n in names]
    zenodo['records'] = {
        '11': dict(metadata=dict(access_right='open', license=dict(id='cc-by-4.0'), version='1.0'), files=listing(['data.zip', 'info.csv'])),
        '12': dict(metadata=dict(access_right='restricted'), files=[]),
        '13': dict(metadata=dict(access_right='open'), files=listing(['info.csv']))}
    return zenodo


def run(catalog, out, **options):
    lines = []
    options.setdefault('yes', True)
    result = dl.download(out, base=catalog['base'], log=lambda *a, **k: lines.append(' '.join(map(str, a))),
                         sleep=lambda seconds: None, **options)
    return result, '\n'.join(lines)


def test_open_record_is_downloaded_verified_extracted_and_recorded(tmp_path, catalog):
    result, text = run(catalog, tmp_path / 'data')
    assert result['demo'] == 'done' and result['closed'].startswith('skipped') and 'extra' not in result
    folder = tmp_path / 'data' / 'demo'
    assert (folder / 'Data' / 'images' / 'a.nii.gz').read_bytes() == b'i' * 3000
    assert (folder / '_download' / 'data.zip').is_file() and (folder / '_download' / 'info.csv').is_file()
    record = json.loads((folder / 'source.json').read_text(encoding='utf-8'))
    assert record['record'] == 11 and record['complete'] and record['license'] == 'cc-by-4.0' and record['version'] == '1.0'
    assert 'restricted' in text and 'images_labels' in text and str(folder / 'Data') in text
    assert not (tmp_path / 'data' / 'closed').exists()                   # a restricted record is never requested
    assert not any('/records/12/files' in path for path, _ in catalog['requests'])
    # A second run asks the server for nothing.
    before = len(catalog['requests'])
    again, _ = run(catalog, tmp_path / 'data')
    assert again['demo'] == 'already complete' and len(catalog['requests']) == before + 1    # only the closed record's status


def test_an_interrupted_download_resumes_where_it_stopped(tmp_path, catalog):
    catalog['cut_after'] = 1500
    result, text = run(catalog, tmp_path / 'data', only=['demo'])
    assert result['demo'] == 'done' and 'closed early' in text
    ranges = [r for path, r in catalog['requests'] if path.endswith('data.zip')]
    assert ranges == [None, 'bytes=1500-']
    assert dl.md5_of(tmp_path / 'data' / 'demo' / '_download' / 'data.zip') == dl.BY_NAME['demo'].files[0][1]


def test_a_server_without_range_support_restarts_cleanly(tmp_path, catalog):
    catalog['ranges'] = False
    part = tmp_path / 'data' / 'demo' / '_download' / 'data.zip.part'
    part.parent.mkdir(parents=True); part.write_bytes(b'stale bytes from an earlier attempt')
    result, _ = run(catalog, tmp_path / 'data', only=['demo'])
    assert result['demo'] == 'done'


def test_a_wrong_checksum_is_an_error_and_leaves_nothing_behind(tmp_path, catalog):
    catalog['files']['data.zip'] = catalog['files']['data.zip'][:-1] + b'!'
    result, _ = run(catalog, tmp_path / 'data', only=['demo'])
    assert result['demo'].startswith('failed') and 'MD5' in result['demo']
    folder = tmp_path / 'data' / 'demo'
    assert not (folder / 'source.json').exists() and not list((folder / '_download').glob('data.zip*'))


def test_a_record_that_stopped_serving_files_fails_with_a_clear_message(tmp_path, catalog):
    catalog['status'] = 403
    result, _ = run(catalog, tmp_path / 'data', only=['demo'])
    assert 'HTTP 403' in result['demo'] and 'no longer' in result['demo']


def test_plan_is_checked_against_free_space_before_anything_is_fetched(tmp_path, catalog, monkeypatch):
    import collections
    usage = collections.namedtuple('usage', 'total used free')
    monkeypatch.setattr(dl.shutil, 'disk_usage', lambda path: usage(10, 10, 0))
    with pytest.raises(dl.DownloadError, match='Not enough free space.*--remove-archives'):
        run(catalog, tmp_path / 'data', only=['demo'])
    assert not any('/files/' in path for path, _ in catalog['requests'])


def test_nothing_starts_without_a_yes_and_dry_run_only_plans(tmp_path, catalog):
    result, text = run(catalog, tmp_path / 'a', only=['demo'], yes=False, confirm=lambda prompt: 'n')
    assert result == {'demo': 'not started'} and 'Nothing was downloaded' in text
    result, _ = run(catalog, tmp_path / 'b', only=['demo'], dry_run=True)
    assert result == {'demo': 'planned'} and not (tmp_path / 'b').exists()
    assert not any('/files/' in path for path, _ in catalog['requests'])


def test_selection_by_name_and_remove_archives(tmp_path, catalog):
    with pytest.raises(ValueError, match='Unknown dataset'):
        dl.select(only=['nope'])
    assert [s.name for s in dl.select(everything=True, skip=['closed'])] == ['extra', 'demo']
    result, _ = run(catalog, tmp_path / 'data', only=['demo'], remove_archives=True)
    folder = tmp_path / 'data' / 'demo'
    assert result['demo'] == 'done' and (folder / 'Data' / 'readme.txt').is_file()
    assert not (folder / '_download' / 'data.zip').exists() and (folder / '_download' / 'info.csv').is_file()


def test_zip_members_cannot_leave_the_target_folder(tmp_path):
    archive = tmp_path / 'evil.zip'
    archive.write_bytes(make_zip({'../outside.txt': b'x'}))
    with pytest.raises(dl.DownloadError, match='outside'):
        dl.extract_zip(archive, tmp_path / 'target', log=lambda *a, **k: None)
    assert not (tmp_path / 'outside.txt').exists()


def test_unreachable_status_service_falls_back_to_the_pinned_list(tmp_path, catalog):
    catalog['records'].pop('11')                         # the API answers 404, the files are still there
    result, text = run(catalog, tmp_path / 'data', only=['demo'])
    assert result['demo'] == 'done' and 'not reachable' in text


def test_the_real_catalogue_is_consistent():
    import importlib
    real = importlib.reload(dl)
    zenodo = [s for s in real.CATALOG if not s.base_url and not s.girder]
    assert len({s.name for s in real.CATALOG}) == len(real.CATALOG)
    assert len({s.record for s in zenodo}) == len(zenodo) and all(s.record == 0 for s in real.CATALOG if s.base_url or s.girder)
    for source in real.CATALOG:
        assert all(len(md5) == 32 and int(md5, 16) >= 0 for _, md5, _ in source.files)
    assert real.file_url(real.ZENODO, real.BY_NAME['han_seg'], 'HaN-Seg.zip') == \
        'https://zenodo.org/records/7442914/files/HaN-Seg.zip?download=1'
    assert {s.name for s in real.select()} == {'hc18', 'totalsegmentator_small', 'han_seg', 'aeropath', 'amos', 'covid19_ct',
                                               'chaos', 'spider', 'psfhs', 'msd_heart', 'msd_hippocampus', 'msd_prostate'}
    assert real.file_url(real.ZENODO, real.BY_NAME['msd_heart'], 'Task02_Heart.tar') == \
        'https://msd-for-monai.s3-us-west-2.amazonaws.com/Task02_Heart.tar'


def test_tar_extraction_is_safe_and_resumable(tmp_path):
    import io, tarfile
    archive = tmp_path / 'a.tar'
    with tarfile.open(archive, 'w') as bundle:
        for name, data in (('Task/imagesTr/x.nii.gz', b'abc'), ('Task/._x', b'junk')):
            info = tarfile.TarInfo(name); info.size = len(data); bundle.addfile(info, io.BytesIO(data))
    out = tmp_path / 'out'
    dl.extract_tar(archive, out, log=lambda *a, **k: None)
    assert (out / 'Task/imagesTr/x.nii.gz').read_bytes() == b'abc' and not (out / 'Task/._x').exists()
    dl.extract_tar(archive, out, log=lambda *a, **k: None)          # second run keeps what is there
    bad = tmp_path / 'bad.tar'
    with tarfile.open(bad, 'w') as bundle:
        info = tarfile.TarInfo('../evil'); info.size = 1; bundle.addfile(info, io.BytesIO(b'x'))
    with pytest.raises(dl.DownloadError):
        dl.extract_tar(bad, tmp_path / 'o2', log=lambda *a, **k: None)


def test_all_open_excludes_conditions_and_duplicates():
    real = importlib.reload(dl)
    names = {s.name for s in real.select(all_open=True)}
    assert {'camus', 'acdc', 'msd_liver', 'msd_brain', 'totalsegmentator', 'hc18'} <= names
    assert not names & {'prostate158', 'atm22_train1', 'nasalseg', 'totalsegmentator_v2'}


def test_girder_walk_and_size_checked_download(tmp_path, monkeypatch):
    real = importlib.reload(dl)
    tree = {'folder?parentType=collection&parentId=C&limit=0': [dict(_id='F', name='db')],
            'item?folderId=F&limit=0': [dict(_id='I')],
            'item/I/files?limit=0': [dict(_id='X', name='p1.nii.gz', size=3)],
            'folder?parentType=folder&parentId=F&limit=0': []}
    files = dl.girder_files('C', fetch=lambda path: tree[path])
    assert files == [('db/p1.nii.gz', 'X', 3)]
    calls = []

    def fake(url, dest, md5, size=None, **kw):
        calls.append((url, md5, size)); Path(dest).parent.mkdir(parents=True, exist_ok=True); Path(dest).write_bytes(b'abc')
    monkeypatch.setattr(dl, 'download_file', fake)
    src = real.BY_NAME['camus']
    dl.download_girder(src, tmp_path, log=lambda *a, **k: None, fetch=lambda path: {**tree, **{
        f'folder?parentType=collection&parentId={src.girder}&limit=0': tree['folder?parentType=collection&parentId=C&limit=0']}}[path])
    assert calls == [(f'{dl.GIRDER}/api/v1/file/X/download', None, 3)] and (tmp_path / 'db/p1.nii.gz').is_file()


def test_archives_with_colliding_names_are_unpacked_again_into_their_own_folders(tmp_path):
    real = importlib.reload(dl)
    covid = real.BY_NAME['covid19_ct']
    assert covid.subfolders
    folder = tmp_path / 'covid19_ct'; folder.mkdir()
    old = dict(record=covid.record, complete=True, extracted=True)                 # first download: one folder
    (folder / 'source.json').write_text(json.dumps(old), encoding='utf-8')
    assert not real._finished(folder, covid, extract=True)
    (folder / 'source.json').write_text(json.dumps(dict(old, layout='subfolders')), encoding='utf-8')
    assert real._finished(folder, covid, extract=True)
