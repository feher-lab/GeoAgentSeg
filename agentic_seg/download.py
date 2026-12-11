"""Download the public datasets that need no registration, application or agreement.

    python -m agentic_seg download --out <data root>

Every entry of the catalogue is a fixed Zenodo record whose files were open on the
day in ``CHECKED`` (or, for the Medical Segmentation Decathlon, the public AWS Open Data
bucket, with the checksums MONAI publishes); file names and MD5 checksums are pinned here, so what arrives is
exactly what was checked. Before downloading, the script asks Zenodo whether the
record is still open and shows the licence it reports; a record that has become
restricted is skipped, not worked around.

Downloads resume after an interruption (start the script again), are verified by MD5
and, for zip files, extracted next to the archive. Only the standard library is used.
Datasets that need a sign-up or a data agreement (ToothFairy3, COCA, CT-SCOPE, the
kidney-stone set, ...) are deliberately not here: see docs/DATASETS.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import errno
import hashlib
import http.client
import json
from pathlib import Path
import shutil
import time
from urllib import error, request
from urllib.parse import quote
import tarfile
import zipfile

ZENODO = 'https://zenodo.org'
CHECKED = '2026-11-27'
AGENT = {'User-Agent': 'agentic_seg-dataset-downloader/0.1'}
CHUNK = 1 << 20
RETRIES = 12


@dataclass(frozen=True)
class Source:
    name: str
    title: str
    record: int                 # Zenodo record number (one fixed version)
    files: tuple                # ((file name, md5, size in GB as shown on the record page), ...)
    license: str                # as shown on the record page on CHECKED
    use: str                    # what it is for in this project
    default: bool = True
    note: str = ''
    base_url: str = ''          # direct host instead of Zenodo (record is then 0)
    info: str = ''              # page to read for a direct-host source
    girder: str = ''            # collection id on a public Girder server (files are listed at run time)
    size_gb: float = 0.0        # size of a Girder collection (its files are not listed in the catalogue)
    conditions: bool = False    # open files, but conditions of use beyond the licence: never in --all-open
    subfolders: bool = False    # unpack each archive into its own folder (archives whose file names collide)
    duplicate: bool = False     # another entry holds the same data: not in --all-open

    @property
    def gb(self):
        return self.size_gb if self.girder else sum(f[2] for f in self.files)

    @property
    def page(self):
        if self.girder:
            return f'{GIRDER}/#collection/{self.girder}'
        return self.info or self.base_url if self.base_url else f'{ZENODO}/records/{self.record}'


GIRDER = 'https://humanheart-project.creatis.insa-lyon.fr/database'
MSD = 'https://msd-for-monai.s3-us-west-2.amazonaws.com/'

CATALOG = (
    Source('totalsegmentator_small', 'TotalSegmentator CT dataset, small subset (102 subjects, v2.0.1)', 10047263,
           (('Totalsegmentator_dataset_small_v201.zip', '6b5524af4b15e6ba06ef2d700c0c73e0', 3.2),), 'CC BY 4.0',
           'first real chest / whole-body scans for chest_lungs_trachea; one mask file per structure'),
    Source('han_seg', 'HaN-Seg: head and neck organ-at-risk CT and MR (42 patients)', 7442914,
           (('HaN-Seg.zip', 'c3d3070de3034933a63031b73b9cf0fc', 4.9),), 'CC BY-NC-ND 4.0',
           'head and neck CT with 30 structures; soft tissue and air: oral cavity, glottis, supraglottic larynx, '
           'cricopharyngeus, cervical oesophagus, parotid / submandibular / thyroid glands',
           note='Non-commercial, no derivatives; the record asks that the HaN-Seg paper is cited.'),
    Source('aeropath', 'AeroPath: airway segmentation with challenging pathology (27 CT)', 10069289,
           (('AeroPath.zip', '3fd5106c175c85d60eaece220f5dfd87', 5.0),), 'CC BY 4.0',
           'trachea and bronchi on diseased lungs: a hard check for the trachea target'),
    Source('totalsegmentator', 'TotalSegmentator CT dataset v3.0.0 (1939 CT, 117 structures)', 22688904,
           (('Totalsegmentator_dataset_v300.zip', '0728beea76475e92cdb3160e228265d1', 37.4),), 'CC BY 4.0',
           'large-sample check (oesophagus, thyroid, pancreas, trachea ...); the small subset is enough for 15-20 cases',
           default=False,
           note='Published 2026-09-10. The mask file names in agentic_seg/datasets.py were written for v2 and have '
                'not been compared with v3.'),
    Source('amos', 'AMOS 2022: abdominal CT and MRI, 15 organs (labelled part)', 7262581,
           (('amos22.zip', '67717b2a483ac0744c89c3016b7aaef7', 24.2),
            ('labeled_data_meta_0000_0599.csv', '524fdc33d32ca06b37ae4b5ff4ddf5f4', 0.0)), 'CC BY 4.0',
           'low-contrast abdominal soft tissue: pancreas, duodenum, oesophagus, adrenal glands, bladder, prostate / uterus',
           note='Masks are public for the training and validation cases only; amos_0001-0506 are CT, later numbers MRI.'),
    Source('scr_masks', 'SCR: lung, heart and clavicle reference outlines for the JSRT chest radiographs (247)', 7056076,
           (('masks.zip', '3e9bb1c4bc1f5b2672ac4bfeabab16f4', 0.004),
            ('landmarks.zip', 'b453217c3d85c305a20937d58c4e2aed', 0.0003),
            ('points.zip', '599cb1e648a19a66f9ad9f828847b57a', 0.0005)), 'CC BY 4.0',
           '2D chest radiograph: heart outline against the mediastinum, lung fields', default=False,
           note='Outlines only, and the JSRT images could not be obtained (2026-11-29). Montgomery with the INESC TEC '
                'heart masks replaces it. The 247 JSRT images themselves come from http://db.jsrt.or.jp/eng.php (see the '
                'txt of datasets to apply for / fetch by hand).'),
    Source('hc18', 'HC18: fetal head in 2D ultrasound (999 training images with outlines)', 1327317,
           (('training_set.zip', '00eb8198b9a505b2b3a6dfc740382497', 0.133),
            ('training_set_pixel_size_and_HC.csv', 'c0761518fece2bd2d2ad4218f2cd9777', 0.0)), 'CC BY 4.0',
           '2D ultrasound: soft-tissue boundary blurred by speckle and shadowing; physical pixel size per image',
           note='The test set has no public outlines and is not downloaded.'),
    Source('covid19_ct', 'COVID-19 CT lung and infection segmentation (20 CT)', 3757476,
           (('COVID-19-CT-Seg_20cases.zip', '873617e1fdcbe92f8aa0ce83a4798a1f', 1.1),
            ('Lung_and_Infection_Mask.zip', '40fa1fa124f6aab6daf9feea9c373313', 0.012)), 'CC BY 4.0',
           'ground-glass infection inside the lungs: a soft boundary with no edge', subfolders=True,
           note='Both archives hold files of the same names (CT and mask): each is unpacked into its own folder. '
                'The CT images and the labels are CC BY-NC-SA (ReadMe.txt).'),
    Source('chaos', 'CHAOS: abdominal CT (liver) and MRI T1/T2 (liver, kidneys, spleen), training part', 3431873,
           (('CHAOS_Train_Sets.zip', 'df21053002a1cc86df918a87da3b2c19', 0.89),), 'CC BY-NC-SA 4.0',
           'MRI soft-tissue organs; the same organs in two MR sequences',
           note='Non-commercial, share-alike. DICOM images with PNG masks.'),
    Source('spider', 'SPIDER: lumbar spine MRI (447 series), vertebrae, intervertebral discs, spinal canal', 10159290,
           (('images.zip', '7a9fa44aac0c72e2937bdef62cff88db', 3.7), ('masks.zip', '49861ff25a0108b3b69d0ce808ae51dc', 0.058),
            ('overview.csv', 'f9a808d2cf67844baa32114a1a769fde', 0.0)), 'CC BY 4.0',
           'intervertebral discs and the spinal canal in MRI (the vertebrae are hard tissue, not used)'),
    Source('psfhs', 'PSFHS: intrapartum transperineal ultrasound, pubic symphysis and fetal head (1358 images)', 10969427,
           (('PSFHS.zip', '86fe4e0556179c7b7d23e78ff0126e0e', 0.132),), 'CC BY 4.0',
           '2D ultrasound with two touching structures and speckle'),
    Source('prostate158', 'Prostate158: 3T prostate MRI, central gland / peripheral zone and lesions (139 training)', 6481141,
           (('prostate158_train.zip', 'a0d5361b7c4cbf3f17f7ccb9a2e1739c', 2.8),), 'not stated on the record',
           'prostate zones: an internal boundary with weak contrast', default=False, conditions=True,
           note='The record is open but states no licence, and the data article asks users to request access and '
                'not to share the data: read https://doi.org/10.1016/j.dib.2022.108739 before using it.'),
    Source('msd_heart', 'Medical Segmentation Decathlon Task02: left atrium, MRI (20 labelled)', 0,
           (('Task02_Heart.tar', '06ee59366e1e5124267b774dbd654057', 0.456),), 'CC BY-SA 4.0',
           'left atrium in MRI, pulmonary veins and appendage make the boundary a convention',
           base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_hippocampus', 'Medical Segmentation Decathlon Task04: hippocampus head and body, MRI (260 labelled)', 0,
           (('Task04_Hippocampus.tar', '9d24dba78a72977dbd1d2e110310f31b', 0.028),), 'CC BY-SA 4.0',
           'two adjacent parts of one grey-matter structure: a boundary by anatomical convention',
           base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_prostate', 'Medical Segmentation Decathlon Task05: prostate peripheral and transition zones, MRI (32)', 0,
           (('Task05_Prostate.tar', '35138f08b1efaef89d7424d2bcc928db', 0.24),), 'CC BY-SA 4.0',
           'prostate zones in T2 / ADC', base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_pancreas', 'Medical Segmentation Decathlon Task07: pancreas and tumour, CT (281)', 0,
           (('Task07_Pancreas.tar', '4f7080cfca169fa8066d17ce6eb061e4', 12.3),), 'CC BY-SA 4.0',
           'pancreatic tumour inside the pancreas', default=False, base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_colon', 'Medical Segmentation Decathlon Task10: colon cancer, CT (126)', 0,
           (('Task10_Colon.tar', 'bad7a188931dc2f6acf72b08eb6202d0', 6.24),), 'CC BY-SA 4.0',
           'tumour in the bowel wall', default=False, base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_lung', 'Medical Segmentation Decathlon Task06: lung tumours, CT (63)', 0,
           (('Task06_Lung.tar', '8afd997733c7fc0432f71255ba4e52dc', 9.16),), 'CC BY-SA 4.0',
           'tumours touching vessels and pleura', default=False, base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_brain', 'Medical Segmentation Decathlon Task01: brain tumour (oedema, enhancing, non-enhancing), MRI (484)', 0,
           (('Task01_BrainTumour.tar', '240a19d752f0d9e9101544901065d872', 7.61),), 'CC BY-SA 4.0',
           'oedema and tumour sub-regions: the classic unclear boundary', default=False, base_url=MSD,
           info='http://medicaldecathlon.com'),
    Source('msd_liver', 'Medical Segmentation Decathlon Task03: liver and liver tumours, CT (131)', 0,
           (('Task03_Liver.tar', 'a90ec6c4aa7f6a3d087205e23d4e6397', 28.9),), 'CC BY-SA 4.0',
           'tumours inside the liver', default=False, base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_hepaticvessel', 'Medical Segmentation Decathlon Task08: hepatic vessels and tumours, CT (303)', 0,
           (('Task08_HepaticVessel.tar', '641d79e80ec66453921d997fbf12a29c', 9.35),), 'CC BY-SA 4.0',
           'thin vessels and tumours in the liver', default=False, base_url=MSD, info='http://medicaldecathlon.com'),
    Source('msd_spleen', 'Medical Segmentation Decathlon Task09: spleen, CT (41)', 0,
           (('Task09_Spleen.tar', '410d4a301da4e5b2f6f86ec3ddba524e', 1.61),), 'CC BY-SA 4.0',
           'a soft-tissue organ against its neighbours', default=False, base_url=MSD, info='http://medicaldecathlon.com'),
    Source('camus', 'CAMUS: 2D echocardiography, 500 patients, LV endocardium / epicardium and left atrium', 0, (),
           'free for research; cite Leclerc et al., IEEE TMI 2019', 'ultrasound: walls partly invisible, speckle',
           default=False, girder='6373703d73e9f0047faa1bc8', size_gb=3.83,
           note='Public collection on the CREATIS Girder server; no account. Every file is checked by its size.'),
    Source('acdc', 'ACDC: cine cardiac MRI, 150 patients, right ventricle, myocardium, left ventricle', 0, (),
           'CC BY-NC-SA 4.0', 'MRI: base and apex slices where the ventricle boundary is a convention',
           default=False, girder='637218c173e9f0047faa00fb', size_gb=2.46,
           note='Public collection on the CREATIS Girder server; no account. Every file is checked by its size.'),
    Source('totalsegmentator_v2', 'TotalSegmentator CT dataset v2.0.1 (1228 CT, 117 structures)', 10047292,
           (('Totalsegmentator_dataset_v201.zip', 'fe250e5718e0a3b5df4c4ea9d58a62fe', 23.6),), 'CC BY 4.0',
           'the version most published work used; only needed to compare with it', default=False, duplicate=True),
    Source('nasalseg', 'NasalSeg (130 CT): nasal cavities, nasopharynx, maxillary sinuses', 13893419,
           (('NasalSeg.zip', 'ba83df47974d907798542101fa43ac7d', 0.224),), 'CC BY 4.0',
           'the dataset this project already uses', default=False, duplicate=True,
           note='Already in the project folder; download only for a pristine copy.'),
    Source('atm22_train1', "ATM'22 airway tree modelling, training batch 1", 7949582,
           (('TrainBatch1.rar', '6bf7d81c4622413dcb19098dd5f2dd50', 32.3),
            ('TrainBatch1_CaseInfo.csv', '58dd84b2a90068db0f69143bc5f4941e', 0.0)), 'CC BY 4.0',
           'airway trees on chest CT', default=False, conditions=True,
           note='The Zenodo record is open, but the challenge website asks participants to send a signed agreement '
                'first: read https://atm22.grand-challenge.org before using it. A .rar file: not extracted here '
                '(7-Zip opens it).'),
)
BY_NAME = {source.name: source for source in CATALOG}


class DownloadError(RuntimeError):
    pass


def file_url(base, source, name):
    if source.base_url:
        return source.base_url + quote(name)
    return f'{base}/records/{source.record}/files/{quote(name)}?download=1'


def record_status(source, base=ZENODO, timeout=30):
    """What Zenodo says about the record now: dict(open, license, version), or None when it cannot be read.

    ``open`` is False when the record reports restricted files or lists no file. Direct-host
    sources (no Zenodo record) give None.
    """
    if source.base_url:
        return None
    try:
        req = request.Request(f'{base}/api/records/{source.record}', headers={**AGENT, 'Accept': 'application/json'})
        with request.urlopen(req, timeout=timeout) as response:
            data = json.loads(response.read().decode('utf-8'))
    except (error.URLError, OSError, ValueError, http.client.HTTPException):
        return None
    if not isinstance(data, dict):
        return None
    metadata = data.get('metadata') or {}
    access = metadata.get('access_right') or (data.get('access') or {}).get('files')
    names = {f.get('key') or f.get('filename') for f in data.get('files') or [] if isinstance(f, dict)}
    license_ = metadata.get('license')
    if isinstance(license_, dict):
        license_ = license_.get('id') or license_.get('title')
    return dict(open=access in ('open', 'public') and all(f[0] in names for f in source.files),
                license=license_, version=metadata.get('version'), access=access)


def md5_of(path, progress=None):
    digest = hashlib.md5()
    with open(path, 'rb') as handle:
        while True:
            block = handle.read(CHUNK * 8)
            if not block:
                break
            digest.update(block)
            if progress:
                progress(len(block))
    return digest.hexdigest()


class _Meter:
    """One status line, refreshed at most twice a second."""

    def __init__(self, label, total, done=0, log=print):
        self.label, self.total, self.done, self.log = label, total, done, log
        self.started = self.last = time.monotonic(); self.start_bytes = done

    def add(self, count):
        self.done += count
        now = time.monotonic()
        if now - self.last >= 0.5:
            self.last = now
            self.show()

    def show(self, end='\r'):
        rate = (self.done - self.start_bytes) / max(1e-6, time.monotonic() - self.started)
        text = f'    {self.label}: {self.done / 1e9:7.2f} GB'
        if self.total:
            left = (self.total - self.done) / rate if rate > 0 else 0
            text += f' / {self.total / 1e9:.2f} GB ({100 * self.done / self.total:5.1f} %), {rate / 1e6:5.1f} MB/s, ' \
                    f'about {int(left // 3600)} h {int(left % 3600 // 60):02d} min left'
        self.log(text.ljust(100), end=end, flush=True)


def download_file(url, dest, md5, *, size=None, log=print, retries=RETRIES, timeout=60, sleep=time.sleep):
    """Fetch ``url`` to ``dest`` with resume and MD5 check. Returns 'present' or 'downloaded'.

    With ``md5=None`` the file is checked by its exact ``size`` in bytes instead (servers that
    publish no checksum).
    """
    dest = Path(dest)
    part, mark = dest.with_name(dest.name + '.part'), dest.with_name(dest.name + '.md5ok')
    if md5 is None:
        if dest.exists() and dest.stat().st_size == size:
            return 'present'
        if dest.exists():
            dest.unlink()
    elif dest.exists():
        if mark.exists() and mark.read_text(encoding='ascii').strip() == f'{md5} {dest.stat().st_size}':
            return 'present'
        log(f'    {dest.name}: found, checking MD5 ...')
        if md5_of(dest) == md5:
            mark.write_text(f'{md5} {dest.stat().st_size}', encoding='ascii')
            return 'present'
        log(f'    {dest.name}: MD5 differs, downloading again.')
        dest.unlink()
    dest.parent.mkdir(parents=True, exist_ok=True)
    complete = False
    for attempt in range(1, retries + 1):
        offset = part.stat().st_size if part.exists() else 0
        headers = dict(AGENT, Range=f'bytes={offset}-') if offset else dict(AGENT)
        try:
            with request.urlopen(request.Request(url, headers=headers), timeout=timeout) as response:
                if offset and response.status != 206:
                    offset = 0                           # the server ignored the range: start again
                length = response.headers.get('Content-Length')
                total = offset + int(length) if length and length.isdigit() else None
                meter = _Meter(dest.name, total, offset, log)
                with open(part, 'ab' if offset else 'wb') as handle:
                    while True:
                        block = response.read(CHUNK)
                        if not block:
                            break
                        handle.write(block)
                        meter.add(len(block))
                meter.show(end='\n')
            if total is None or part.stat().st_size >= total:
                complete = True
                break
            reason = 'the connection closed early'
        except error.HTTPError as problem:
            if problem.code == 416 and offset:           # nothing left to fetch: the part is the whole file
                complete = True
                break
            if problem.code in (401, 403, 404, 410):
                raise DownloadError(f'{dest.name}: the server answered HTTP {problem.code}. The record may no longer '
                                    f'be open; see its page.') from None
            reason = f'HTTP {problem.code}'
            wait = problem.headers.get('Retry-After') if problem.headers else None
            if wait and wait.isdigit():
                sleep(min(int(wait), 300))
        except (error.URLError, http.client.HTTPException, TimeoutError, ConnectionError) as problem:
            reason = str(getattr(problem, 'reason', problem)) or type(problem).__name__
        except OSError as problem:
            if problem.errno in (errno.ENOSPC, errno.EACCES, errno.EROFS):
                raise DownloadError(f'{dest.name}: cannot write to {dest.parent} ({problem.strerror}).') from None
            reason = str(problem)
        log(f'\n    {dest.name}: {reason}; attempt {attempt} of {retries}, resuming in {min(60, 5 * attempt)} s ...')
        sleep(min(60, 5 * attempt))
    if not complete:
        raise DownloadError(f'{dest.name}: gave up after {retries} attempts. Start the script again to resume.')
    if md5 is None:
        if part.stat().st_size != size:
            got = part.stat().st_size
            part.unlink()
            raise DownloadError(f'{dest.name}: {got} bytes instead of {size}; removed. Start the script again.')
        part.replace(dest)
        return 'downloaded'
    log(f'    {dest.name}: checking MD5 ...')
    if md5_of(part) != md5:
        part.unlink()
        raise DownloadError(f'{dest.name}: the MD5 checksum is wrong; the damaged download was removed. '
                            'Start the script again.')
    part.replace(dest)
    mark.write_text(f'{md5} {dest.stat().st_size}', encoding='ascii')
    return 'downloaded'


def extract_zip(archive, target, log=print):
    """Extract into ``target``; members already there with the right size are kept (resumable)."""
    target = Path(target).resolve()
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        for index, member in enumerate(members, 1):
            path = (target / member.filename).resolve()
            if target != path and target not in path.parents:
                raise DownloadError(f'{Path(archive).name}: member {member.filename!r} points outside the folder.')
            if member.is_dir():
                path.mkdir(parents=True, exist_ok=True)
            elif not (path.is_file() and path.stat().st_size == member.file_size):
                bundle.extract(member, target)
            if index % 500 == 0 or index == len(members):
                log(f'    extracting {Path(archive).name}: {index} / {len(members)} files'.ljust(100), end='\r', flush=True)
    log('')
    return len(members)


def _girder_json(path, timeout=60):
    with request.urlopen(request.Request(f'{GIRDER}/api/v1/{path}', headers=AGENT), timeout=timeout) as r:
        return json.loads(r.read().decode('utf-8'))


def girder_files(collection, fetch=_girder_json):
    """Every file of a public Girder collection: [(relative path, file id, size in bytes)]."""
    found = []

    def walk(parent_type, parent_id, prefix):
        for folder in fetch(f'folder?parentType={parent_type}&parentId={parent_id}&limit=0'):
            here = prefix + (folder['name'],)
            for item in fetch(f"item?folderId={folder['_id']}&limit=0"):
                for f in fetch(f"item/{item['_id']}/files?limit=0"):
                    found.append(('/'.join(here + (f['name'],)), f['_id'], int(f['size'])))
            walk('folder', folder['_id'], here)
    walk('collection', collection, ())
    return found


def download_girder(source, folder, log=print, sleep=time.sleep, fetch=_girder_json):
    """Download a public Girder collection file by file (resumable, size-checked); unpack zips."""
    log('    listing the collection ...')
    files = girder_files(source.girder, fetch)
    log(f'    {len(files)} files, {sum(f[2] for f in files) / 1e9:.2f} GB')
    root = Path(folder).resolve()
    for index, (rel, file_id, size) in enumerate(files, 1):
        dest = (root / rel).resolve()
        if root not in dest.parents:
            raise DownloadError(f'{source.name}: file {rel!r} points outside the folder.')
        download_file(f'{GIRDER}/api/v1/file/{file_id}/download', dest, None, size=size, log=lambda *a, **k: None,
                      sleep=sleep)
        if rel.lower().endswith('.zip'):
            marker = dest.with_name('.extracted_' + dest.name)
            if not marker.exists():
                extract_zip(dest, dest.parent, log)
                marker.write_text(str(size), encoding='ascii')
        if index % 100 == 0 or index == len(files):
            log(f'    {index} / {len(files)} files'.ljust(60), end='\r' if index < len(files) else '\n', flush=True)
    return len(files)


def _archive(name):
    return name.lower().endswith(('.zip', '.tar', '.tar.gz', '.tgz'))


def extract_tar(archive, target, log=print):
    """Extract a tar into ``target``; members already there with the right size are kept (resumable)."""
    target = Path(target).resolve()
    count = 0
    with tarfile.open(archive) as bundle:
        for member in bundle:
            name = member.name
            path = (target / name).resolve()
            if target != path and target not in path.parents:
                raise DownloadError(f'{Path(archive).name}: member {name!r} points outside the folder.')
            if member.isdir():
                path.mkdir(parents=True, exist_ok=True)
            elif member.isfile():
                if Path(name).name.startswith('._'):
                    continue                              # macOS resource forks shipped in some tars
                if not (path.is_file() and path.stat().st_size == member.size):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with bundle.extractfile(member) as src, open(path, 'wb') as dst:
                        shutil.copyfileobj(src, dst, CHUNK)
            count += 1
            if count % 200 == 0:
                log(f'    extracting {Path(archive).name}: {count} files'.ljust(100), end='\r', flush=True)
    log(f'    extracted {Path(archive).name}: {count} entries'.ljust(100))
    return count


def usable_root(folder):
    """The folder (or its only sub-folder level) that ``agentic_seg evaluate`` can read, with its layout."""
    from .datasets import detect_layout
    folder = Path(folder)
    for candidate in [folder] + sorted(d for d in folder.iterdir() if d.is_dir() and not d.name.startswith('_')):
        try:
            return candidate, detect_layout(candidate)
        except (ValueError, OSError):
            continue
    return None, None


def select(only=None, skip=None, everything=False, all_open=False):
    if only:
        names = list(only)
    elif all_open:
        names = [s.name for s in CATALOG if not s.conditions and not s.duplicate]
    else:
        names = [s.name for s in CATALOG if s.default or everything]
    unknown = [n for n in names + list(skip or ()) if n not in BY_NAME]
    if unknown:
        raise ValueError(f'Unknown dataset(s) {", ".join(unknown)}. Known: {", ".join(BY_NAME)}.')
    chosen = [BY_NAME[n] for n in names if n not in (skip or ())]
    return sorted(chosen, key=lambda s: s.gb)            # small ones first: something usable soon


def _finished(folder, source, extract):
    try:
        state = json.loads((folder / 'source.json').read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return False
    if source.subfolders and extract and state.get('layout') != 'subfolders':
        return False                                      # unpacked the old way (one folder): do it again
    return state.get('record') == source.record and state.get('complete') and (state.get('extracted') or not extract)


def download(out, only=None, skip=None, *, everything=False, all_open=False, extract=True, remove_archives=False, yes=False,
             dry_run=False, base=ZENODO, confirm=input, log=print, sleep=time.sleep):
    """Download the selected catalogue entries into ``out``/<name>/. Returns {name: status}."""
    out = Path(out)
    sources = select(only, skip, everything, all_open)
    if not sources:
        raise ValueError('Nothing selected.')
    log(f'Target folder: {out}\nFile lists and checksums were checked on {CHECKED}; asking Zenodo for the current state ...\n')
    plan, results = [], {}
    for source in sources:
        folder = out / source.name
        if _finished(folder, source, extract):
            results[source.name] = 'already complete'
            log(f'  {source.name:24} already complete in {folder}')
            continue
        status = record_status(source, base)
        if status is not None and not status['open']:
            results[source.name] = 'skipped: no longer open'
            log(f'  {source.name:24} SKIPPED - Zenodo now reports access "{status["access"]}" or different files: {source.page}')
            continue
        license_ = (status or {}).get('license') or source.license
        seen = ('open now' if status else 'direct public link, MD5 from MONAI' if source.base_url
                else f'Zenodo not reachable for a check; list of {CHECKED} used')
        log(f'  {source.name:24} {source.gb:6.1f} GB  licence {license_}  ({seen})\n'
            f'  {"":24} {source.title}\n  {"":24} {source.page}' + (f'\n  {"":24} note: {source.note}' if source.note else ''))
        plan.append((source, status))
    if not plan:
        return results
    total = sum(s.gb for s, _ in plan)
    zips = sum(f[2] for s, _ in plan for f in s.files if _archive(f[0])) if extract else 0.0
    zips += sum(s.gb for s, _ in plan if s.girder) if extract else 0.0      # assume they may be zips
    largest = max(s.gb for s, _ in plan)
    need = total + 1.1 * zips if not remove_archives else (total - zips) + 1.1 * zips + largest
    probe = out
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free / 1e9
    log(f'\nTo download: {total:.1f} GB in {sum(len(s.files) for s, _ in plan)} file(s). '
        + (f'Extracted copies need about {1.1 * zips:.0f} GB more. ' if extract else '')
        + f'Space needed: about {need:.0f} GB; free on {probe.anchor or probe}: {free:.0f} GB.')
    if free < need:
        hint = '' if remove_archives or not extract else ' With --remove-archives (delete each zip after it is extracted) less is needed.'
        raise DownloadError(f'Not enough free space on {probe.anchor or probe}.{hint} Or choose fewer datasets with --only.')
    if dry_run:
        return {**results, **{s.name: 'planned' for s, _ in plan}}
    if not yes and str(confirm('Start? [y/N] ')).strip().lower() not in ('y', 'yes'):
        log('Nothing was downloaded.')
        return {**results, **{s.name: 'not started' for s, _ in plan}}
    for source, status in plan:
        folder = out / source.name
        archives = folder / '_download'
        log(f'\n{source.name}: {source.title}')
        state = dict(name=source.name, title=source.title, record=source.record, page=source.page,
                     license=(status or {}).get('license') or source.license, version=(status or {}).get('version'),
                     files=[dict(name=f[0], md5=f[1]) for f in source.files], complete=False, extracted=False,
                     downloaded_utc=None, citation='see the record page; the licence requires attribution')
        try:
            if source.girder:
                download_girder(source, folder, log=log, sleep=sleep)
            for name, md5, _ in source.files:
                marker = folder / (f'.extracted_sub_{name}' if source.subfolders else f'.extracted_{name}')
                if extract and remove_archives and marker.exists():
                    continue                              # extracted earlier and the archive was removed
                download_file(file_url(base, source, name), archives / name, md5, log=log, sleep=sleep)
                if extract and _archive(name):
                    target = folder / name.rsplit('.', 1)[0] if source.subfolders else folder
                    (extract_zip if name.lower().endswith('.zip') else extract_tar)(archives / name, target, log)
                    marker.write_text(md5, encoding='ascii')
                    if remove_archives:
                        (archives / name).unlink()
                        (archives / (name + '.md5ok')).unlink(missing_ok=True)
            state.update(complete=True, downloaded_utc=datetime.now(timezone.utc).isoformat(timespec='seconds'),
                         layout='subfolders' if source.subfolders else 'flat',
                         extracted=bool(extract))        # every zip of this record has been unpacked
            (folder / 'source.json').write_text(json.dumps(state, indent=2), encoding='utf-8')
            results[source.name] = 'done'
        except DownloadError as problem:
            results[source.name] = f'failed: {problem}'
            log(f'  FAILED: {problem}')
    log('\nSummary')
    for name, result in results.items():
        line = f'  {name:24} {result}'
        if result in ('done', 'already complete') and extract:
            root, layout = usable_root(out / name)
            line += (f'\n  {"":24} readable by the evaluation ({layout}): {root}' if root else
                     f'\n  {"":24} folder layout is not one the evaluation reads yet: needs a small adapter')
        log(line)
    return results


def describe_catalog(log=print):
    log(f'Open records, checked on {CHECKED} (no registration, application or agreement on the record). '
        '--all-open takes every entry not marked "conditions" or "duplicate":\n')
    for source in CATALOG:
        flags = ' (conditions of use: not in --all-open)' if source.conditions else \
            ' (duplicate: not in --all-open)' if source.duplicate else ''
        log(f'{source.name}{"" if source.default else "   (not in the default set)"}{flags}\n    {source.title}\n'
            f'    {source.gb:.1f} GB, licence {source.license}, {source.page}\n    use: {source.use}'
            + (f'\n    note: {source.note}' if source.note else ''))
