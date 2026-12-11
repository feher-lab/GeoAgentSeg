"""Download the Montgomery County chest X-ray set (NLM, public) folder by folder.

    python download_montgomery.py data/montgomery

The NLM site offers no single archive, only folder listings. This script walks the listings
under MontgomerySet/ (CXR_png, ManualMask with its sub-folders, ClinicalReadings, the readme)
and downloads every file it finds there, nothing outside that folder. Files already present
with the size the server reports are skipped, so it can simply be started again after an
interruption. Only the standard library is used.
"""
import sys
import time
from html.parser import HTMLParser
from pathlib import Path
from urllib import request
from urllib.parse import urljoin, urlparse

ROOT = 'https://data.lhncbc.nlm.nih.gov/public/Tuberculosis-Chest-X-ray-Datasets/Montgomery-County-CXR-Set/MontgomerySet/'
AGENT = {'User-Agent': 'agentic_seg-montgomery-downloader/0.1'}


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []

    def handle_starttag(self, tag, attrs):
        if tag == 'a':
            href = dict(attrs).get('href')
            if href:
                self.links.append(href)


def fetch(url, tries=5):
    for attempt in range(tries):
        try:
            with request.urlopen(request.Request(url, headers=AGENT), timeout=60) as r:
                return r.read(), r.headers.get('Content-Length')
        except OSError as exc:
            if attempt == tries - 1:
                raise
            print(f'  retry {url}: {exc}')
            time.sleep(3 * (attempt + 1))


def walk(url, seen):
    """Yield the file URLs under ``url`` (a folder listing), staying inside ROOT."""
    if url in seen:
        return
    seen.add(url)
    page, _ = fetch(url)
    parser = Links()
    parser.feed(page.decode('utf-8', 'replace'))
    for href in parser.links:
        target = urljoin(url, href).split('#')[0].split('?')[0]
        if not target.startswith(ROOT) or target == url:
            continue
        if target.endswith('/index.html'):
            yield from walk(target, seen)
        elif target.endswith('/'):
            yield from walk(target + 'index.html', seen)
        else:
            yield target


def main(out):
    out = Path(out)
    files = sorted(set(walk(ROOT + 'index.html', set())))
    print(f'{len(files)} files listed under {ROOT}')
    done = 0
    for url in files:
        rel = urlparse(url).path[len(urlparse(ROOT).path):]
        path = out / Path(*rel.split('/'))
        path.parent.mkdir(parents=True, exist_ok=True)
        head = request.Request(url, headers=AGENT, method='HEAD')
        try:
            with request.urlopen(head, timeout=60) as r:
                size = int(r.headers.get('Content-Length') or -1)
        except OSError:
            size = -1
        if path.is_file() and size >= 0 and path.stat().st_size == size:
            done += 1
            continue
        data, _ = fetch(url)
        if size >= 0 and len(data) != size:
            raise SystemExit(f'Incomplete download of {url}: {len(data)} of {size} bytes. Start again.')
        tmp = path.with_suffix(path.suffix + '.part')
        tmp.write_bytes(data)
        tmp.replace(path)
        done += 1
        if done % 25 == 0:
            print(f'  {done}/{len(files)}')
    print(f'Done: {done} files in {out}')
    for sub in ('CXR_png', 'ManualMask'):
        n = sum(1 for p in (out / sub).rglob('*.png')) if (out / sub).is_dir() else 0
        print(f'  {sub}: {n} png')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/montgomery')
