#!/usr/bin/env python3
"""Fetches the matting model this tool needs, into vendor/: RobustVideoMatting's code (GPL-3.0)
and its MobileNetV3 weights. Run it once, before the first cut. About 20 MB in all.

Usage: get_model.py
"""
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
VENDOR = HERE / 'vendor'
MODEL_DIR = VENDOR / 'rvm-src' / 'rvm'
WEIGHTS = VENDOR / 'rvm-weights' / 'rvm_mobilenetv3.pth'
# The code from the master branch, not the v1.0.0 tag: the tag still imports a helper that
# newer versions of torchvision have dropped, and will not load
CODE = 'https://github.com/PeterL1n/RobustVideoMatting/archive/refs/heads/master.zip'
WEIGHTS_URL = 'https://github.com/PeterL1n/RobustVideoMatting/releases/download/v1.0.0/rvm_mobilenetv3.pth'


def fetch(url, target):
    """Downloads `url` to `target`, in place only once it is whole; a connection that times out
    is tried again, as download sites now and then are slow to answer."""
    part = target.with_name(target.name + '.part')
    target.parent.mkdir(parents=True, exist_ok=True)
    # The certificates come from the certifi package (in requirements.txt): some Pythons, the
    # one from python.org on a Mac among them, ship without any to check a site against
    try:
        import certifi
        context = ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        context = None
    print(f'  {url.rsplit("/", 1)[-1]} from {url}', flush=True)
    for attempt in range(1, 4):
        try:
            with urllib.request.urlopen(url, context=context, timeout=120) as response, open(part, 'wb') as out:
                total = int(response.headers.get('Content-Length') or 0)
                done, shown = 0, -1
                while True:
                    chunk = response.read(1 << 20)
                    if not chunk:
                        break
                    out.write(chunk)
                    done += len(chunk)
                    percent = min(100, int(100 * done / total)) if total else 0
                    if percent >= shown + 25:
                        shown = percent
                        print(f'    {percent:3d}%', flush=True)
            break
        except (urllib.error.URLError, TimeoutError) as error:
            reason = getattr(error, 'reason', error)
            if attempt == 3:
                sys.exit(f'Could not fetch {url}: {reason}\n'
                         'Check the connection and run this again; it goes on from where it stopped.')
            print(f'    no answer ({reason}); trying again', flush=True)
            time.sleep(5 * attempt)
    part.replace(target)
    print(f'  {target.name}: {target.stat().st_size / 1e6:.1f} MB')


def main():
    if not (MODEL_DIR / 'model').exists():
        archive = VENDOR / 'rvm.zip'
        VENDOR.mkdir(parents=True, exist_ok=True)
        print('the model code (RobustVideoMatting, GPL-3.0):')
        fetch(CODE, archive)
        dest = VENDOR / 'rvm-src'
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(archive) as zipped:
            zipped.extractall(dest)  # Python drops absolute paths and ".." from the names inside
        top = [p for p in dest.iterdir() if p.is_dir() and p.name.startswith('RobustVideoMatting')]
        if not top:
            sys.exit(f'The archive did not hold what was expected: {archive}')
        top[0].rename(MODEL_DIR)
        archive.unlink()
    else:
        print(f'already have the model code: {MODEL_DIR}')
    if not WEIGHTS.exists():
        print('the weights:')
        fetch(WEIGHTS_URL, WEIGHTS)
    else:
        print(f'already have the weights: {WEIGHTS}')
    if not (MODEL_DIR / 'model' / '__init__.py').exists() or not WEIGHTS.exists() or WEIGHTS.stat().st_size < 1e6:
        sys.exit('Something is missing or too small; delete vendor/ and run this again.')
    print('ready: person_cut.py <video>')


if __name__ == '__main__':
    main()
