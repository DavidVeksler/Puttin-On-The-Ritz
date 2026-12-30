#!/usr/bin/env python3
"""Fetch the character sources listed in assets/makehuman-sources.json and install them for headless Blender.

Downloads MPFB2 (pinned release) and the CC0 MakeHuman asset packs into cache/, installs MPFB2 as a
Blender extension into a private user directory (cache/blender-user, selected with
BLENDER_USER_RESOURCES, so the owner's own Blender setup is never touched) and unpacks the packs into MPFB's user data
directory. Every asset named under `used` must exist and its pack must be CC0 (the per-asset .mhclo licence lines are
reported). Idempotent: existing downloads are reused.

Usage: python tools/fetch_sources.py [--blender <blender.exe>]
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = json.loads((ROOT / 'assets' / 'makehuman-sources.json').read_text(encoding='utf-8'))
CACHE = ROOT / 'cache'
USER = CACHE / 'blender-user'
DATA = USER / 'extensions' / '.user' / 'user_default' / 'mpfb' / 'data'
DEFAULT_BLENDER = r'C:\Program Files\Blender Foundation\Blender 4.5\blender.exe'


def check(file: Path, sha256: str) -> None:
    with open(file, 'rb') as f:
        if hashlib.file_digest(f, 'sha256').hexdigest() != sha256:
            sys.exit(f'{file} does not match its recorded hash: delete it and run again')


def download(url: str, sha256: str, destination: Path) -> None:
    if destination.exists():
        return check(destination, sha256)
    print(f'download {url}')
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_suffix(destination.suffix + '.part')
    with urllib.request.urlopen(url, timeout=120) as response, open(partial, 'wb') as out:
        shutil.copyfileobj(response, out)
    check(partial, sha256)
    partial.replace(destination)


def install_mpfb(blender: str) -> None:
    info = SOURCES['mpfb']
    archive = CACHE / f"mpfb2-{info['version']}.zip"
    download(info['url'], info['sha256'], archive)
    stamp = USER / f"mpfb-{info['version']}.installed"
    if stamp.exists() and (CACHE / 'mpfb-src').is_dir():         # later stages read targets and masks from the unpacked source
        return
    # Unpacked by hand, not with Blender's `extension install-file`: that renames a folder it has just written, which Windows refuses while anything watches the tree.
    shutil.rmtree(CACHE / 'mpfb-src', ignore_errors=True)
    with zipfile.ZipFile(archive) as z:
        z.extractall(CACHE / 'mpfb-src')
    source = next((CACHE / 'mpfb-src').glob('*/src/mpfb'))
    target = USER / 'extensions' / 'user_default' / 'mpfb'
    shutil.rmtree(target, ignore_errors=True)
    shutil.copytree(source, target)
    enable = ("import addon_utils, bpy, sys; on = addon_utils.enable('bl_ext.user_default.mpfb', default_set=True, persistent=True); "
              "bpy.ops.wm.save_userpref(); sys.exit(0 if on else 'MPFB2 did not start')")
    subprocess.run([blender, '-b', '--python-exit-code', '1', '--python-expr', enable], check=True, env=dict(os.environ, BLENDER_USER_RESOURCES=str(USER)))
    stamp.write_text(info['version'])


def install_packs() -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    for name, pack in SOURCES['packs'].items():
        if pack['license'] != 'CC0':
            sys.exit(f'{name}: pack licence {pack["license"]} is not CC0')
        archive = CACHE / 'packs' / f'{name}_cc0.zip'
        download(pack['url'], pack['sha256'], archive)
        stamp = DATA / f'.{name}.unpacked'
        if not stamp.exists():
            with zipfile.ZipFile(archive) as z:
                z.extractall(DATA)
            stamp.write_text('ok')
        for asset, why in pack['used'].items():
            folder = DATA / asset
            if not folder.is_dir():
                sys.exit(f'{name}: {asset} missing after unpacking')
            licence = ''
            for f in list(folder.glob('*.mhclo')) + list(folder.glob('*.mhmat')):
                for line in f.read_text(encoding='utf-8', errors='replace').splitlines()[:12]:
                    if 'license' in line.lower():
                        licence = line.strip('# ').strip()
                        break
                if licence:
                    break
            if 'AGPL' in licence or 'CC-BY' in licence.upper().replace(' ', '-'):
                sys.exit(f'{asset}: licence line "{licence}" is not CC0')
            print(f'  {asset:45s} {licence or "(no licence line; pack is CC0)"}')


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument('--blender', default=os.environ.get('BLENDER', DEFAULT_BLENDER))
    args = parser.parse_args()
    install_mpfb(args.blender)
    install_packs()
    print(f'MPFB user data: {DATA}')


if __name__ == '__main__':
    main()
