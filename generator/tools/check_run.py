"""Did a charbaby build really use its GPU models?

charbaby falls back to rough CPU estimates when a GPU model fails, prints a line and carries on. It also skips the face shapes without a word when
their packs are missing. A face built that way says nothing
about charbaby, so the trial must not judge it. Exits 1 with the reason if any head view used a fallback. Standard library only.

  python tools/check_run.py <project dir> --charbaby <charbaby checkout>
"""
import argparse
import hashlib
import json
import sys
import zipfile
from pathlib import Path

HEAD_VIEWS = {'front', 'three_quarter_left', 'three_quarter_right', 'profile_left', 'profile_right'}
NORMALS_ON_GPU = 'marigold_v1_1_cuda'


def problems(project: Path, charbaby: Path) -> list[str]:
    out = []
    metas = sorted((project / '00_ingest').rglob('marigold_meta.json'))
    if not metas:
        out.append('ingest: no marigold_meta.json, the surface normals were never made')
    for meta in metas:
        backend = json.loads(meta.read_text(encoding='utf-8')).get('backend')
        if backend != NORMALS_ON_GPU:
            out.append(f'ingest: {meta.parent.name} used "{backend}", not {NORMALS_ON_GPU}')

    cameras = project / '02_face' / 'cameras.json'
    if not cameras.exists():
        return out + ['fit_face: no 02_face/cameras.json']
    views = {n: c for n, c in json.loads(cameras.read_text(encoding='utf-8')).items() if c.get('kind') in HEAD_VIEWS}
    kinds = {c['kind'] for c in views.values()}
    recipe = project / 'recipe.json'
    refs = Path(json.loads(recipe.read_text(encoding='utf-8')).get('refs_dir') or '.') if recipe.exists() else None
    # a side view that was given and dropped is a fault; a person made without one is not
    side = refs is None or any(refs.glob('profile_*'))
    for want in ('front', 'three_quarter', *(['profile'] if side else [])):
        if not any(k.startswith(want) for k in kinds):
            out.append(f'fit_face: no {want} view was solved')
    cache = charbaby / 'quality' / 'aaa2027' / '.cache' / 'marigold_v2'
    for name, cam in views.items():
        image = Path(cam['image_path'])
        if not image.exists():
            out.append(f'skin: {name}: reference image {image} is missing')
            continue
        beside = Path(cam['masks_dir']).parent / 'marigold_v2_albedo.png' if cam.get('masks_dir') else None
        shared = cache / f'{hashlib.sha256(image.read_bytes()).hexdigest()}.png'
        if not shared.exists() and not (beside and beside.exists()):
            out.append(f'skin: {name} has no Marigold V2 result, its lighting was not removed by the model')
    report = project / '02_face' / 'face_fit_report.json'
    if report.exists():
        # Two heads that passed by eye have 0.004 and 0.009. A head at 0.014, pulled apart by a picture that did not agree with the rest, was plainly another man.
        miss = json.loads(report.read_text(encoding='utf-8'))['opt_metrics']['loss_lm']
        if miss > 0.011:
            out.append(f'fit_face: the head does not fit its pictures (landmark loss {miss:.4f}, at most 0.011)')
    fitted = project / '02_face' / 'face_fitted.npz'
    names = zipfile.ZipFile(fitted).read('morph_names.npy') if fitted.exists() else b''
    for shape in ('eyeBlinkLeft', 'eyeBlinkRight'):
        if shape.encode('utf-32-le') not in names:
            out.append(f'base: the head has no {shape} shape, the expression packs were not installed')
    if not (project / '03_skin' / 'skin_baked.glb').exists():
        out.append('skin: no 03_skin/skin_baked.glb')
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('project', type=Path)
    ap.add_argument('--charbaby', type=Path, required=True)
    a = ap.parse_args()
    found = problems(a.project.resolve(), a.charbaby.resolve())
    for line in found:
        print('FAIL', line)
    if not found:
        print('ok: every head view used the GPU models')
    sys.exit(1 if found else 0)
