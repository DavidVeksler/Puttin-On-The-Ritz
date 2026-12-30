"""A small client of a running Forge (Stable Diffusion WebUI Forge, started with --api) that has Krea 2 Turbo. Standard library only."""
import json
import os
import sys
import urllib.error
import urllib.request

API = os.environ.get('FORGE_URL', 'http://127.0.0.1:7860').rstrip('/')
CHECKPOINT = os.environ.get('KREA_CHECKPOINT', 'krea2Turbo_bf16')
MODULES = [m for m in os.environ.get('KREA_MODULES', 'qwen_image_vae.safetensors,qwen3vl_4b_bf16.safetensors').split(',') if m]


def call(path, body=None, timeout=900):
    request = urllib.request.Request(API + path, data=None if body is None else json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(request, timeout=timeout) as answer:
        return json.loads(answer.read() or b'null')


def settings():
    """The checkpoint and its text encoder and VAE as this Forge names them; stops with a clear word when one is missing."""
    try:
        models, modules = call('/sdapi/v1/sd-models', timeout=20), call('/sdapi/v1/sd-modules', timeout=20)
    except (urllib.error.URLError, TimeoutError) as e:
        sys.exit(f'No Forge answers at {API} ({e}). Start it with --api, or set FORGE_URL')
    title = next((m['title'] for m in models if m['model_name'] == CHECKPOINT or m['title'].split(' [')[0].rsplit('.', 1)[0] == CHECKPOINT), None)
    if not title:
        sys.exit(f'Forge has no checkpoint {CHECKPOINT}: set KREA_CHECKPOINT to one of {", ".join(sorted(m["model_name"] for m in models))}')
    known = {m['model_name']: m['filename'] for m in modules}
    missing = [m for m in MODULES if m not in known]
    if missing:
        sys.exit(f'Forge has no {", ".join(missing)}: set KREA_MODULES to names out of {", ".join(sorted(known))}')
    return {'sd_model_checkpoint': title, 'forge_additional_modules': [known[m] for m in MODULES]}
