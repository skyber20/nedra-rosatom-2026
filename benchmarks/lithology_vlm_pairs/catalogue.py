"""Compare each registered layer once with every lithology in its native legend."""

import argparse
from hashlib import sha256
from io import BytesIO
from itertools import groupby
from operator import itemgetter
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image

from geovlm.extraction.client import VisionClient
from geovlm.extraction.images import raster_from_bytes
from .run import get_settings, load_registration, record_pair, write_json


MAX_CALLS = 180


def catalogue_pairs(layers, catalogues):
    pairs = []
    for layer in layers:
        for sample in catalogues[layer['family']]['samples']:
            expected = 'no'
            if sample['id'] in layer['exact_ids']:
                expected = 'yes'
            elif sample['id'] in layer['compatible_ids']:
                expected = None
            pairs.append({'id': f'{len(pairs) + 1:02d}', 'layer': layer['id'], 'swatch': sample['id'],
                          'reference': sample['asset'], 'target': layer['asset'], 'expected': expected})
    return pairs


def crop_png(image, box):
    x, y, right, bottom = box
    if not (0 <= x < right <= image.width and 0 <= y < bottom <= image.height):
        raise ValueError('Crop must lie inside the native raster')
    region = image.crop(box).convert('RGB')
    # Copy pixels into a new image; never forward source metadata or annotations.
    clean = Image.frombytes('RGB', region.size, region.tobytes())
    with BytesIO() as buffer:
        clean.save(buffer, format='PNG')
        return buffer.getvalue()


def read_crops(source, items):
    assets = {}
    started = perf_counter()
    with Image.open(source) as image:
        for item in items:
            data = crop_png(image, item['box'])
            if sha256(data).hexdigest() != item['sha256']:
                raise ValueError(f"Native crop differs from registration: {item['id']}")
            assets[item['asset']] = raster_from_bytes(data)
    return assets, perf_counter() - started


def run(directory, env_file):
    started = perf_counter()
    truth, prompt = load_registration(directory)
    pairs = catalogue_pairs(truth['layers'], truth['catalogues'])
    count = len(pairs)
    if count > MAX_CALLS:
        raise ValueError(f'Complete legends require {count} requests; budget is {MAX_CALLS}')
    if not count or pairs != truth['order'] or len({(p['layer'], p['swatch']) for p in pairs}) != count:
        raise ValueError('Incomplete, duplicated or changed pair registration')
    if (directory/'request-ledger.json').exists():
        raise FileExistsError('This registered run has already started')
    assets = {}
    preparation = {'legends': {}, 'layers': {}}
    for family, group in truth['catalogues'].items():
        crops, preparation['legends'][family] = read_crops(group['source'], group['samples'])
        assets.update(crops)
    for layer in truth['layers']:
        crops, preparation['layers'][layer['id']] = read_crops(layer['source'], [layer])
        assets.update(crops)
    settings = get_settings(env_file)
    if settings.temperature != 0:
        raise ValueError('This run requires temperature 0')
    write_json(directory/'request-ledger.json', {'authorized_posts': count, 'reference_first': True,
               'model': settings.model, 'reasoning_effort': settings.reasoning_effort, 'temperature': 0})

    responses = []
    by_layer = {}
    api_started = perf_counter()
    headers = {'Authorization': f'Bearer {settings.api_key.get_secret_value()}'}
    with httpx.Client(headers=headers, timeout=settings.timeout_seconds, follow_redirects=False) as http:
        client = VisionClient(http, settings, assets[pairs[0]['reference']], {})
        for layer_id, candidates in groupby(pairs, key=itemgetter('layer')):
            layer_started = perf_counter()
            for pair in candidates:
                result = record_pair(client, directory, pair, prompt, assets[pair['reference']], assets[pair['target']])
                responses.append(result)
            by_layer[layer_id] = perf_counter() - layer_started
            print(f"{layer_id}: {len(responses)}/{count}", flush=True)
    api_wall = perf_counter() - api_started
    write_json(directory/'results.json', responses)
    write_json(directory/'timing.json', {'preparation_s': preparation, 'layer_series_s': by_layer,
               'api_wall_s': api_wall, 'total_s': perf_counter() - started,
               'request_sum_s': sum(r['end_to_end_s'] for r in responses)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--env-file', required=True, type=Path)
    args = parser.parse_args()
    run(args.run_dir, args.env_file)
