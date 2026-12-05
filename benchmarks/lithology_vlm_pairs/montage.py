"""Use one native legend contact sheet and exactly one VLM response per layer."""

import argparse
import json
from hashlib import sha256
from io import BytesIO
from math import ceil
from pathlib import Path
from time import perf_counter

import httpx
from PIL import Image, ImageDraw, ImageFont

from geovlm.extraction.client import VisionClient, content_from
from geovlm.extraction.images import raster_from_bytes
from .catalogue import read_crops
from .run import get_settings, load_registration, scrub, write_json


def digest(data):
    return sha256(data).hexdigest()


def prompt_text():
    return Path(__file__).with_name('montage_prompt.txt').read_text().strip()


def draw_catalogue(samples, assets):
    """Keep swatches pixel-exact, with each ID in the white margin above it."""
    columns = min(5, len(samples))
    pad, label_height, gap = 10, 25, 6
    max_w = max(assets[s['asset']].width for s in samples)
    max_h = max(assets[s['asset']].height for s in samples)
    cell_w, cell_h = max_w + 2 * pad, max_h + 2 * pad + label_height + gap
    canvas = Image.new('RGB', (columns * cell_w, ceil(len(samples) / columns) * cell_h), 'white')
    pen = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=24)
    placements = {}
    for index, sample in enumerate(samples):
        x, y = index % columns * cell_w, index // columns * cell_h
        label = (x + cell_w // 2, y + pad)
        pen.text(label, sample['id'], fill='black', font=font, anchor='mt')
        with Image.open(BytesIO(assets[sample['asset']].data)) as swatch:
            left = x + (cell_w - swatch.width) // 2
            top = y + pad + label_height + gap + (max_h - swatch.height) // 2
            canvas.paste(swatch, (left, top))
            placements[sample['id']] = {
                'pixels': [left, top, left + swatch.width, top + swatch.height],
                'label': list(pen.textbbox(label, sample['id'], font=font, anchor='mt')),
            }
    with BytesIO() as buf:
        canvas.save(buf, format='PNG')
        return raster_from_bytes(buf.getvalue()), placements


def checked_assets(directory, items):
    assets = {}
    for item in items:
        data = (directory / item['asset']).read_bytes()
        if digest(data) != item['sha256']:
            raise ValueError(f"Frozen crop differs: {item['id']}")
        assets[item['asset']] = raster_from_bytes(data)
    return assets


def prepare(baseline, directory):
    truth, _ = load_registration(baseline)
    if len(truth['layers']) != 5:
        raise ValueError('This comparison requires the five registered baseline layers')
    directory.mkdir(parents=True, exist_ok=True)
    plan = {'baseline_sha256': digest((baseline/'ground-truth.json').read_bytes()),
            'baseline_results_sha256': digest((baseline/'results.json').read_bytes()),
            'prompt_sha256': digest(prompt_text().encode()), 'image_detail': None,
            'layers': [layer['id'] for layer in truth['layers']], 'catalogues': {}}
    checked_assets(baseline, truth['layers'])
    for key, group in truth['catalogues'].items():
        samples = group['samples']
        sheet, placements = draw_catalogue(samples, checked_assets(baseline, samples))
        filename = f'montage-{key}.png'
        with (directory/filename).open('xb') as f:
            f.write(sheet.data)
        plan['catalogues'][key] = {'file': filename, 'width': sheet.width, 'height': sheet.height,
                                   'sha256': digest(sheet.data), 'placements': placements}
    write_json(directory/'registration.json', plan)
    with (directory/'registration.sha256').open('x') as out:
        out.write(digest((directory/'registration.json').read_bytes())+'  registration.json\n')


def unique_fields(items):
    fields = dict(items)
    if len(fields) != len(items):
        raise ValueError('Duplicate JSON field')
    return fields


def decode_id(body, catalogue):
    answer = json.loads(content_from(body), object_pairs_hook=unique_fields)
    if not isinstance(answer, dict) or set(answer) != {'id', 'evidence'}:
        raise ValueError('Expected one JSON object with id and evidence')
    code = answer['id']
    if not isinstance(code, str) or code not in catalogue:
        raise ValueError('ID does not exactly match a swatch on this montage')
    if not isinstance(answer['evidence'], str) or not answer['evidence'].strip():
        raise ValueError('Missing visual evidence')
    return answer, catalogue[code]


def request_layer(client, directory, prompt, layer, target, legend_part, catalogue):
    tag = layer['id']
    result = {'layer': tag, 'actual_model': None, 'usage': None, 'http_status': None, 'valid': False}
    started = perf_counter()
    try:
        response = client.complete([{'role': 'user', 'content': [
            {'type': 'text', 'text': prompt}, client.image_part(target), legend_part]}])
    except httpx.RequestError as exc:
        result['elapsed_s'] = perf_counter() - started
        raw = scrub(str(exc), client.settings.base_url, client.settings.api_key.get_secret_value())
        result['error'] = raw
    else:
        result['elapsed_s'] = perf_counter() - started
        raw = scrub(response.text, client.settings.base_url, client.settings.api_key.get_secret_value())
        result['http_status'] = response.status_code
        try:
            body = json.loads(raw)
            if not isinstance(body, dict):
                raise ValueError('Invalid provider response envelope')
            result.update(actual_model=body.get('model'), usage=body.get('usage'))
            if not response.is_success:
                raise ValueError(json.dumps(body.get('error', body.get('detail', body)), ensure_ascii=False))
            choices = body.get('choices')
            if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
                raise ValueError('Missing response choice')
            message = choices[0].get('message')
            if not isinstance(message, dict):
                raise ValueError('Missing response message')
            result['reasoning_text_returned'] = bool(message.get('reasoning_content') or message.get('reasoning'))
            answer, swatch = decode_id(body, catalogue)
            result.update(valid=True, answer=answer, mapped_name=swatch['name'], mapped_base=swatch['base'])
        except (ValueError, KeyError, TypeError) as exc:
            result['error'] = str(exc)
    with (directory/f'response-{tag}.txt').open('x') as f:
        f.write(raw)
    write_json(directory/f'result-{tag}.json', result)
    return result


def run(baseline, directory, env_file):
    started = perf_counter()
    truth, _ = load_registration(baseline)
    raw_plan = (directory/'registration.json').read_bytes()
    stamp = digest(raw_plan)
    if stamp != (directory/'registration.sha256').read_text().split()[0]:
        raise ValueError('Montage registration changed')
    plan = json.loads(raw_plan)
    qa = json.loads((directory/'visual-qa.json').read_text())
    if not qa['approved'] or qa['registration_sha256'] != stamp:
        raise ValueError('Visual review does not cover these montages')
    prompt = prompt_text()
    if (digest(prompt.encode()) != plan['prompt_sha256']
            or digest((baseline/'ground-truth.json').read_bytes()) != plan['baseline_sha256']
            or digest((baseline/'results.json').read_bytes()) != plan['baseline_results_sha256']):
        raise ValueError('Inputs differ from the frozen comparison')
    layers = truth['layers']
    if len(layers) != 5 or [r['id'] for r in layers] != plan['layers']:
        raise ValueError('Expected the same five layers, in baseline order')
    if (directory/'request-ledger.json').exists():
        raise FileExistsError('This five-call series already started')
    sheets, targets, indices = {}, {}, {}
    prep = {'native_legends_s': {}, 'montage_s': {}, 'native_layers_s': {}}
    for family, group in truth['catalogues'].items():
        samples = group['samples']
        swatches, prep['native_legends_s'][family] = read_crops(group['source'], samples)
        start_sheet = perf_counter()
        sheet, positions = draw_catalogue(samples, swatches)
        prep['montage_s'][family] = perf_counter() - start_sheet
        entry = plan['catalogues'][family]
        if digest(sheet.data) != entry['sha256'] or positions != entry['placements']:
            raise ValueError(f'Montage differs from the visually reviewed image: {family}')
        sheets[family] = sheet
        indices[family] = {s['id']: s for s in samples}
    for layer in layers:
        crops, prep['native_layers_s'][layer['id']] = read_crops(layer['source'], [layer])
        targets[layer['id']] = crops[layer['asset']]
    settings = get_settings(env_file)
    if settings.temperature != 0 or settings.reasoning_effort != 'none' or settings.image_detail is not None:
        raise ValueError('Frozen provider settings do not match')
    write_json(directory/'request-ledger.json', {'authorized_posts': len(layers), 'target_first': True,
               'model': settings.model, 'reasoning_effort': settings.reasoning_effort, 'temperature': 0,
               'image_detail_sent': False, 'registration_sha256': stamp})
    api_started = perf_counter()
    with httpx.Client(headers={'Authorization': f'Bearer {settings.api_key.get_secret_value()}'},
                      timeout=settings.timeout_seconds, follow_redirects=False) as http:
        client = VisionClient(http, settings, sheets[layers[0]['family']], {})
        legend_parts = {family: client.image_part(sheet) for family, sheet in sheets.items()}
        results = [request_layer(client, directory, prompt, layer, targets[layer['id']],
                                 legend_parts[layer['family']], indices[layer['family']]) for layer in layers]
    api_wall = perf_counter() - api_started
    write_json(directory/'results.json', results)
    write_json(directory/'timing.json', {**prep, 'api_wall_s': api_wall,
                  'total_s': perf_counter()-started, 'sum_request_s': sum(r['elapsed_s'] for r in results)})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['prepare', 'run'])
    parser.add_argument('--baseline', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--env-file', type=Path)
    args = parser.parse_args()
    if args.stage == 'prepare':
        prepare(args.baseline, args.run_dir)
    elif args.env_file is not None:
        run(args.baseline, args.run_dir, args.env_file)
    else:
        parser.error('run requires --env-file')
