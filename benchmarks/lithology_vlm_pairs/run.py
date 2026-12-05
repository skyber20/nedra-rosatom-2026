"""Send a registered set of hatch pairs through the project Chat Completions adapter."""

import argparse
import json
import re
from hashlib import sha256
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import httpx
from dotenv import dotenv_values

from geovlm.config import Settings
from geovlm.extraction.client import VisionClient, content_from
from geovlm.extraction.images import raster_from_bytes

MODEL = 'deepseek-v4.1-flash-1017'
DISABLE_REASONING = 'none'


def load_registration(directory):
    frozen = directory/'ground-truth.json'
    data = frozen.read_bytes()
    expected = (directory/'ground-truth.sha256').read_text().split()[0]
    if sha256(data).hexdigest() != expected:
        raise ValueError('Ground truth has changed since registration')
    truth = json.loads(data)
    prompt = Path(__file__).with_name('prompt.txt').read_text().strip()
    if sha256(prompt.encode()).hexdigest() != truth['prompt_sha256']:
        raise ValueError('Prompt differs from the frozen prompt')
    return truth, prompt


def load_pairs(directory, pair_count=2):
    truth, prompt = load_registration(directory)
    assets = {}
    for name, metadata in truth['assets'].items():
        raw = (directory/name).read_bytes()
        if sha256(raw).hexdigest() != metadata['sha256']:
            raise ValueError(f'Crop changed after visual review: {name}')
        assets[name] = raster_from_bytes(raw)
    expected_ids = [f'{number:02d}' for number in range(1, pair_count + 1)]
    if [pair['id'] for pair in truth['cases']] != expected_ids:
        raise ValueError(f'Expected {pair_count} consecutively numbered pairs')
    return truth, assets, prompt


def get_settings(env_file):
    config = Settings.load(env_file, None, None)
    base = urlsplit(config.base_url)
    if config.model != MODEL or base.hostname != 'api.tf.selcloud.ru' or base.scheme != 'https':
        raise ValueError('This test requires the configured Token Factory DeepSeek V4.1 Flash 1017 endpoint')
    declared = dotenv_values(env_file, interpolate=False)
    if config.api_key is None or config.api_key.get_secret_value() != (declared.get('VLM_API_KEY') or '').strip():
        raise ValueError('The API key must be read from the specified project .env')
    return config.model_copy(update={'reasoning_effort': DISABLE_REASONING, 'image_detail': None})


def send_pair(client, prompt, reference, target):
    return client.complete([{'role': 'user', 'content': [
        {'type': 'text', 'text': prompt}, client.image_part(reference), client.image_part(target),
    ]}])


def scrub(text, endpoint, secret):
    text = text.replace(secret, '[REDACTED]').replace(endpoint, '[ENDPOINT]')
    text = re.sub(r'data:image/[\w.+-]+;base64,[A-Za-z0-9+/=]+', '[IMAGE]', text)
    return re.sub(r'https?://[^\s"\'<>]+', '[URL]', text)


def write_json(path, value):
    with path.open('x') as out:
        out.write(json.dumps(value, ensure_ascii=False, indent=2)+'\n')


def record_pair(client, directory, pair, prompt, reference, target):
    key = client.settings.api_key.get_secret_value()
    endpoint = client.settings.base_url
    tag = pair['id']
    record = {'id': tag, 'expected': pair['expected'], 'requested_model': client.settings.model,
              'reasoning_effort': client.settings.reasoning_effort, 'temperature': client.settings.temperature,
              'actual_model': None, 'usage': None, 'http_status': None}
    started = perf_counter()
    try:
        response = send_pair(client, prompt, reference, target)
    except httpx.RequestError as exc:
        raw = f'{type(exc).__name__}: {scrub(str(exc), endpoint, key)}'
        record.update(end_to_end_s=perf_counter()-started, error=raw)
    else:
        record.update(end_to_end_s=perf_counter()-started, http_status=response.status_code)
        raw = scrub(response.text, endpoint, key)
        try:
            body = json.loads(raw)
        except json.JSONDecodeError:
            body = {}
        if not isinstance(body, dict):
            body = {}
        record.update(actual_model=body.get('model'), usage=body.get('usage'))
        choices = body.get('choices') or [{}]
        message = choices[0].get('message') or {}
        record['reasoning_text_returned'] = bool(message.get('reasoning_content') or message.get('reasoning'))
        if response.is_success:
            try:
                value = json.loads(content_from(body))
                if (not isinstance(value, dict) or value.get('match') not in ('yes', 'no', 'unclear')
                        or not isinstance(value.get('evidence'), str) or not value['evidence'].strip()):
                    raise ValueError('Unexpected pair response schema')
            except ValueError as exc:
                record['error'] = str(exc)
            else:
                expected = pair['expected']
                record.update(answer=value, correct=None if expected is None else value['match'] == expected)
        else:
            record['error'] = body.get('error', body.get('detail', raw))
    (directory/f'response-{tag}.txt').write_text(raw)
    write_json(directory/f'result-{tag}.json', record)
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--env-file', required=True, type=Path)
    parser.add_argument('--run-dir', required=True, type=Path)
    parser.add_argument('--pair-count', type=int, choices=(2, 10), default=2)
    args = parser.parse_args()
    truth, assets, prompt = load_pairs(args.run_dir, args.pair_count)
    pairs = [(pair, assets[pair['reference']], assets[pair.get('target', truth.get('target'))])
             for pair in truth['cases']]
    settings = get_settings(args.env_file)
    headers = {'Authorization': f'Bearer {settings.api_key.get_secret_value()}'}
    write_json(args.run_dir/'request-ledger.json', {'authorized_posts': args.pair_count, 'reference_first': True,
                                                    'model': settings.model, 'reasoning_effort': settings.reasoning_effort})
    started = perf_counter()
    with httpx.Client(headers=headers, timeout=settings.timeout_seconds, follow_redirects=False) as http:
        client = VisionClient(http, settings, pairs[0][1], {})
        results = [record_pair(client, args.run_dir, pair, prompt, reference, target)
                   for pair, reference, target in pairs]
    wall_s = perf_counter() - started
    write_json(args.run_dir/'results.json', results)
    write_json(args.run_dir/'timing.json', {'batch_wall_s': wall_s,
                                          'sum_request_s': sum(row['end_to_end_s'] for row in results)})
    print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
