import asyncio
import importlib.util
import json
import logging
import os
from pathlib import Path

os.environ['PYTHON_DOTENV_DISABLED'] = '1'
logging.disable(logging.CRITICAL)

def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

async def main():
    plan = json.loads(Path('/reports/pilot-plan-approved-2026-11-21.json').read_text())
    continuation = load('api_final_continuation', 'release470_continue.py')
    original_loader = continuation.load_file
    def reviewed_loader(name, filename):
        if filename == 'release470_owner_guard.py':
            return load(name, 'release470_owner_guard_20261204.py')
        return original_loader(name, filename)
    continuation.load_file = reviewed_loader
    ledger = continuation.connect_fix(plan, probe=True)
    helper = load('api_final_helper', 'release470_faq_api.py')
    manifest = Path('/reports/faq-api-records-20261210-final.json')
    receipt = Path('/reports/faq-api-result-20261210-final.json')
    if manifest.exists() or receipt.exists():
        raise RuntimeError('Run already exists')
    result = {'transport': 'native ASGI API, authenticated; no Telegram', 'completed': False, 'steps': [], 'budget_before': ledger.store.snapshot()}
    original_call = helper.api_call
    async def verified_call(app, method, path, body=None, token=''):
        status, response = await original_call(app, method, path, body, token)
        if path.startswith('/api/v1/faq') and method in ('POST', 'PUT') and status in (200, 201):
            read_status, data = await original_call(app, 'GET', '/api/v1/faq', token=token)
            matches = [item for item in data.get('items', []) if item['question'] == body['question']]
            passed = read_status == 200 and len(matches) == 1 and all(matches[0][key] == body[key] for key in ('question', 'answer', 'aliases'))
            result['steps'].append({'write_status': status, 'read_status': read_status, 'version': 1 if method == 'POST' else 2, 'read_matches': passed})
            if not passed:
                raise RuntimeError('Read after write differs')
        return status, response
    helper.api_call = verified_call
    app = continuation.faq_application()
    try:
        result['create'] = await helper.operate('create', manifest_path=manifest, application=app)
        result['update'] = await helper.operate('update', manifest_path=manifest, application=app)
        if not result['update']['api_cache_matches_new_answer_without_reload']:
            raise RuntimeError('API cache stale')
        result['completed'] = True
    finally:
        if manifest.exists() and json.loads(manifest.read_text()).get('faq_id'):
            result['cleanup'] = await helper.operate('cleanup', manifest_path=manifest, application=app)
        result['budget_after'] = ledger.store.snapshot()
        receipt.write_text(json.dumps(result, indent=2))
        print(json.dumps(result))
    if not result['completed']:
        raise RuntimeError('Incomplete')

asyncio.run(main())
