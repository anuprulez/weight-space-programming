"""Assemble the actual runtime instructions and record their provenance."""
import hashlib
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def load_instructions(task):
    if task not in ('classification', 'regression'):
        raise ValueError('Unknown prompt task')
    paths = ['prompts/agent_system.txt', 'prompts/rules_kv.md', f'prompts/{task}.md']
    blocks, files = [], []
    for relative in paths:
        raw = (ROOT / relative).read_bytes()
        blocks.append(raw.decode('utf-8').strip())
        files.append({'path': relative, 'sha256': hashlib.sha256(raw).hexdigest()})
    system = '\n\n'.join(blocks)
    return system, {'files': files, 'system_prompt': system}
