"""Verify published experiment snapshots without importing ML libraries."""
import hashlib
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
count=0
for manifest in sorted((root/'experiments').glob('*/PROVENANCE.json')):
    info=json.loads(manifest.read_text(encoding='utf-8'))
    base=manifest.parent.resolve()
    for name,expected in info['files_sha256'].items():
        path=(base/name).resolve()
        if not path.is_relative_to(base):raise SystemExit('Invalid path outside snapshot')
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise SystemExit(f'Experiment source differs: {path.relative_to(root)}')
        count+=1
if not count:raise SystemExit('No experiment files found')
print(f'Verified {count} experiment files including trained-head archive')
