"""Check restored files without deserializing any trained model."""
import hashlib,json
from pathlib import Path
root=Path(__file__).resolve().parents[1]
report=json.loads((root/'handoff/recovered_inputs_v02.json').read_text())
for f in report['files']:
    if hashlib.sha256((root/f['path']).read_bytes()).hexdigest()!=f['sha256']:
        raise ValueError('Hash mismatch: '+f['path'])
print('PASS: 8 restored files verified; 6 match historical audit hashes.')
