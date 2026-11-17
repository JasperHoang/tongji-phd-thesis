from pathlib import Path
import json,hashlib,sys
root=Path(__file__).resolve().parents[1]
manifest=json.loads((root/'07_核验与来源/file_manifest.json').read_text('utf-8'))
bad=[]
for row in manifest:
 p=root/row['path']
 if not p.is_file() or p.stat().st_size!=row['bytes'] or hashlib.sha256(p.read_bytes()).hexdigest()!=row['sha256']:bad.append(row['path'])
print(f"Checked {len(manifest)} files; mismatches: {len(bad)}")
if bad:print('\n'.join(bad));sys.exit(1)
