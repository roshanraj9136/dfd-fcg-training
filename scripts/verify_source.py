"""Check extraction integrity and syntax; does not import models or train."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
origin = json.loads((root / "ORIGIN.json").read_text(encoding="utf-8"))
for name, expected in origin["copied_files_sha256"].items():
    actual = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if actual != expected:
        raise SystemExit(f"Source differs from recorded extraction: {name}")
count = 0
for path in root.rglob("*.py"):
    compile(path.read_text(encoding="utf-8"), str(path), "exec")
    count += 1
print(f"Verified {len(origin['copied_files_sha256'])} extracted files; {count} Python files compile.")
