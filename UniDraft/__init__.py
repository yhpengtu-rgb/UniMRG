"""V8 U shared draft, reusing this repository's native Harmon implementation."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
for path in (ROOT / 'Harmon', ROOT / 'Harmon/scripts'):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
