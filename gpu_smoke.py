"""Compatibility entry point; implementation lives in src/hpml/gpu_smoke.py."""
import sys
from src.hpml import gpu_smoke as _implementation

if __name__ == "__main__":
    raise SystemExit(_implementation.main())
else:
    # Share globals so existing imports and unittest.mock patches keep working.
    sys.modules[__name__] = _implementation
