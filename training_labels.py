"""Compatibility entry point; implementation lives in src/hpml/training_labels.py."""
import sys
from src.hpml import training_labels as _implementation

if __name__ == "__main__":
    _implementation.main()
else:
    # Share globals so existing imports and unittest.mock patches keep working.
    sys.modules[__name__] = _implementation
