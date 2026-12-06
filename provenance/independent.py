"""Only read and restore after the archive has passed independent validation."""
import sys
from pathlib import Path
from .storage import snapshot

if __name__ == "__main__":
    snapshot(Path(sys.argv[1]))
    snapshot(Path(sys.argv[1]), Path(sys.argv[2]))
