"""Train the imaging branch (hybrid CNN-Transformer and baselines)."""
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from mednexus.train.train_imaging import main

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
