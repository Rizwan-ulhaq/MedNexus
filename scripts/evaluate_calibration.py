"""Evaluate calibration and conformal prediction for all modalities.

Usage: python scripts/evaluate_calibration.py [data_dir] [mri_data_dir]
The optional second argument points the MRI task at an alternate data
root (used when the installed MRI artifact was trained against one).
"""
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from mednexus.evaluate_calibration import main

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None,
         sys.argv[2] if len(sys.argv) > 2 else None)
