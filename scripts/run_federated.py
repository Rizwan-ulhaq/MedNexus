"""Run the federated training simulation and the centralised comparison."""
import os
import sys

sys.path.insert(0, os.path.normpath(os.path.join(os.path.dirname(__file__), "..")))

from mednexus.federated.run_federated import main

if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else None)
