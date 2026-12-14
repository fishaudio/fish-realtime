"""tau-Voice 2.0's benchmark worker (``python -m tau2.runner.worker``) with the patches installed first."""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import patches  # noqa: E402

patches.prepare_environment()
patches.install("2.0")

from tau2.runner import worker  # noqa: E402

sys.exit(worker.main(sys.argv[1:]))
