import sys
from pathlib import Path

# Vendored ForgeKernel modules import as `forgekernel.*` (vendor/forgekernel/UPSTREAM.md).
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor/forgekernel/src"))
