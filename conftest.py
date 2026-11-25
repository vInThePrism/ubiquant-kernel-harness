import sys
from pathlib import Path

# Vendored ForgeKernel modules import as `forgekernel.*` (vendor/forgekernel/UPSTREAM.md).
sys.path.insert(0, str(Path(__file__).resolve().parent / "vendor/forgekernel/src"))

import os
os.environ.setdefault("HARNESS_NO_REFS", "1")  # 测试不联网拉参考 kernel
