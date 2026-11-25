"""兼容入口：python -m harness.platform_exec ... 等同于 python -m autosubmit ..."""
import sys

import autosubmit.cli as _impl

if __name__ == "__main__":
    sys.exit(_impl.main())
sys.modules[__name__] = _impl
