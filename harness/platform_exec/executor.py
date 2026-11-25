"""兼容别名 → autosubmit.platform（稳定层）。"""
import sys

import autosubmit.platform as _impl

sys.modules[__name__] = _impl
