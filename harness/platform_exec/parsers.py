"""兼容别名 → autosubmit.parsers（稳定层）。"""
import sys

import autosubmit.parsers as _impl

sys.modules[__name__] = _impl
