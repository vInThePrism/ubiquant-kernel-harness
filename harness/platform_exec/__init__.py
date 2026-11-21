"""官方平台执行器（B 轨）。解析器可单独导入；执行器依赖 playwright（延迟导入）。"""
from .parsers import (detect_status, parse_run_panel, parse_submission_detail,  # noqa: F401
                      parse_submission_id, parse_submission_list_item)
