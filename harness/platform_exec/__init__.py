"""兼容入口：平台执行器已移到稳定层 autosubmit/（见 autosubmit/CONTRACT.md）。新代码请直接用 autosubmit。"""
from autosubmit.parsers import (parse_problem_url, parse_base_score, detect_status, parse_run_panel,  # noqa: F401
                                parse_submission_detail, parse_submission_id, parse_submission_list_item)
