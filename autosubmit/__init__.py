"""稳定的自动提交层：登录、找题、抓题面、提交/读成绩、名额硬上限、多题调度。

不 import 实现层（harness/）的任何代码；对实现层的调用只经 hooks.toml 里的三条命令。
改这里需要同时改 CONTRACT.md 并跑 tests/test_autosubmit_contract.py。
"""
CONTRACT_VERSION = 1
