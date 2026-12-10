#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公共文档纪律检查（public-doc discipline lint）。

规则：本仓库为公开仓库——除 docs/更新日志.md（裁定记录唯一归所）与
docs/星辰直播_数据配比实录归档.md（第三方口述引语，"用户"=讲者产品语境）外，
任何被跟踪文本文件不得包含个人裁定归属语（"用户裁定/用户原话/应用户"等）；
裁定原文、决策过程与对话语体只进更新日志。

用法：
  python3 scripts/public_doc_lint.py            # 硬违规即 exit 1
  python3 scripts/public_doc_lint.py -v         # 附带列出其余 "用户/你" 指称供人工复核
pre-commit 钩子（.git/hooks/pre-commit）默认调用本脚本；违规提交被阻断。
"""
import re
import subprocess
import sys

EXEMPT_FILES = {
    "docs/更新日志.md",                 # 裁定记录唯一归所
    "docs/星辰直播_数据配比实录归档.md",  # 第三方口述引语档案
}

# 硬违规：个人裁定归属语 / 裁定过程语（日期+裁定）
HARD = re.compile(
    r"用户(裁定|裁决|原话|口径|指正|纠正|反馈|追问|指令|批准|点名|指定|投喂|见|说|问|答|亲|"
    r"认可|提出|质询|补充|双重|指出|判断|决策|新增|重定|标记裁定)|应用户|您|终裁权|"
    r"\d{2}-\d{2}[^，。）]{0,8}裁定|\d{4}-\d{2}-\d{2}[^，。）]{0,8}裁定"
)
# 提示级（-v 时列出）：其余 "用户/你" 指称——多数为项目场景指称（用户场景/用户管线），新增时人工过目
SOFT = re.compile(r"用户|你")


def tracked_files():
    out = subprocess.run(
        ["git", "ls-files"], capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [f for f in out if f.endswith((".md", ".txt", ".sh", ".py"))]


def main():
    verbose = "-v" in sys.argv[1:]
    fails, softs = [], []
    for fn in tracked_files():
        if fn in EXEMPT_FILES or fn.startswith("scripts/"):
            continue
        try:
            text = open(fn, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if HARD.search(line):
                fails.append(f"{fn}:{i}: {line.strip()[:100]}")
            elif verbose and SOFT.search(line):
                softs.append(f"{fn}:{i}: {line.strip()[:100]}")
    for f in fails:
        print(f"HARD-FAIL {f}")
    for s in softs:
        print(f"REVIEW   {s}")
    print(f"-- hard-fail={len(fails)} review={len(softs)}"
          f"（裁定语只进 docs/更新日志.md）")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
