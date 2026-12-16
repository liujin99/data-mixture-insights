#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公共文档纪律检查（public-doc discipline lint）。

规则：本仓库为公开仓库——
① 除 docs/更新日志.md（裁定记录唯一归所）与 docs/星辰直播_数据配比实录归档.md
（第三方口述引语，"用户"=讲者产品语境）外，任何被跟踪文本文件不得包含个人裁定
归属语（"用户裁定/应用户"等）；
② **维护者原话（逐字引语）全库禁止**，更新日志亦不豁免——公开仓库不留个人原话，
裁定只以中性转述记录（2026-12-16 确立）。第三方原话（论文/讲者/厂商卡片）不受限。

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
# 硬违规（无豁免，含更新日志）：维护者逐字原话
# 判据=引语与"用户/裁定/问/口径/指令…"等归属语同现；第三方原话（论文/讲者）无归属语前缀故不受限
VERBATIM = re.compile(
    # ① "原话"标记与归属语同现
    r"用户[^。\n]{0,20}原话|原话[^。\n]{0,12}(用户|裁定)|"
    r"(裁定|口径|批判|质询|追问|指令|反馈|要求|认可|批准|口述|指出|纠正|澄清|重申|点破|理由|意见)[（(]?原话|"
    # ② 归属动词紧邻"用户"（≤3 字间隔）+ 逐字引语（引语前 ≤3 字）
    r"(用户|应用户|经用户)[^。\n]{0,3}(问|说|指出|指正|裁定|裁决|口径|指令|反馈|要求|认可|批准|口述|"
    r"批判|质询|质问|质疑|追问|纠正|澄清|重申|点破|理由|意见|判断|决策|观察|指定|点名|提出|补充|"
    r"反对|选|答|见|批评|建议|强调|明确|提醒|承认|拒绝|同意|确认)[：:（(]?[^。\n]{0,3}\"|"
    # ③ 无动词的直接引语（用户"…"）
    r"(用户|应用户|经用户)[：:（(]?\""
)
# 提示级（-v 时列出）：其余 "用户/你" 指称——多数为项目场景指称（用户场景/用户管线），新增时人工过目
SOFT = re.compile(r"用户|你")


def tracked_files():
    # core.quotePath=false：中文文件名默认被 git 转义成带引号的八进制路径，
    # 会让下面的后缀过滤漏掉绝大多数文档（2026-12-16 修复前只扫到 2 个文件）
    out = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files"],
        capture_output=True, text=True, check=True
    ).stdout.splitlines()
    return [f for f in out if f.endswith((".md", ".txt", ".sh", ".py"))]


def main():
    verbose = "-v" in sys.argv[1:]
    fails, softs = [], []
    for fn in tracked_files():
        if fn.startswith("scripts/"):
            continue
        try:
            text = open(fn, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            if VERBATIM.search(line):
                fails.append(f"{fn}:{i}: [原话] {line.strip()[:100]}")
            elif fn not in EXEMPT_FILES and HARD.search(line):
                fails.append(f"{fn}:{i}: {line.strip()[:100]}")
            elif verbose and SOFT.search(line):
                softs.append(f"{fn}:{i}: {line.strip()[:100]}")
    for f in fails:
        print(f"HARD-FAIL {f}")
    for s in softs:
        print(f"REVIEW   {s}")
    print(f"-- hard-fail={len(fails)} review={len(softs)}"
          f"（裁定归属语只进 docs/更新日志.md；维护者原话全库禁止）")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
