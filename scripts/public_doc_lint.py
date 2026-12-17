#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""公开仓库表述规范检查（public-repo neutrality lint）。

规则（2026-12-16 确立，详见 docs/公开表述规范.md）：本仓库为公开仓库，
全部被跟踪文本文件（含 docs/更新日志.md，**无文件豁免**）必须使用中性专业表述——
  ① 不含个人逐字引语（"原话"标记与归属语同现、归属动词+引号引语）；
  ② 不含个人裁定归属语（"用户裁定/应用户/用户指出"等）；
  ③ 项目场景指称统一用"本项目/本库/目标场景"，不使用"用户"
     （第三方产品语境与账号名义除外，见 ALLOW_USER）；
  ④ 第三方引语（论文/讲者/厂商卡片）与技术术语中的"用户"不受限。

用法：
  python3 scripts/public_doc_lint.py            # 硬违规即 exit 1
  python3 scripts/public_doc_lint.py -v         # 附带列出第二人称等提示项
pre-commit 钩子（.git/hooks/pre-commit）默认调用本脚本；违规提交被阻断。

历史注记：2026-12-10 落成时曾对更新日志做全文件豁免，且文件发现因
core.quotePath 转义中文路径而漏扫（75 个跟踪文件实际只扫到 2 个），
"杜绝机制"长期空转；2026-12-16 两处缺陷一并修复。
"""
import re
import subprocess
import sys

# 允许保留"用户"的第三方语境（产品语境/讲者语境/账号名义）
ALLOW_USER = (
    "用户 `InfiXAI`",   # GitHub 账号名义
    "行业用户",          # 讲者口述中的行业语境
    "用户 prompt",       # 产品语境（loss mask 口径）
    "用户反馈",          # 讲者产品语境
    "用户模拟器",        # RL/agent 领域技术术语（user simulator）
)

# ① 个人逐字引语
VERBATIM = re.compile(
    r"用户[^。\n]{0,20}原话|原话[^。\n]{0,12}(用户|裁定)|"
    r"(裁定|口径|批判|质询|追问|指令|反馈|要求|认可|批准|口述|指出|纠正|澄清|重申|点破|理由|意见)[（(]?原话|"
    r"(用户|应用户|经用户)[^。\n]{0,3}(问|说|指出|指正|裁定|裁决|口径|指令|反馈|要求|认可|批准|口述|"
    r"批判|质询|质问|质疑|追问|纠正|澄清|重申|点破|理由|意见|判断|决策|观察|指定|点名|提出|补充|"
    r"反对|选|答|见|批评|建议|强调|明确|提醒|承认|拒绝|同意|确认)[：:（(]?[^。\n]{0,3}\"|"
    r"(用户|应用户|经用户)[：:（(]?\""
)
# ② 个人裁定归属语（核心：人称归属）
ATTRIBUTION = re.compile(
    r"用户(裁定|裁决|原话|口径|指正|纠正|反馈|追问|指令|批准|点名|指定|投喂|见|说|问|答|亲|"
    r"认可|提出|质询|补充|双重|指出|判断|决策|新增|重定|标记裁定|观察|口述|澄清|重申|批判|点破|"
    r"理由|意见|建议|强调|明确|提醒|承认|拒绝|同意|确认|批评|质疑|质问|三连|二问|两点|四点|三点|"
    r"二次|三次|两处|两问|四轮|续)|应用户|经用户|终裁权"
)
# ②b 日期+裁定过程标注（括号内注释形态；更新日志条目抬头自带日期，属结构性用法不算）
ATTRIBUTION_DATE = re.compile(
    r"(?<!\d)(?:0?[1-9]|1[0-2])-(?:0?[1-9]|[12][0-9]|3[01])[^）)\n]{0,8}裁定"
)
ENTRY_HEADER = re.compile(r"^\s*[-*]\s*\*\*\d{4}-\d{2}-\d{2}")
# ③ 场景指称中的"用户"（先剥离 ALLOW_USER 再匹配）
USER_WORD = re.compile(r"用户")
# 提示级（-v 时列出）：第二人称残留
SOFT = re.compile(r"你")


# 规范文档本身需写出被禁词形，故豁免（与 scripts/ 同理）
SPEC_DOCS = {"docs/公开表述规范.md"}


def tracked_files():
    # core.quotePath=false：中文文件名默认被 git 转义成带引号的八进制路径，
    # 会让后缀过滤漏掉绝大多数文档
    out = subprocess.run(
        ["git", "-c", "core.quotePath=false", "ls-files"],
        capture_output=True, text=True, check=True,
    ).stdout.splitlines()
    return [f for f in out if f.endswith((".md", ".txt", ".sh", ".py"))]


def scan_line(line):
    """返回 (违规类别, 匹配片段) 或 None。"""
    stripped = line
    for a in ALLOW_USER:
        stripped = stripped.replace(a, "\x00")
    hit = VERBATIM.search(stripped)
    if hit:
        return "原话", hit.group(0)
    hit = ATTRIBUTION.search(stripped)
    if hit:
        return "归属语", hit.group(0)
    if not ENTRY_HEADER.match(line):
        hit = ATTRIBUTION_DATE.search(stripped)
        if hit:
            return "过程标注", hit.group(0)
    if USER_WORD.search(stripped):
        return "场景指称", "用户"
    return None


def main():
    verbose = "-v" in sys.argv[1:]
    fails, softs = [], []
    for fn in tracked_files():
        if fn.startswith("scripts/") or fn in SPEC_DOCS:
            continue
        try:
            text = open(fn, encoding="utf-8").read()
        except (UnicodeDecodeError, OSError):
            continue
        for i, line in enumerate(text.splitlines(), 1):
            res = scan_line(line)
            if res:
                kind, frag = res
                fails.append(f"{fn}:{i}: [{kind}] {frag!r} | {line.strip()[:80]}")
            elif verbose and SOFT.search(line):
                softs.append(f"{fn}:{i}: {line.strip()[:100]}")
    for f in fails:
        print(f"HARD-FAIL {f}")
    for s in softs:
        print(f"REVIEW   {s}")
    print(f"-- hard-fail={len(fails)} review={len(softs)}"
          f"（公开仓库中性表述规范：全库无豁免，见 docs/公开表述规范.md）")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
