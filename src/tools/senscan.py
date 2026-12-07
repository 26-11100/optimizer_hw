# -*- coding: utf-8 -*-
"""扫描仓库中的敏感信息：IP、端口、SSH、绝对路径、令牌、证件号等。"""
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
REPO = r"D:\repo\optimizer_hw"

PATTERNS = [
    ("IPv4",        r"\b(?:\d{1,3}\.){3}\d{1,3}\b"),
    ("SSH 命令",     r"ssh\s+-?\S*\s*\S*@[\w.\-]+"),
    ("邮箱",         r"[\w.\-]+@[\w\-]+\.[a-z]{2,}"),
    ("Windows 用户路径", r"[A-Za-z]:\\\\?Users\\\\?[^\\\\\s\"']+"),
    ("服务器路径",    r"/(?:data|home|mnt|opt)/[\w.\-/]+"),
    ("GitHub 令牌",  r"gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}"),
    ("云厂商密钥",    r"AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}"),
    ("口令赋值",      r"(?i)(password|passwd|pwd|secret|api[_-]?key|token)\s*[:=]\s*\S+"),
    ("手机号",        r"(?<!\d)1[3-9]\d{9}(?!\d)"),
    ("身份证号",      r"(?<!\d)\d{17}[\dXx](?!\d)"),
    ("学号",          r"(?<!\d)2025\d{6}(?!\d)"),
    ("内部域名",      r"[\w\-]+\.(?:local|internal|lan)\b"),
]
SKIP_EXT = {".png", ".jpg", ".jpeg", ".gif", ".zip", ".pt", ".pth", ".npz", ".docx", ".pdf"}

hits = {}
for root, dirs, names in os.walk(REPO):
    dirs[:] = [d for d in dirs if d != ".git"]
    for n in names:
        if os.path.splitext(n)[1].lower() in SKIP_EXT:
            continue
        p = os.path.join(root, n)
        try:
            lines = open(p, encoding="utf-8", errors="ignore").read().splitlines()
        except Exception:
            continue
        for i, ln in enumerate(lines, 1):
            for label, pat in PATTERNS:
                for m in re.finditer(pat, ln):
                    key = (os.path.relpath(p, REPO), label)
                    hits.setdefault(key, []).append((i, m.group(0)[:60]))

print("=" * 78)
print("敏感信息扫描")
print("=" * 78)
for (rel, label), items in sorted(hits.items()):
    uniq = []
    for ln, txt in items:
        if (ln, txt) not in uniq:
            uniq.append((ln, txt))
    print(f"\n[{label}]  {rel}  ({len(uniq)} 处)")
    for ln, txt in uniq[:6]:
        print(f"   L{ln:<5} {txt}")
    if len(uniq) > 6:
        print(f"   … 另有 {len(uniq)-6} 处")
print("\n" + "=" * 78)
print(f"合计 {sum(len(v) for v in hits.values())} 处命中，涉及 {len(set(k[0] for k in hits))} 个文件")
