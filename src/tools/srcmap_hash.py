# -*- coding: utf-8 -*-
"""csf-srcmap：用内容哈希比对 zip 与工作区，给出准确的固定状态。"""
import hashlib
import os
import sys
import zipfile

sys.stdout.reconfigure(encoding="utf-8")
WS = r"D:\LeStoreDownload\DSHarness_workspace"
ZIP = os.path.join(WS, "csf_agents_src.zip")
A_DIRS = ["agents", "sec", "cytofm_helper", "tools", "ibot_min"]
ROOT_FILES = ["requirements.txt", "源码汇总.md", "锚点_CSF.md"]
SKIP_EXT = {".pt", ".pth", ".npz", ".pyc"}


def sha(b):
    return hashlib.sha256(b).hexdigest()


z = zipfile.ZipFile(ZIP)
zmap = {}
for n in z.namelist():
    if n.endswith("/"):
        continue
    zmap[n] = sha(z.read(n))
print(f"zip: {len(zmap)} 个文件（{os.path.getsize(ZIP)/1024:.0f} KB）")

ws_map = {}
for rf in ROOT_FILES:
    rp = os.path.join(WS, rf)
    if os.path.isfile(rp):
        ws_map[rf] = sha(open(rp, "rb").read())
for d in A_DIRS:
    root = os.path.join(WS, d)
    if not os.path.isdir(root):
        continue
    for r, dirs, names in os.walk(root):
        dirs[:] = [x for x in dirs if x != "__pycache__"]
        for n in names:
            if os.path.splitext(n)[1].lower() in SKIP_EXT:
                continue
            p = os.path.join(r, n)
            rel = os.path.relpath(p, WS).replace("\\", "/")
            ws_map[rel] = sha(open(p, "rb").read())

same, only_ws, only_zip, diff = [], [], [], []
for k in sorted(set(zmap) | set(ws_map)):
    if k in zmap and k in ws_map:
        (same if zmap[k] == ws_map[k] else diff).append(k)
    elif k in ws_map:
        only_ws.append(k)
    else:
        only_zip.append(k)

print(f"一致 {len(same)}  |  工作区新增 {len(only_ws)}  |  "
      f"仅存于 zip {len(only_zip)}  |  内容不同 {len(diff)}")
if only_ws:
    print("\n[工作区新增，未入包]")
    for k in only_ws:
        print("  +", k)
if diff:
    print("\n[内容已改，包内是旧版]")
    for k in diff:
        print("  ~", k)
if only_zip:
    print("\n[仅存于 zip（工作区已无）]")
    for k in only_zip:
        print("  -", k)

# 根目录一次性脚本
print("\n[根目录下划线脚本]")
for n in sorted(os.listdir(WS)):
    if n.startswith("_") and n.endswith(".py"):
        p = os.path.join(WS, n)
        inn = "zip 内有" if ("tools/" + n) in zmap else "**不在 zip**"
        print(f"  {n:<20}{os.path.getsize(p)/1024:6.1f} KB   {inn}")

print("\n[临时目录]")
for d in ("_pkg", "_stub_timm", "_restore"):
    p = os.path.join(WS, d)
    print(f"  {d:<12}{'存在' if os.path.isdir(p) else '无'}")
