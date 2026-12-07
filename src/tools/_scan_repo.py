# -*- coding: utf-8 -*-
import pymupdf, re, sys, os
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
paths = [
 r"E:/脑脊液2026-已整理/ob_CSF/ob_CSF/Su/renewal_v4/Adaptive_Label_Refinement_for_CSF_Cytology__A_Large_Scale_Dataset_and_Noise_Robust_Detection_Framework.pdf",
 r"D:/LeStoreDownload/DSHarness_workspace/CSF_MDPI_submission/original_conference_version.pdf",
]
for p in paths:
    if not os.path.exists(p):
        print("missing:", p); continue
    d = pymupdf.open(p)
    txt = "".join(pg.get_text() for pg in d)
    urls = set(re.findall(r"https?://[^\s\)\]\}，。]+", txt))
    gh = [u for u in urls if "github" in u.lower() or "gitlab" in u.lower()]
    print("\n==", os.path.basename(p), "pages", d.page_count)
    print("  github:", gh if gh else "无")
    print("  urls:", sorted(urls)[:6])
