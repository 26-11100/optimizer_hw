# -*- coding: utf-8 -*-
import sys, os, re
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pymupdf
base = r"C:\Users\lsr11\.dsh\attachments\v1\files"
paths = {
 "Med-VRAgent (EMNLP2025)": base + r"\98\98e444ae697abe865e0b7eb34ebe8f99c9af7a698ebc7bed3c5d8a3ee80f1812\(EMNLP2025)Med-VRAgent.pdf",
 "CARE (ICLR2026)":         base + r"\48\487ffa59cfa6761cfe69cb7edf569419259277d3f01b4cbb59e451503711ed49\(ICLR2026)CARE.pdf",
 "MedAgent-Pro (ICLR2026)": base + r"\5e\5e535eff99a5a55b52ed42033f1235573e8ed40a05ba09974efed282aa2e1e44\(ICLR2026)medagent pro.pdf",
 "ClinSeekAgent (ICML2026)":base + r"\3b\3bfe09a738cb5b9d85c108de04bee62d5ce9824b2451a5573a7afdf5011be6f1\(ICML2026)clinseekagent.pdf",
 "MDagents (NeurIPS2024)":  base + r"\59\596c5dbc485d70fea3cb39eef77e27e81a4cb34088c0eaa8ec1cc27c2531362b\(Neurips2024)MDagents.pdf",
 "MARCH (ACL WS2026)":      base + r"\9c\9c75450889f59797732fb8e7bb108dbbc3e776377660c3a56822744a218f5c88\(ACL workshop2026)MARCH.pdf",
}
for name, p in paths.items():
    if not os.path.exists(p):
        print("MISSING", name); continue
    d = pymupdf.open(p)
    t1 = d[0].get_text()
    t1 = re.sub(r"\n{2,}", "\n", t1)
    print("\n" + "#"*70)
    print("##", name, "| pages", d.page_count)
    print(t1[:1500].strip())
