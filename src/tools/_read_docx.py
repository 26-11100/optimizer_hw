# -*- coding: utf-8 -*-
import sys, re, zipfile
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
p = r"C:\Users\lsr11\.dsh\attachments\v1\files\ba\bae5af0e0bdd3adc9a70024f38de85a89353869cd61df11f144f572a9893aaba\CSF_MultiAgent_DAGCL_方案描述_CytoFM版_合章版.docx"
z = zipfile.ZipFile(p)
xml = z.read("word/document.xml").decode("utf-8")
# 段落切分
paras = re.findall(r"<w:p[ >].*?</w:p>", xml, re.S)
out = []
for pa in paras:
    txt = "".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", pa, re.S))
    txt = re.sub(r"<[^>]+>", "", txt).strip()
    if txt:
        style = re.search(r'w:val="(Heading\d|Title|[^"]*)"', pa)
        out.append(txt)
print("段落数:", len(out))
print("="*60)
# 打印所有可能是标题的行（短、带编号）与正文前若干
for t in out[:120]:
    print(t[:110])
