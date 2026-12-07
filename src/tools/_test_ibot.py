import sys
sys.path.insert(0, r"D:\LeStoreDownload\DSHarness_workspace\_stub_timm")
sys.path.insert(0, r"D:\LeStoreDownload\DSHarness_workspace\ibot_min")
from models import vit_base
m = vit_base(patch_size=16)
n = sum(p.numel() for p in m.parameters())
print("vit_base params: %.2f M" % (n/1e6))
print("embed_dim:", m.embed_dim, "depth:", len(m.blocks), "patch:", m.patch_embed.patch_size)
print("IMPORT OK")
