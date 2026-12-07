# -*- coding: utf-8 -*-
"""CytoFM 权重加载（照搬官方 notebook 做法）"""
import sys, os, torch

IBOT_PATH = os.environ.get("IBOT_PATH", "/data/zhangyan/ibot_min")
WEIGHTS   = os.environ.get("CYTOFM_WEIGHTS", "/data/zhangyan/cytofm_weights.pth")
sys.path.insert(0, IBOT_PATH)   # 放最前，避免同名的 utils 被顶掉


def build_cytofm(device="cuda", weights=None):
    from models import vit_base
    w = weights or WEIGHTS
    # torch>=2.6 默认 weights_only=True，iBOT 检查点里含 numpy 标量，必须显式关闭
    try:
        ck = torch.load(w, map_location="cpu", weights_only=False)
    except TypeError:
        ck = torch.load(w, map_location="cpu")
    assert "teacher" in ck, "checkpoint has no 'teacher' key"
    sd, hit = {}, 0
    for k, v in ck["teacher"].items():
        if k.startswith("backbone"):
            sd[k[9:]] = v; hit += 1
        elif k.startswith("module.backbone"):
            sd[k[16:]] = v; hit += 1
    print("[i] backbone params:", hit)
    vit = vit_base(patch_size=16)
    vit.load_state_dict(sd, strict=True)
    vit = vit.to(device).eval()
    for p in vit.parameters():
        p.requires_grad = False
    return vit


@torch.no_grad()
def encode(vit, x, use_cls_token=False):
    out = vit(x)
    if isinstance(out, (tuple, list)):
        out = out[0]
    if out.dim() == 3:
        return out[:, 0] if use_cls_token else out.mean(1)
    return out


if __name__ == "__main__":
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    vit = build_cytofm(dev)
    x = torch.randn(2, 3, 224, 224, device=dev)
    f = encode(vit, x)
    print("[ok] shape:", tuple(f.shape), "mean", float(f.mean()))
