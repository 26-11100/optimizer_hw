# -*- coding: utf-8 -*-
"""生成 11.17-11.30 实验计划汇报 PPT（10 页）"""
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

W, H = Inches(13.333), Inches(7.5)
DARK   = RGBColor(0x1F, 0x29, 0x33)
BLUE   = RGBColor(0x2E, 0x6D, 0xB4)
ORANGE = RGBColor(0xD9, 0x8A, 0x00)
RED    = RGBColor(0xC0, 0x39, 0x2B)
GREEN  = RGBColor(0x1E, 0x84, 0x49)
GREY   = RGBColor(0x5A, 0x6B, 0x7B)
LIGHT  = RGBColor(0xF2, 0xF5, 0xF8)
WHITE  = RGBColor(0xFF, 0xFF, 0xFF)
FONT   = "微软雅黑"

prs = Presentation()
prs.slide_width, prs.slide_height = W, H
BLANK = prs.slide_layouts[6]


def tb(slide, x, y, w, h, text, size=14, bold=False, color=DARK, align=PP_ALIGN.LEFT,
       anchor=MSO_ANCHOR.TOP, spacing=1.0):
    box = slide.shapes.add_textbox(x, y, w, h)
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    lines = text.split("\n")
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        r = p.add_run(); r.text = ln
        r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color
        r.font.name = FONT
    return box


def rect(slide, x, y, w, h, fill, line=None):
    from pptx.enum.shapes import MSO_SHAPE
    sh = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, x, y, w, h)
    sh.fill.solid(); sh.fill.fore_color.rgb = fill
    if line is None:
        sh.line.fill.background()
    else:
        sh.line.color.rgb = line; sh.line.width = Pt(1)
    sh.shadow.inherit = False
    return sh


def header(slide, title, idx):
    rect(slide, 0, 0, W, Inches(0.95), DARK)
    rect(slide, 0, 0, Inches(0.12), Inches(0.95), ORANGE)
    tb(slide, Inches(0.45), Inches(0.16), Inches(11.8), Inches(0.65), title,
       size=26, bold=True, color=WHITE)
    tb(slide, Inches(12.3), Inches(7.05), Inches(0.8), Inches(0.3), f"{idx}/10",
       size=10, color=GREY, align=PP_ALIGN.RIGHT)


def table(slide, x, y, w, h, data, col_w=None, size=11, header_fill=DARK):
    rows, cols = len(data), len(data[0])
    gt = slide.shapes.add_table(rows, cols, x, y, w, h).table
    if col_w:
        total = sum(col_w)
        for i, cw in enumerate(col_w):
            gt.columns[i].width = Emu(int(w * cw / total))
    for r in range(rows):
        for c in range(cols):
            cell = gt.cell(r, c)
            cell.text = str(data[r][c])
            cell.margin_left = Inches(0.05); cell.margin_right = Inches(0.05)
            cell.margin_top = Inches(0.02); cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER if c > 0 else PP_ALIGN.LEFT
            for run in p.runs:
                run.font.size = Pt(size); run.font.name = FONT
                run.font.bold = (r == 0)
                run.font.color.rgb = WHITE if r == 0 else DARK
            cell.fill.solid()
            cell.fill.fore_color.rgb = header_fill if r == 0 else (
                LIGHT if r % 2 == 0 else WHITE)
    return gt


# ---------------- P1 封面 ----------------
s = prs.slides.add_slide(BLANK)
rect(s, 0, 0, W, H, DARK)
rect(s, 0, Inches(2.55), Inches(0.16), Inches(2.0), ORANGE)
tb(s, Inches(0.9), Inches(2.45), Inches(11.5), Inches(0.9),
   "11.17 – 11.30 实验计划", size=40, bold=True, color=WHITE)
tb(s, Inches(0.9), Inches(3.35), Inches(11.5), Inches(0.9),
   "自进化课程 × 定位瓶颈 × 数据可信度", size=22, color=RGBColor(0xC9, 0xD4, 0xE0))
tb(s, Inches(0.9), Inches(5.9), Inches(11.5), Inches(0.9),
   "脑脊液细胞学多智能体检测框架（DAGCL-MADS）\n2026-11-16 编制", size=13,
   color=RGBColor(0x8C, 0x9A, 0xA8))

# ---------------- P2 一页结论 ----------------
s = prs.slides.add_slide(BLANK); header(s, "两周验证五个假设，每条都有数值判据", 2)
cards = [("H1 课程采样", "C − A ≥ +0.010", BLUE),
         ("H2 保形校准", "覆盖率 ≥ 0.88", BLUE),
         ("H3 切块召回", "真菌 69% → ≥80%", ORANGE),
         ("H4 压制误报", "23.8% → ≤15%", ORANGE),
         ("H5 患者级重切", "ΔmAP50 ≥ −0.08", RED)]
for i, (t, v, col) in enumerate(cards):
    x = Inches(0.45 + i * 2.52)
    rect(s, x, Inches(1.35), Inches(2.3), Inches(1.5), LIGHT)
    rect(s, x, Inches(1.35), Inches(2.3), Inches(0.08), col)
    tb(s, x + Inches(0.12), Inches(1.55), Inches(2.06), Inches(0.4), t, size=12, bold=True, color=col)
    tb(s, x + Inches(0.12), Inches(2.0), Inches(2.06), Inches(0.7), v, size=14, bold=True, color=DARK)

data = [["阶段", "日期", "内容", "产出"],
        ["A", "11.17–11.20", "H1 课程三臂 + H2 保形校准", "两张对照表"],
        ["B", "11.21–11.24", "H3 切块 + H4 background 过滤", "两个提升幅度"],
        ["C", "11.25–11.27", "H5 患者级重切 + 重评", "新基线数字"],
        ["D", "11.28–11.30", "汇总成表、写负结果", "论文表格草稿"]]
table(s, Inches(0.45), Inches(3.15), Inches(12.4), Inches(2.2), data,
      col_w=[1, 2.2, 5.5, 3], size=12)

tb(s, Inches(0.45), Inches(5.75), Inches(12.4), Inches(1.2),
   "若 A 组两个假设都不成立 → 「自进化课程」路线在本数据上不成立，及时转 B 组。\n"
   "五条判据全部预设，不达标即停止投入，不做「再调调看」。", size=13, color=RED)

# ---------------- P3 实验环境 ----------------
s = prs.slides.add_slide(BLANK); header(s, "实验环境：双环境分离，驱动限制决定 torch 版本", 3)
d3 = [["项", "服务器", "本地"],
      ["GPU", "RTX 4090 ×8（24G）· 7 张可用", "RTX 5060 Laptop 8G"],
      ["系统", "Ubuntu 22.04.4 / 6.8.0-40", "Windows 10.0.26200"],
      ["驱动", "555.42.02 → CUDA 12.5", "577.05 → CUDA 12.9"],
      ["训练环境", "yolov8: torch 2.5.1+cu124", "yolov8: torch 2.8.0+cu129"],
      ["特征环境", "cytofm: +timm 1.0.31 +sklearn", "（同左，离线可跑）"],
      ["存储", "/data 28 TB · 可用 9.5 TB", "SSD + 移动硬盘"]]
table(s, Inches(0.45), Inches(1.3), Inches(8.4), Inches(2.9), d3, col_w=[1.6, 4.2, 2.6], size=11)

rect(s, Inches(9.2), Inches(1.3), Inches(3.65), Inches(2.9), LIGHT)
rect(s, Inches(9.2), Inches(1.3), Inches(3.65), Inches(0.08), ORANGE)
tb(s, Inches(9.4), Inches(1.5), Inches(3.3), Inches(2.6),
   "关键约束\n\n"
   "① 单用户最多 2 张卡\n\n"
   "② 驱动 555 → torch 必须 cu124 及以下\n\n"
   "③ GPU 3（37:00.0）Xid 掉线，永久避开\n\n"
   "④ 数据 23.4 GB，/data 盘", size=12, color=DARK, spacing=1.1)

tb(s, Inches(0.45), Inches(4.45), Inches(12.4), Inches(0.4),
   "数据分布（决定所有实验设计的三个事实）", size=14, bold=True, color=BLUE)
d4 = [["事实", "数值", "影响"],
      ["类别不均衡", "375 : 1（肿瘤 125,804 / 核分裂象 335）", "总体 mAP 被大类主导"],
      ["图像级集中", "真菌 5,537 框 / 3 张图（1,845/图）", "少量图决定病原体指标"],
      ["巨图", "单图 9,700 万像素、2,860 框", "batch 受限、assigner 溢出"]]
table(s, Inches(0.45), Inches(4.9), Inches(12.4), Inches(1.7), d4, col_w=[2.2, 5.6, 4.6], size=11)

# ---------------- P4 已有结果 ----------------
s = prs.slides.add_slide(BLANK); header(s, "已有结果：基线 0.686，瓶颈已量化", 4)
d5 = [["imgsz", "mAP50", "mAP50-95", "Recall", "真菌", "细菌"],
      ["1280", "0.661", "0.410", "0.648", "0.228", "0.299"],
      ["1920", "0.686", "0.415", "0.692", "0.576", "0.273"],
      ["2560", "0.618", "0.346", "0.640", "0.657", "0.229"]]
table(s, Inches(0.45), Inches(1.3), Inches(7.2), Inches(2.0), d5, col_w=[1, 1.2, 1.4, 1.2, 1, 1], size=11)
tb(s, Inches(0.45), Inches(3.35), Inches(7.2), Inches(0.5),
   "1280 训练 / 1920 推理：总体 +2.5%，真菌 +153%，未重训", size=11, color=GREY)

rect(s, Inches(8.0), Inches(1.3), Inches(4.85), Inches(2.55), LIGHT)
rect(s, Inches(8.0), Inches(1.3), Inches(4.85), Inches(0.08), GREEN)
tb(s, Inches(8.2), Inches(1.5), Inches(4.5), Inches(2.2),
   "三条已确认的判断\n\n"
   "① 分辨率是瓶颈之一，模型有尺度外推能力\n\n"
   "② 病原体识别不是瓶颈（F1 0.96–0.99）\n   定位 69% 与误报 23.8% 才是\n\n"
   "③ 易→难课程会饿死病原体", size=11, color=DARK, spacing=1.05)

d6 = [["已否定的路径", "结果", "原因"],
      ["P2 小目标头", "14 类输 13 类，慢 2.2×", "改善可分性未改善置信度"],
      ["两阶段流水线", "净收益 +0.32%", "已框到的真菌分类已达 1.000"]]
table(s, Inches(0.45), Inches(4.15), Inches(12.4), Inches(1.5), d6, col_w=[2.6, 3.3, 6.5], size=11)

tb(s, Inches(0.45), Inches(6.0), Inches(12.4), Inches(0.9),
   "两个已量化的瓶颈：假阳性 23.8%（6,712 / 28,190）· 真菌定位匹配率 69%（3,783 / 5,537）",
   size=13, bold=True, color=RED)

# ---------------- P5 H1 ----------------
s = prs.slides.add_slide(BLANK); header(s, "H1：难度分层采样是否优于自然采样", 5)
d7 = [["臂", "采样方式", "图数", "预期"],
      ["A uniform", "随机 60%", "≈11,700", "基线"],
      ["B easy2hard", "最容易的 60%", "≈11,700", "最差（饿死病原体）"],
      ["C stratified", "难度四分位各取等量", "≈11,700", "最好"]]
table(s, Inches(0.45), Inches(1.3), Inches(7.6), Inches(1.9), d7, col_w=[2, 3, 1.4, 3.2], size=11)

tb(s, Inches(0.45), Inches(3.4), Inches(7.6), Inches(0.4), "为什么 B 会最差", size=13, bold=True, color=RED)
tb(s, Inches(0.45), Inches(3.8), Inches(7.6), Inches(1.4),
   "难度最高的 10% 样本里，真菌 21,113 框、细菌 5,780 框——\n"
   "占该子集标注的 87%。按「易→难」排序，前几轮完全排除病原体。",
   size=11, color=DARK)

rect(s, Inches(8.4), Inches(1.3), Inches(4.45), Inches(3.9), LIGHT)
rect(s, Inches(8.4), Inches(1.3), Inches(4.45), Inches(0.08), BLUE)
tb(s, Inches(8.6), Inches(1.5), Inches(4.1), Inches(3.6),
   "实验条件\n\n"
   "同起点：csf_100ep/best.pt\n"
   "同预算：20 epoch\n"
   "同数据量：60%\n"
   "唯一变量：选哪些图\n\n"
   "判据\n"
   "C − A ≥ +0.010\n"
   "且 C 的真菌 AP 不低于 A", size=11, color=DARK, spacing=1.1)

tb(s, Inches(0.45), Inches(5.5), Inches(12.4), Inches(1.3),
   "难点：① 三臂绝对分数都会低于 0.686（只用 60% 数据），只能比相对差\n"
   "      ② 单种子下 0.010 可能落在噪声内 → 必要时跑第二种子\n"
   "      ③ GPU 若再挂，整轮作废", size=11, color=GREY, spacing=1.15)

# ---------------- P6 H2 + H5 ----------------
s = prs.slides.add_slide(BLANK); header(s, "H2 保形校准 · H5 患者级切分：两个「必须先做对」的前提", 6)
rect(s, Inches(0.45), Inches(1.25), Inches(6.0), Inches(4.2), LIGHT)
rect(s, Inches(0.45), Inches(1.25), Inches(6.0), Inches(0.08), BLUE)
tb(s, Inches(0.65), Inches(1.45), Inches(5.6), Inches(0.4), "H2　保形预测覆盖率", size=15, bold=True, color=BLUE)
tb(s, Inches(0.65), Inches(1.95), Inches(5.6), Inches(3.3),
   "设计\n"
   "14 类线性探针 → val 对半切（16,816 校准 / 16,816 测试）→ 保形集合\n\n"
   "判据\n"
   "经验覆盖率 ≥ 0.88（理论 ≥ 0.90）\n"
   "平均集合大小 ≤ 3.0\n"
   "单元素集合 ≥ 60%\n\n"
   "为什么必须做\n"
   "四专家的最优阈值从 −0.03 跨到 5.91，\n统一阈值不可行", size=11, color=DARK, spacing=1.1)

rect(s, Inches(6.85), Inches(1.25), Inches(6.0), Inches(4.2), LIGHT)
rect(s, Inches(6.85), Inches(1.25), Inches(6.0), Inches(0.08), RED)
tb(s, Inches(7.05), Inches(1.45), Inches(5.6), Inches(0.4), "H5　患者级切分", size=15, bold=True, color=RED)
tb(s, Inches(7.05), Inches(1.95), Inches(5.6), Inches(3.3),
   "现状\n"
   "304 个目录名中 197 个跨了拆分\n→ 当前所有指标可能虚高\n\n"
   "做法\n"
   "目录名归一化为 patient_id（约 1 天人工）\n"
   "StratifiedGroupKFold 8:1:1\n"
   "同超参重训 100 epoch（8.7 小时）\n\n"
   "判据\n"
   "ΔmAP50 ≥ −0.08\n若 >0.10 → 全部实验重跑", size=11, color=DARK, spacing=1.1)

tb(s, Inches(0.45), Inches(5.75), Inches(12.4), Inches(1.2),
   "两条的共同风险：H2 的结论依赖 H5。没有患者级切分，校准集与测试集不可交换，覆盖率只能作参考值。",
   size=12, color=ORANGE, bold=True)

# ---------------- P7 H3 + H4 ----------------
s = prs.slides.add_slide(BLANK); header(s, "H3 切块提召回 · H4 background 压误报", 7)
rect(s, Inches(0.45), Inches(1.25), Inches(6.0), Inches(3.5), LIGHT)
rect(s, Inches(0.45), Inches(1.25), Inches(6.0), Inches(0.08), ORANGE)
tb(s, Inches(0.65), Inches(1.45), Inches(5.6), Inches(0.4), "H3　切块（攻漏检）", size=15, bold=True, color=ORANGE)
tb(s, Inches(0.65), Inches(1.95), Inches(5.6), Inches(2.6),
   "① 选 >300 框的高密度图（约 60 张）\n"
   "② 切 512×512，重叠 20%\n"
   "③ 块内框按「中心点归属」保留\n"
   "④ 混合训练 20 epoch\n"
   "⑤ 整图 / 切片两种口径分别评估\n\n"
   "判据：真菌匹配率 69% → ≥ 80%", size=11, color=DARK, spacing=1.15)

rect(s, Inches(6.85), Inches(1.25), Inches(6.0), Inches(3.5), LIGHT)
rect(s, Inches(6.85), Inches(1.25), Inches(6.0), Inches(0.08), GREEN)
tb(s, Inches(7.05), Inches(1.45), Inches(5.6), Inches(0.4), "H4　background 类（攻误报）", size=15, bold=True, color=GREEN)
tb(s, Inches(7.05), Inches(1.95), Inches(5.6), Inches(2.6),
   "① 采样 5 万块「不含 GT」的区域\n"
   "② 打成第 15 类，与原 14 类同训\n"
   "③ 在 6,712 个已知假阳性框上评估\n"
   "④ 阈值 τ 在 val 上扫\n\n"
   "判据：假阳性 23.8% → ≤ 15%\n误杀率 ≤ 5%，过滤后 mAP 不降", size=11, color=DARK, spacing=1.15)

d8 = [["难点", "表现", "应对"],
      ["切块改变评估口径", "切片与整图不可同列", "两种口径分表报告"],
      ["边界目标被切两半", "召回虚高或虚低", "中心点归属 + 块内 clip"],
      ["background 误伤", "删掉「定位对但类别错」", "分别报过滤前后 P/R/F1"]]
table(s, Inches(0.45), Inches(5.0), Inches(12.4), Inches(1.6), d8, col_w=[3.2, 4.4, 4.8], size=11)

# ---------------- P8 排期 ----------------
s = prs.slides.add_slide(BLANK); header(s, "排期：三阶段推进，11.30 交五表两图", 8)
days = ["17", "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30"]
x0, wd = Inches(2.3), Inches(0.72)
for i, d in enumerate(days):
    tb(s, x0 + wd * i, Inches(1.35), wd, Inches(0.3), d, size=10, color=GREY, align=PP_ALIGN.CENTER)
bands = [("A 课程 + 校准", 0, 4, BLUE), ("B 切块 + 过滤", 4, 8, ORANGE),
         ("C 患者级切重", 8, 11, RED), ("D 汇总", 11, 14, GREEN)]
ys = [1.8, 2.9, 4.0, 5.1]
for (name, a, b, col), y in zip(bands, ys):
    tb(s, Inches(0.45), Inches(y + 0.12), Inches(1.8), Inches(0.4), name, size=12, bold=True, color=col)
    rect(s, x0 + wd * a, Inches(y), wd * (b - a), Inches(0.5), col)

tb(s, Inches(0.45), Inches(5.9), Inches(12.4), Inches(1.0),
   "检查点：11.20 三臂+校准 ｜ 11.24 切块与 background 各一个数 ｜ 11.27 患者级新基线 ｜ 11.30 五表两图",
   size=12, color=DARK)

# ---------------- P9 风险 ----------------
s = prs.slides.add_slide(BLANK); header(s, "风险：GPU 是第一风险，且有本地兜底", 9)
d9 = [["风险", "概率", "影响", "应对"],
      ["GPU 驱动再次故障", "高", "阶段 A/B 阻塞", "催管理员；本地离线跑 CPU 部分；nohup + 日志监控"],
      ["三臂无差异", "中", "课程路线作废", "转 B 组，写成负结果"],
      ["患者切分后大幅下降", "中", "全部重跑", "11.25 前完成映射表，留 2 天缓冲"],
      ["切块提升不明显", "中", "少一条改进", "与判据绑定，不达标即停"],
      ["时间不够", "中", "阶段 D 压缩", "优先保 A/B，C 可推迟到 12 月"]]
table(s, Inches(0.45), Inches(1.3), Inches(12.4), Inches(2.9), d9, col_w=[3, 1, 2.6, 6], size=11)

rect(s, Inches(0.45), Inches(4.6), Inches(12.4), Inches(1.9), LIGHT)
rect(s, Inches(0.45), Inches(4.6), Inches(12.4), Inches(0.08), GREEN)
tb(s, Inches(0.7), Inches(4.8), Inches(11.9), Inches(1.6),
   "本地兜底：笔记本已可脱离服务器运行 ① ② ⑤ ⑥ ⑦ ⑧ ⑨ ⑩（真实 CytoFM 特征）\n"
   "python agents\\run_offline.py --data D:\\csf_yolo --limit 5\n\n"
   "即使服务器持续故障，H2（保形校准）与 ③ 课程逻辑仍可推进；仅 ④ 检测需要 GPU。",
   size=12, color=DARK, spacing=1.2)

# ---------------- P10 交付物 ----------------
s = prs.slides.add_slide(BLANK); header(s, "交付物：五张表、两张图、一份负结果清单", 10)
d10 = [["编号", "内容", "数据来源"],
       ["表 1", "数据集 14 类计数", "table3_real12.tex + 14 类版"],
       ["表 2", "检测基线 1280 / 1920 / 2560", "base_val_*.txt"],
       ["表 3", "负结果：P2 / 两阶段 / easy2hard", "各 val 日志"],
       ["表 4", "表征：CytoFM + 四专家 AUC", "linear_probe / experts_eval"],
       ["表 5", "改进：切块 / background（若成立）", "阶段 B 新结果"],
       ["图 1", "分辨率-性能曲线（含真菌/细菌分线）", "results.csv + val"],
       ["图 2", "混淆矩阵", "confusion_matrix.png"]]
table(s, Inches(0.45), Inches(1.3), Inches(12.4), Inches(3.4), d10, col_w=[1.2, 6.2, 5], size=11)

tb(s, Inches(0.45), Inches(5.0), Inches(12.4), Inches(1.8),
   "三条已能写进论文的判断\n"
   "① 分辨率是瓶颈之一，且模型具备尺度外推能力\n"
   "② 病原体识别已解决（F1 0.96–0.99），瓶颈在定位与误报\n"
   "③ 「易→难」课程会饿死病原体——难度最高的 10% 样本中病原体标注占 87%",
   size=12, color=DARK, spacing=1.25)

out = r"D:\LeStoreDownload\DSHarness_workspace\实验计划汇报_1117-1130.pptx"
prs.save(out)
print("saved:", out)
print("slides:", len(prs.slides.__iter__.__self__._sldIdLst))
