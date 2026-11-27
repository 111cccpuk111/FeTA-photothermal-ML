# -*- coding: utf-8 -*-
r"""
style.py -- Shared figure style

Colour palette, font sizes, canvas sizes, margin auto-fitting and the dual SVG export used by every figure script.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"

import matplotlib
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap

MM = 1 / 25.4
DPI = 600

# ------------------------------------------------------------------ 字体
import platform

if platform.system() == "Windows":
    FONT_PATH = r"C:\Windows\Fonts\arial.ttf"
    FONT_BOLD = r"C:\Windows\Fonts\arialbd.ttf"
else:
    FONT_PATH = "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf"
    FONT_BOLD = "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"
FONT_NAME = "Arial"

# ------------------------------------------------------------------ 配色（全部来自 桌面\配色）
NAVY = ["#08336E", "#105CA4", "#3888C0", "#68ACD5", "#AACFE5", "#D2E3F3", "#F4F9FE"]
POSTER = ["#4885A4", "#72A2BB", "#9CBED2", "#C6DBE8", "#F0F7FF"]
SOFT = ["#6589B1", "#A4B7D7", "#CFDEE7"]
MINT = ["#A1C9FD", "#CBFBFB"]
BLUSH = "#FEE3E8"

INK = "#0B2C4D"        # 正文深海军蓝
INK_LIGHT = "#41637F"  # 次级文字
GRID = "#FFFFFF"       # 热图格线
FRAME = "#C6DBE8"

BOLD_TEXT = True       # 图集统一：所有文字加粗（Arial Bold）

# ------------------------------------------------------------------ 字号（pt）
SCALE = 1.0
MIN_FONT = 5.0
SIZE = {
    "title": 9.0,
    "label": 7.0,
    "tick": 5.2,
    "legend": 6.0,
    "annot": 5.0,
}

# 各图成品尺寸（毫米）。用「原图像素 ÷ 600 dpi × 25.4」反算，
# 保证改了字号之后成品仍然是原来那些像素。
_SQ = (1545 * 25.4 / 600, 1336 * 25.4 / 600)      # 1545 × 1336 px, 65.40 × 56.56 mm（近方）
_WIDE = (1545 * 25.4 / 600, 1150 * 25.4 / 600)    # 1545 × 1150 px, 65.40 × 48.68 mm（横长）
SIZE_MM = {
    "A1": _SQ,
    "A2": _WIDE,                                   # 跟 A5 一样宽扁
    "A2c": _SQ,                                    # 原来 53.7 × 35.5（太扁）
    "A4": _SQ,                                     # 原来 57.7 × 50.2
    "A5": _WIDE,
    "B1": _SQ,                                     # 原来 65.7 × 45.8
    "B2": _WIDE,                                   # 组图用，与 A3 同尺寸
    "B3": _SQ,                                     # 原来 59.6 × 52.7
    "B4": _WIDE,                                   # 组图用，与 A3 同尺寸
    "B5": _WIDE,                                   # 组图用，与 A3 同尺寸
    "B6": _WIDE,                                   # 补图：RF，与 A3 同尺寸
    "C1": _WIDE,                                   # Bland–Altman 一致性
    "C2": _SQ,                                     # 按浓度分箱的有符号差（与 A1 同尺寸）
    "C2B": _WIDE,                                  # 配比×浓度 二维有符号差
}


def load_font() -> str:
    """注册 Arial（含粗体），返回字体族名。"""
    global FONT_NAME
    for p in (FONT_PATH, FONT_BOLD):
        if Path(p).exists():
            font_manager.fontManager.addfont(p)
    FONT_NAME = (font_manager.FontProperties(fname=FONT_PATH).get_name()
                 if Path(FONT_PATH).exists() else "DejaVu Sans")
    return FONT_NAME


def setup(scale: float | None = None) -> None:
    scale = SCALE if scale is None else scale
    name = load_font()
    matplotlib.rcParams.update({
        "font.family": name,
        "font.size": max(MIN_FONT, SIZE["tick"] * scale),
        "axes.unicode_minus": True,          # 用真正的 U+2212，PPT/PDF 里更像出版物
        "figure.dpi": 200,
        "savefig.dpi": DPI,
        "savefig.transparent": True,
        "figure.facecolor": "none",
        "axes.facecolor": "none",
        "axes.titlesize": SIZE["title"] * scale,
        "axes.labelsize": SIZE["label"] * scale,
        "xtick.labelsize": SIZE["tick"] * scale,
        "ytick.labelsize": SIZE["tick"] * scale,
        "legend.fontsize": SIZE["legend"] * scale,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": INK,
        "axes.linewidth": 0.8,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.major.size": 2.4,
        "ytick.major.size": 2.4,
        "xtick.color": INK,
        "ytick.color": INK,
        "text.color": INK,
        "axes.labelcolor": INK,
        "font.weight": "bold" if BOLD_TEXT else "normal",
        "axes.labelweight": "bold" if BOLD_TEXT else "normal",
        "axes.titleweight": "bold" if BOLD_TEXT else "normal",
        "lines.linewidth": 1.2,
        "legend.frameon": False,
        "svg.fonttype": "none",
    })


# ------------------------------------------------------------------ 色带
def cmap_seq() -> LinearSegmentedColormap:
    """单向量：浅 → 深海军蓝。"""
    return LinearSegmentedColormap.from_list("navy_seq", NAVY[::-1])


def cmap_div() -> LinearSegmentedColormap:
    """发散量（相关矩阵）：−1 浅玫 / 0 白 / +1 深海军蓝。"""
    return LinearSegmentedColormap.from_list("navy_div", [
        (0.00, "#F0D2DC"),
        (0.10, "#F6E1E8"),
        (0.22, "#FAEBF0"),
        (0.36, "#FEF6F8"),
        (0.50, "#FFFFFF"),
        (0.62, "#EDF5FB"),
        (0.72, "#D2E3F3"),
        (0.82, "#AACFE5"),
        (0.90, "#68ACD5"),
        (0.96, "#3888C0"),
        (1.00, "#08336E"),
    ])


def cmap_div_strong() -> LinearSegmentedColormap:
    """
    等强度发散色带：正负两侧的饱和度对称。
    相关矩阵（A1）用 cmap_div 那种「负值极淡」的没问题——那边的负相关本来就很弱；
    但画「差值」时正负都是实打实的数，再用淡玫色会把 −10 °C 画成一片白，
    所以这里另给一条两侧同样重的色带。
    """
    return LinearSegmentedColormap.from_list("navy_div_strong", [
        (0.00, "#7E2B40"),
        (0.18, "#A8546B"),
        (0.34, "#D9A3B3"),
        (0.46, "#F4E3E8"),
        (0.50, "#FFFFFF"),
        (0.54, "#E6F0F8"),
        (0.66, "#A8CCE3"),
        (0.82, "#4E9BCE"),
        (1.00, "#08336E"),
    ])


# ------------------------------------------------------------------ 定尺寸保存
def save_fixed(fig, png_path, w_mm: float, h_mm: float, dpi: int = DPI,
               editable_svg: Path | None = None, outline_svg: Path | None = None):
    """
    不做 bbox_inches='tight'：画布尺寸直接由毫米算成像素，
    成图像素 = round(mm/25.4*dpi)，一个像素都不差。
    版式靠调用方用 add_axes 显式摆放（见 place_square）。
    """
    from PIL import Image

    png_path = Path(png_path)
    png_path.parent.mkdir(parents=True, exist_ok=True)
    px = (round(w_mm / 25.4 * dpi), round(h_mm / 25.4 * dpi))
    fig.set_size_inches(px[0] / dpi, px[1] / dpi)
    fig.savefig(png_path, dpi=dpi, transparent=True)

    old = matplotlib.rcParams["svg.fonttype"]
    try:
        if editable_svg is not None:
            matplotlib.rcParams["svg.fonttype"] = "none"
            editable_svg = Path(editable_svg)
            fig.savefig(editable_svg, transparent=True, format="svg")
            harden_svg(editable_svg, FONT_NAME)
        if outline_svg is not None:
            matplotlib.rcParams["svg.fonttype"] = "path"
            fig.savefig(outline_svg, transparent=True, format="svg")
    finally:
        matplotlib.rcParams["svg.fonttype"] = old

    return Image.open(png_path).size


def bold_all(fig) -> None:
    """把画布上每一条文字都设成粗体（含刻度、标注、色标标签）。"""
    for t in fig.findobj(matplotlib.text.Text):
        if t.get_text().strip():
            t.set_fontweight("bold")


def _offview_tick(fig, t) -> bool:
    """
    matplotlib 的 log 轴会造出一堆视野外的刻度标签（10⁻⁴、10¹、10²…），
    它们照样是 Text 对象、有文字、也有窗口坐标。若把它们当成“越界文字”，
    auto_margins 会一直加留白，最后把画框挤成一条线。
    """
    for ax in fig.axes:
        for axis, which in ((ax.xaxis, "x"), (ax.yaxis, "y")):
            if t in axis.get_majorticklabels() or t in axis.get_minorticklabels():
                lo, hi = (ax.get_xlim() if which == "x" else ax.get_ylim())
                v = t.get_position()[0] if which == "x" else t.get_position()[1]
                return not (min(lo, hi) - 1e-12 <= v <= max(lo, hi) + 1e-12)
    return False


def auto_margins(fig, place, margins: dict | None = None, iters: int = 8,
                 dpi: int = DPI, min_pad_mm: float = 0.5):
    """
    反复“摆放 → 量全图每一条文字 → 哪边越界就加哪边留白”，直到所有文字既不出界、
    离画布边缘也不少于 min_pad_mm（默认 0.5 mm，免得贴边被 PPT 的图片边框吃掉）。
    place(m) 由调用方实现，负责按 {left,right,bottom,top}（mm）摆好所有 axes。

    开头会先按 BOLD_TEXT 把文字统一加粗——粗体更宽，必须先加粗再量留白。
    """
    if BOLD_TEXT:
        bold_all(fig)
    m = {"left": 1.0, "right": 1.0, "bottom": 1.0, "top": 0.6}
    m.update(margins or {})
    px2mm = 25.4 / dpi
    need = min_pad_mm / px2mm          # 最小留白，换算成像素

    for _ in range(iters):
        place(m)
        fig.canvas.draw()
        rend = fig.canvas.get_renderer()
        fw, fh = fig.bbox.width, fig.bbox.height
        over = {"left": 0.0, "right": 0.0, "bottom": 0.0, "top": 0.0}
        for t in fig.findobj(matplotlib.text.Text):
            if not t.get_visible() or not t.get_text().strip():
                continue
            if _offview_tick(fig, t):
                continue
            try:
                bb = t.get_window_extent(rend)
            except Exception:
                continue
            over["left"] = max(over["left"], need - bb.x0)
            over["right"] = max(over["right"], bb.x1 - (fw - need))
            over["bottom"] = max(over["bottom"], need - bb.y0)
            over["top"] = max(over["top"], bb.y1 - (fh - need))
        if max(over.values()) <= 0.5:
            break
        for k, v in over.items():
            if v > 0.5:
                m[k] += v * px2mm + 0.15
    place(m)
    return m


# ------------------------------------------------------------------ 标签等宽处理
def equal_width_labels(labels, fontsize: float, fill: str = "\u00A0") -> list[str]:
    """
    用不换行空格把每条标签补到同一渲染宽度。
    按字符数补是不行的：Arial 是比例字体，'OH/MW'(17.5 pt) 比 'Coord'(13.0 pt) 宽。
    这里直接量真实像素宽度，再按空格宽度反算补几个。
    """
    import matplotlib.pyplot as plt
    from matplotlib.font_manager import FontProperties

    fp = FontProperties(fname=FONT_PATH if Path(FONT_PATH).exists() else None,
                        size=fontsize)
    probe = plt.figure(figsize=(1, 1), dpi=600)
    probe.canvas.draw()
    rend = probe.canvas.get_renderer()

    def width(s: str) -> float:
        t = probe.text(0, 0, s, fontproperties=fp)
        probe.canvas.draw()
        w = t.get_window_extent(probe.canvas.get_renderer()).width
        t.remove()
        return w

    ws = width(fill)
    if ws <= 0:
        ws = width(" ")
    widths = [width(s) for s in labels]
    wmax = max(widths)
    out = []
    for s, w in zip(labels, widths):
        n = int(round((wmax - w) / ws))
        out.append(fill * max(0, n) + s)
    plt.close(probe)
    return out


# ------------------------------------------------------------------ SVG 字体加固（给 PowerPoint 用）
_TAG_RE = re.compile(r"<(text|tspan|flowRoot)\b([^>]*)>")
_STYLE_RE = re.compile(r'style="([^"]*)"')
_FAM_RE = re.compile(r"font-family\s*:\s*([^;]+)")


def harden_svg(path, family: str = FONT_NAME) -> None:
    """
    matplotlib 写出来的 <text> 是
        <text style="font-size: 5px; font-family: 'Arial'" ...>
    PowerPoint 导入 SVG 时经常解析不了 style 里带引号的 family，
    于是回退到主题字体（取消组合后字体就“变样”了）。

    这里把 font-family / font-size / font-weight / font-style 同时写成
    XML 属性（family 去掉引号）+ style 里的无引号声明，双保险；
    再补 xml:space="preserve"，避免首尾空格被吞掉（对齐用的空格）。
    """
    p = Path(path)
    s = p.read_text(encoding="utf-8")
    fallback = family or FONT_NAME

    def repl(m: re.Match) -> str:
        tag, attrs = m.group(1), m.group(2)
        ms = _STYLE_RE.search(attrs)
        decls = []
        if ms:
            decls = [d.strip() for d in ms.group(1).split(";") if d.strip()]

        kept, extra = [], []
        if not decls:
            extra.append(f'font-family="{fallback}"')
        for d in decls:
            key, _, val = d.partition(":")
            key, val = key.strip(), val.strip()
            if key == "font-family":
                fam = val.strip("'\"").strip() or fallback
                kept.append(f"font-family:{fam}")
                extra.append(f'font-family="{fam}"')
            elif key in ("font-size", "font-weight", "font-style"):
                if key == "font-weight":
                    try:
                        val = "bold" if float(val) >= 600 else "normal"
                    except ValueError:
                        pass
                kept.append(f"{key}:{val}")
                extra.append(f'{key}="{val}"')
            else:
                kept.append(d)

        if ms:
            attrs = attrs[:ms.start()] + f'style="{"; ".join(kept)}"' + attrs[ms.end():]
        if extra:
            attrs = attrs.rstrip() + " " + " ".join(extra)
        if "xml:space" not in attrs:
            attrs = attrs.rstrip() + ' xml:space="preserve"'
        return f"<{tag}{attrs}>"

    s = _TAG_RE.sub(repl, s)

    # 把 <style> 里那种 *{...} 通配规则去掉，PPT 对它有分歧
    s = re.sub(r"<style[^>]*>\*\{[^}]*\}</style>", "", s)
    p.write_text(s, encoding="utf-8")
