# -*- coding: utf-8 -*-
"""Revise 1,R2 Figures:新增 Figure S2,一位離院病人的時間示意圖。
規格沿用 04_build_figures.py:Arial、寬 178 mm、1,200 dpi、TIFF/LZW/RGB、黑白;最小字 7 pt。
是示意圖,不讀資料;時間點僅為舉例。
執行:python figures/figure_s2_timing.py(輸出 Figure_S2 的 PNG 與 TIFF 在 figures/)"""
from pathlib import Path
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from PIL import Image

OUT = WORK = Path(__file__).parent
OUT.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
W, DPI = 178 / 25.4, 1200
plt.rcParams.update({'font.family': 'Arial', 'font.size': 7.5, 'axes.labelsize': 8, 'xtick.labelsize': 7.5,
                     'axes.linewidth': .6, 'xtick.direction': 'out', 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.spines.left': False, 'legend.frameon': False,
                     'legend.fontsize': 7, 'figure.dpi': DPI, 'savefig.dpi': DPI})
BLACK, GREY = '#000000', '#7A7A7A'
DEP, H3, END = 1.5, 3.0, 4.0

# (標籤, 死亡/設限時點, 結局:'death' 或 'censor', 3 年狀態)
ROWS = [('As analyzed', DEP, 'censor', 'censored before 3 years'),
        ('Death at departure', DEP, 'death', 'dead by 3 years'),
        ('Death 6 months after departure', DEP + .5, 'death', 'dead by 3 years'),
        ('Death 1 year after departure', DEP + 1.0, 'death', 'dead by 3 years'),
        ('Death 2 years after departure', DEP + 2.0, 'death', 'alive at 3 years'),
        ('Assigned death after the end of data', END, 'censor', 'alive at 3 years')]

f, ax = plt.subplots(figsize=(W, W * .46))
f.subplots_adjust(left=.30, right=.80, bottom=.24, top=.95)
n = len(ROWS)
for i, (lab, t, kind, status) in enumerate(ROWS):
    y = n - 1 - i
    ax.plot([0, min(DEP, t)], [y, y], color=BLACK, lw=1.1, solid_capstyle='butt')
    if t > DEP:
        ax.plot([DEP, t], [y, y], color=BLACK, lw=1.1, ls=(0, (3, 2)))
    if kind == 'death':
        ax.plot([t], [y], marker='x', ms=6, mew=1.3, color=BLACK, zorder=4)
    else:
        ax.plot([t, t], [y - .22, y + .22], color=BLACK, lw=1.1, zorder=4)
    ax.text(-.12, y, lab, ha='right', va='center', fontsize=7.5)
    ax.text(4.72, y, status, ha='left', va='center', fontsize=7.5)
ax.plot([0] * n, range(n), ls='', marker='o', ms=3.5, mfc='white', mec=BLACK, mew=.7, zorder=4)
for x, lab, ls in ((DEP, 'Departure', (0, (1, 2))), (H3, '3-year horizon', (0, (4, 2))),
                   (END, 'End of data', (0, (1, 2)))):
    ax.axvline(x, ymax=((n - .55) - (-.6)) / ((n - .1) - (-.6)), color=GREY, lw=.7, ls=ls, zorder=0)
    ax.text(x, n - .35, lab, ha='center', va='bottom', fontsize=7, color='#404040')
ax.text(4.72, n - .35, '3-year status', ha='left', va='bottom', fontsize=7, fontweight='bold')
ax.set_xlim(-.05, 4.6); ax.set_ylim(-.6, n - .1)
ax.set_xticks([0, 1, 2, 3, 4]); ax.set_xticklabels(['Landmark', '1', '2', '3', '4'])
ax.set_yticks([]); ax.set_xlabel('Years from the landmark')
ax.legend(handles=[Line2D([], [], color=BLACK, lw=1.1, label='Observed follow-up'),
                   Line2D([], [], color=BLACK, lw=1.1, ls=(0, (3, 2)), label='Assumed survival after departure'),
                   Line2D([], [], color=BLACK, ls='', marker='x', ms=6, mew=1.3, label='Assigned death'),
                   Line2D([], [], color=BLACK, ls='', marker='|', ms=7, mew=1.1, label='Censoring')],
          loc='upper center', bbox_to_anchor=(.5, -.2), ncol=4, handlelength=2.2, columnspacing=1.4)

f.canvas.draw(); r = f.canvas.get_renderer(); fb = f.get_window_extent(renderer=r)
for t in f.findobj(matplotlib.text.Text):
    if t.get_text() and t.get_visible():
        bb = t.get_window_extent(renderer=r)
        assert fb.x0 - .5 <= bb.x0 and bb.x1 <= fb.x1 + .5 and fb.y0 - .5 <= bb.y0 and bb.y1 <= fb.y1 + .5, t.get_text()
png = WORK / 'Figure_S2_timing_of_assigned_deaths.png'
f.savefig(png, dpi=DPI, facecolor='white'); plt.close(f)
tif = OUT / 'Figure_S2_timing_of_assigned_deaths.tiff'
Image.open(png).convert('RGB').save(tif, format='TIFF', compression='tiff_lzw', dpi=(DPI, DPI))
im = Image.open(tif); print(tif.name, im.size, f'{im.size[0] / DPI * 25.4:.1f} mm', im.mode)
