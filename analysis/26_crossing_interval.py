# -*- coding: utf-8 -*-
"""Revise 1,R2 Results/Figure 3:O:E 跨越 1 的位置(約 28%)的 bootstrap 區間。

點估計:沿用鎖定的 S4_oe_crossing.csv(各比例情境 O:E 的平均,線性內插)。先重現它。
區間:病人叢集 bootstrap 1,000 次;每次重抽病人(只留 3 年 horizon 可觀察的 landmark),
在每個比例情境隨機取一組指派,算 current-value Cox 的 O:E,再線性內插跨越點。
原分析已 ≥1 的 replicate 記為 0;到 100% 仍 <1 的記為 1(可能永不跨越,區間上界因此取 1)。
執行:設定 LOCKED_DIR(鎖定的模型輸出)與 RESULTS_DIR(results/)後,python analysis/26_crossing_interval.py"""
import warnings; warnings.filterwarnings('ignore')
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import _scenarios as S
from sksurv.nonparametric import kaplan_meier_estimator

H = S.H3; SUB = np.flatnonzero(S.elig3)
FR = [('primary', 0.0), ('fraction_0.25', .25), ('fraction_0.50', .50),
      ('matched_rate', S.RATE_PATIENT), ('fraction_0.75', .75), ('worst', 1.0)]

def oe(ev, idx):
    kt, ks = kaplan_meier_estimator(ev[idx], S.tm[idx])
    return float((1 - ks[kt <= H][-1]) / S.risk3[S.REF][idx].mean())

def crossing(pts):
    if pts[0][1] >= 1: return 0.0
    for (f0, o0), (f1, o1) in zip(pts, pts[1:]):
        if o0 < 1 <= o1: return f0 + (1 - o0) * (f1 - f0) / (o1 - o0)
    return 1.0

pts = [(f, float(np.mean([oe(S.events(s, d), SUB) for d in range(S.n_draws(s))]))) for s, f in FR]
point = crossing(pts)
lock = pd.read_csv(S.TAB / 'S4_oe_crossing.csv').iloc[0]
assert abs(point - lock.interpolated_crossing) < 1e-9, (point, lock.interpolated_crossing)

rng_pt = np.random.default_rng(S.SEED + 300); rng_dr = np.random.default_rng(S.SEED + 301)
cs = []
for b in range(1000):
    pk = rng_pt.choice(S.patients, size=len(S.patients), replace=True)
    idx = np.concatenate([S.groups[p] for p in pk]); idx = idx[S.elig3[idx]]
    cs.append(crossing([(f, oe(S.events(s, 0 if s in S.DETERMINISTIC else int(rng_dr.integers(S.N_DRAWS))), idx))
                        for s, f in FR]))
cs = np.array(cs)
lo, med, hi = np.percentile(cs, [2.5, 50, 97.5])
out = pd.DataFrame([dict(point=point, boot_median=med, ci_low=lo, ci_high=hi, n_boot=len(cs),
                         share_at_or_above_1_as_analyzed=float((cs == 0).mean()),
                         share_never_crossing=float((cs == 1).mean()))])
out.to_csv(S.TAB / 'S13_oe_crossing_interval.csv', index=False)
print(out.T.to_string())
