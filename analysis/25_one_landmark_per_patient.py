# -*- coding: utf-8 -*-
"""Revise 1,R2 Methods 第三點:追蹤較久的病人貢獻較多 landmark,影響力是否過大。

每位測試病人隨機取一個 landmark,算 Harrell C,重複 200 次取平均(每位病人權重相同)。
情境:原分析、stayer rate(第 d 次抽一個 landmark 配第 d 次死亡指派)、100%。
ΔC 相對 current-value Cox 的區間:病人叢集 bootstrap 1,000 次,每次重抽病人後各取一個 landmark,
stayer rate 另隨機挑一組指派。模型與預測值不動。
執行:設定 LOCKED_DIR(鎖定的模型輸出)與 RESULTS_DIR(results/)後,python analysis/25_one_landmark_per_patient.py"""
import warnings; warnings.filterwarnings('ignore')
import sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import _scenarios as S
from sksurv.metrics import concordance_index_censored

SCEN = ['primary', 'matched_rate', 'worst']
LAB = {'primary': 'As analyzed', 'matched_rate': 'Stayer rate (65.5%)', 'worst': 'All departed patients (100%)'}
N_DRAWS, N_BOOT = 200, 1000
rng_lm = np.random.default_rng(S.SEED + 200)
LM = [np.array([rng_lm.choice(S.groups[p]) for p in S.patients]) for _ in range(N_DRAWS)]
c = lambda ev, idx, m: float(concordance_index_censored(ev[idx], S.tm[idx], S.risk[m][idx])[0])

rows = []
for sc in SCEN:
    acc = {m: [] for m in S.MODELS}
    for d in range(N_DRAWS):
        ev = S.events(sc, d if sc == 'matched_rate' else 0)
        for m in S.MODELS: acc[m].append(c(ev, LM[d], m))
    rec = dict(scenario=sc, label=LAB[sc], n_patients=len(S.patients), n_draws=N_DRAWS,
               **{f'c_{m}': float(np.mean(acc[m])) for m in S.MODELS})
    for m in S.MODELS: rec[f'delta_{m}'] = rec[f'c_{m}'] - rec[f'c_{S.REF}']
    rec['ranking'] = ' > '.join(sorted(S.MODELS, key=lambda m: -rec[f'c_{m}']))
    rows.append(rec)

rng_pt = np.random.default_rng(S.SEED + 201); rng_dr = np.random.default_rng(S.SEED + 202)
boot = {(sc, m): [] for sc in SCEN for m in S.MODELS}
for b in range(N_BOOT):
    pick = rng_pt.choice(S.patients, size=len(S.patients), replace=True)
    idx = np.array([rng_pt.choice(S.groups[p]) for p in pick])
    for sc in SCEN:
        ev = S.events(sc, int(rng_dr.integers(S.N_DRAWS)) if sc == 'matched_rate' else 0)
        if ev[idx].sum() < 20: continue
        cr = c(ev, idx, S.REF)
        for m in S.MODELS:
            if m != S.REF: boot[(sc, m)].append(c(ev, idx, m) - cr)
for rec in rows:
    for m in S.MODELS:
        if m == S.REF: continue
        v = boot[(rec['scenario'], m)]
        rec[f'delta_{m}_ci_low'], rec[f'delta_{m}_ci_high'] = np.percentile(v, [2.5, 97.5])
        rec['n_boot'] = len(v)

n = pd.Series(S.pid).value_counts()
out = pd.DataFrame(rows)
out['landmarks_per_patient_mean'] = n.mean(); out['landmarks_per_patient_median'] = n.median()
out['landmarks_per_patient_q1'] = n.quantile(.25); out['landmarks_per_patient_q3'] = n.quantile(.75)
out['landmarks_per_patient_max'] = n.max()
out['share_landmarks_top_quarter_patients'] = n.sort_values(ascending=False).iloc[:len(n)//4].sum() / n.sum()
out.to_csv(S.TAB / 'S12_one_landmark_per_patient.csv', index=False)
pd.set_option('display.width', 250)
print(out[['label'] + [f'c_{m}' for m in S.MODELS] + ['ranking']].round(4).to_string(index=False))
for rec in rows:
    print(rec['label'], ' '.join(f"{m[:5]} {rec[f'delta_{m}']:+.4f} ({rec[f'delta_{m}_ci_low']:+.4f},{rec[f'delta_{m}_ci_high']:+.4f})"
                                 for m in S.MODELS if m != S.REF))
print('landmarks/patient', n.mean(), n.median(), n.quantile([.25, .75]).tolist(), n.max())
