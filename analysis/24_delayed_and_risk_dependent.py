# -*- coding: utf-8 -*-
"""Revise 1:Reviewer 2 要求的兩組新情境。模型與預測值不動,只改結局定義。

A. 延遲死亡(第 7 題):被指派為死亡的離院病人,死亡日 = 離開日 + 延遲(6 個月、1 年、2 年);
   超過資料截止 2025-12-31 者在截止日設限。比例:stayer rate(沿用同一組 200 次抽樣)與 100%。
B. 風險相關(第 9 題):stayer rate 人數(47/72),死亡於離開當下。
   - 加權隨機:被選中的機率 ∝ 病人的預測 3 年風險(四個模型平均,再對該病人的 landmark 平均),200 次;
   - 最高風險 47 人;最低風險 47 人。
指標:Harrell C(四模型)、ΔC 相對 current-value Cox、O:E(3 年,1,176 個合格 landmark)。
加權隨機情境另做病人叢集 bootstrap(1,000 次)。
校準斜率不算:IPCW 權重需要發展組在同一情境下的指派,而發展組沒有鎖定的預測風險可做風險相關指派。

執行:設定 LOCKED_DIR(鎖定的模型輸出)與 RESULTS_DIR(results/)後,python analysis/24_delayed_and_risk_dependent.py
只讀鎖定的檔案;輸出寫在 RESULTS_DIR。"""
import warnings; warnings.filterwarnings('ignore')
import sys, time
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import _scenarios as S
from sksurv.metrics import concordance_index_censored
from sksurv.nonparametric import kaplan_meier_estimator

END = pd.Timestamp('2025-12-31')
H = S.H3
SUB_IDX = np.flatnonzero(S.elig3)
lm_date = pd.to_datetime(S.test.landmark_year.astype(str) + '-12-31')
max_t = (END - lm_date).dt.days.to_numpy(float)          # 每個 landmark 到資料截止的天數
DELAYS = {'6 months': 182.625, '1 year': 365.25, '2 years': 730.5}

def c_all(ev, tm, idx=None):
    if idx is None: idx = np.arange(len(ev))
    return {m: float(concordance_index_censored(ev[idx], tm[idx], S.risk[m][idx])[0]) for m in S.MODELS}

def oe_all(ev, tm, idx=SUB_IDX):
    kt, ks = kaplan_meier_estimator(ev[idx], tm[idx])
    obs = float(1 - (ks[kt <= H][-1] if np.any(kt <= H) else 1.0))
    return {m: obs / float(S.risk3[m][idx].mean()) for m in S.MODELS}

def outcome_at_departure(dead_ids):
    return S.ev0 | (S.dep & np.isin(S.pid, dead_ids)), S.tm.copy()

def outcome_delayed(dead_ids, delay):
    hit = S.dep & np.isin(S.pid, dead_ids)
    tm = S.tm.copy(); ev = S.ev0.copy()
    new_t = S.tm + delay
    ok = hit & (new_t <= max_t)          # 死亡落在資料期間內
    cut = hit & (new_t > max_t)          # 超過截止:截止日設限,存活
    tm[ok] = new_t[ok]; ev[ok] = True
    tm[cut] = max_t[cut]; ev[cut] = False
    assert (tm >= S.tm - 1e-9).all()
    return ev, tm

# ---- 0. 實作驗證:重現鎖定的 S1 與 O:E
S1 = pd.read_csv(S.TAB / 'S1_censoring_sensitivity.csv').set_index('scenario')
S4 = pd.read_csv(S.TAB / 'S4_calibration_sensitivity.csv')
for sc in ('primary', 'worst'):
    c = c_all(*outcome_at_departure(S.dead_patients(sc)))
    for m in S.MODELS: assert abs(c[m] - S1.loc[sc, f'c_{m}']) < 1e-12, (sc, m)
cm = {m: np.mean([c_all(*outcome_at_departure(S.dead_patients('matched_rate', d)))[m]
                  for d in range(S.N_DRAWS)]) for m in S.MODELS}
for m in S.MODELS: assert abs(cm[m] - S1.loc['matched_rate', f'c_{m}']) < 1e-12, m
oe_lock = S4[S4.model == S.REF].set_index('scenario').oe
for sc in ('primary', 'worst'):
    assert abs(oe_all(*outcome_at_departure(S.dead_patients(sc)))[S.REF] - oe_lock[sc]) < 1e-9, sc
# 延遲 0 天必須等於離開當下
e0, t0_ = outcome_delayed(S.dead_patients('worst'), 0.0)
ea, ta = outcome_at_departure(S.dead_patients('worst'))
assert (e0 == ea).all() and np.allclose(t0_, ta)
print('實作驗證通過:primary、stayer rate、100% 的 C 與 O:E 重現鎖定值;延遲 0 天 = 離開當下\n')

rows = []
def record(name, group, outcomes):
    cs = [c_all(ev, tm) for ev, tm in outcomes]
    oes = [oe_all(ev, tm) for ev, tm in outcomes]
    nev = [int(ev.sum()) for ev, _ in outcomes]
    rec = dict(scenario=name, group=group, n_draws=len(outcomes), n_events=float(np.mean(nev)))
    for m in S.MODELS:
        rec[f'c_{m}'] = float(np.mean([c[m] for c in cs]))
        rec[f'oe_{m}'] = float(np.mean([o[m] for o in oes]))
    for m in S.MODELS:
        rec[f'delta_{m}'] = rec[f'c_{m}'] - rec[f'c_{S.REF}']
    order = sorted(S.MODELS, key=lambda m: -rec[f'c_{m}'])
    rec['ranking'] = ' > '.join(order)
    rows.append(rec)
    print(f'  {name:42s} 事件 {rec["n_events"]:6.1f}  ' +
          '  '.join(f'{m.split("_")[0][:5]} {rec[f"c_{m}"]:.4f}' for m in S.MODELS) +
          f'  O:E(ref) {rec[f"oe_{S.REF}"]:.3f}', flush=True)

print('既有情境(對照)')
record('As analysed', 'reference', [outcome_at_departure(S.dead_patients('primary'))])
record('Stayer rate, death at departure', 'reference',
       [outcome_at_departure(S.dead_patients('matched_rate', d)) for d in range(S.N_DRAWS)])
record('100%, death at departure', 'reference', [outcome_at_departure(S.dead_patients('worst'))])

print('\nA. 延遲死亡')
for lab, dl in DELAYS.items():
    record(f'Stayer rate, death {lab} after departure', 'delayed',
           [outcome_delayed(S.dead_patients('matched_rate', d), dl) for d in range(S.N_DRAWS)])
for lab, dl in DELAYS.items():
    record(f'100%, death {lab} after departure', 'delayed',
           [outcome_delayed(S.dead_patients('worst'), dl)])

# ---- B. 風險相關
score_lm = np.mean([S.risk3[m] for m in S.MODELS], axis=0)
pt_score = pd.Series(score_lm).groupby(S.pid).mean()
ids = S.DEP_IDS; sc_ids = pt_score.loc[ids].to_numpy()
K = S.N_MATCHED
assert K == 47 and len(ids) == 72
rng = np.random.default_rng(S.SEED + 100)
W_DRAWS = [rng.choice(ids, size=K, replace=False, p=sc_ids / sc_ids.sum()) for _ in range(S.N_DRAWS)]
# 抽到的病人 ID 屬病人層級資料,公開版不寫出
top = ids[np.argsort(-sc_ids)[:K]]; bottom = ids[np.argsort(sc_ids)[:K]]
print(f'\nB. 風險相關(離院者病人層級預測 3 年風險:中位 {np.median(sc_ids):.3f},'
      f'範圍 {sc_ids.min():.3f}–{sc_ids.max():.3f})')
record('Stayer rate, risk-weighted selection', 'risk-dependent',
       [outcome_at_departure(w) for w in W_DRAWS])
record('Stayer rate, highest-risk departed patients', 'risk-dependent', [outcome_at_departure(top)])
record('Stayer rate, lowest-risk departed patients', 'risk-dependent', [outcome_at_departure(bottom)])

R = pd.DataFrame(rows)

# ---- bootstrap:加權隨機情境
N_BOOT = 1000
rng_pt = np.random.default_rng(S.SEED); rng_dr = np.random.default_rng(S.SEED + 1)
acc = {m: [] for m in S.MODELS}; acc_oe = []
t0 = time.time()
for b in range(N_BOOT):
    pick = rng_pt.choice(S.patients, size=len(S.patients), replace=True)
    idx = np.concatenate([S.groups[p] for p in pick])
    ev, tm = outcome_at_departure(W_DRAWS[int(rng_dr.integers(S.N_DRAWS))])
    if ev[idx].sum() < 20: continue
    c = c_all(ev, tm, idx)
    for m in S.MODELS: acc[m].append(c[m] - c[S.REF])
    sub = idx[S.elig3[idx]]
    acc_oe.append(oe_all(ev, tm, sub)[S.REF])
    if (b + 1) % 250 == 0: print(f'  bootstrap {b+1}/{N_BOOT} ({time.time()-t0:.0f}s)', flush=True)
i = R.index[R.scenario == 'Stayer rate, risk-weighted selection'][0]
for m in S.MODELS:
    if m == S.REF: continue
    lo, hi = np.percentile(acc[m], [2.5, 97.5])
    R.loc[i, f'delta_{m}_ci_low'], R.loc[i, f'delta_{m}_ci_high'] = lo, hi
lo, hi = np.percentile(acc_oe, [2.5, 97.5])
R.loc[i, f'oe_{S.REF}_ci_low'], R.loc[i, f'oe_{S.REF}_ci_high'] = lo, hi
R.loc[i, 'n_boot'] = len(acc_oe)

R.to_csv(S.TAB / 'S11_delayed_and_risk_dependent.csv', index=False)
print('\n加權隨機情境(bootstrap %d):' % len(acc_oe))
r = R.loc[i]
for m in S.MODELS:
    if m == S.REF: continue
    print(f'  ΔC {S.NICE[m]:26s} {r[f"delta_{m}"]:+.4f} ({r[f"delta_{m}_ci_low"]:+.4f}, {r[f"delta_{m}_ci_high"]:+.4f})')
print(f'  O:E current-value Cox {r[f"oe_{S.REF}"]:.3f} ({r[f"oe_{S.REF}_ci_low"]:.3f}, {r[f"oe_{S.REF}_ci_high"]:.3f})')
print('\n排序:'); print(R[['scenario', 'ranking']].to_string(index=False))
print(f'\n寫出 {S.TAB / "S11_delayed_and_risk_dependent.csv"}')
