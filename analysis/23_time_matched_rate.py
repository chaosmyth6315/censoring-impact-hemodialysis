# -*- coding: utf-8 -*-
"""Revise 1, R2 Methods 第二點:65.5% 是不等長追蹤下的累積比例。
另算一個依剩餘時間校正的比例:每位離開的測試組病人,從離開(最後一次被觀察到的日期)
到資料截止 2025-12-31 的時間 h,以留院者 landmark 的 Kaplan–Meier 估計死亡機率 F(h),取平均。
只讀鎖定的預測檔與結果檔,不改任何東西。
執行:設定 LOCKED_DIR(鎖定的模型輸出)與 RESULTS_DIR(results/)後,python analysis/23_time_matched_rate.py"""
from decimal import Decimal, ROUND_HALF_UP
import os
from pathlib import Path
import numpy as np, pandas as pd

D = Path(os.environ.get('LOCKED_DIR', 'locked_model_outputs'))
OUT = Path(os.environ.get('RESULTS_DIR', 'results')) / 'S10_time_matched_rate.csv'
END = pd.Timestamp('2025-12-31')

pr = pd.read_csv(D / '05_results/tables/dynamic_survival_v1_predictions.csv')
oc = pd.read_csv(D / '02_longitudinal_data/outcomes.csv')
t = pr[pr.model == 'current_value_cox'].copy()
t['dep'] = t.analysis_id.isin(set(oc.loc[oc['是否離開本院'] == 1, 'analysis_id']))
t['last_seen'] = (pd.to_datetime(t.landmark_year.astype(str) + '-12-31')
                  + pd.to_timedelta(t.target_duration_days, unit='D'))

# 留院者:landmark 層級的 Kaplan–Meier(與 O:E 的觀察風險同一估計法)
st = t[~t.dep]
time = st.target_duration_days.to_numpy(float); ev = st.target_event.to_numpy(bool)
steps, S = [], 1.0
for u in np.unique(time[ev]):
    S *= 1 - ((time == u) & ev).sum() / (time >= u).sum()
    steps.append((u, S))
steps = np.array(steps)
def F(h):
    k = steps[:, 0] <= h
    return 1 - steps[k, 1][-1] if k.any() else 0.0

dep_last = t[t.dep].groupby('analysis_id').last_seen.max()
h = (END - dep_last).dt.days.clip(lower=0)
risk = np.array([F(x) for x in h])
stay_pt = st.groupby('analysis_id').target_event.max()

assert len(dep_last) == 72 and len(stay_pt) == 220
r1 = lambda x: Decimal(str(x * 100)).quantize(Decimal('0.1'), ROUND_HALF_UP)
res = pd.DataFrame([
    ('departed_test_patients', len(dep_last)),
    ('horizon_days_median', float(h.median())),
    ('horizon_days_q1', float(h.quantile(.25))),
    ('horizon_days_q3', float(h.quantile(.75))),
    ('time_matched_rate', float(risk.mean())),
    ('time_matched_rate_pct_1dp', str(r1(risk.mean()))),
    ('patient_level_stayer_rate', float(stay_pt.mean())),
    ('patient_level_stayer_rate_pct_1dp', str(r1(stay_pt.mean()))),
], columns=['quantity', 'value'])
res.to_csv(OUT, index=False)
print(res.to_string(index=False))
