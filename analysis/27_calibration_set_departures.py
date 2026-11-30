# -*- coding: utf-8 -*-
"""Revise 1:3 年校準分析集合(test landmarks 中 3 年 horizon 落在資料期間內者)裡,離院病人的人數與
3 年前設限的 landmark 數。對應正文 Results:"Of the 1,176 landmarks, 278 came from 69 patients who later
left the unit, and these included all 117 landmarks censored before 3 years."
執行:設定 LOCKED_DIR(鎖定的模型輸出)與 RESULTS_DIR(results/)後,python analysis/27_calibration_set_departures.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).parent))
import _scenarios as S

H = S.H3
e, d = S.elig3, S.dep
known = (S.ev0 & (S.tm <= H)) | (S.tm > H)            # 原分析下 3 年狀態已知
cens = e & ~known
out = pd.DataFrame([
    ('calibration_set_landmarks', int(e.sum())),
    ('calibration_set_patients', len(set(S.pid[e]))),
    ('departed_landmarks_in_set', int((e & d).sum())),
    ('departed_patients_in_set', len(set(S.pid[e & d]))),
    ('landmarks_with_known_3y_status_as_analyzed', int((e & known).sum())),
    ('landmarks_censored_before_3y_as_analyzed', int(cens.sum())),
    ('of_which_from_departed_patients', int((cens & d).sum())),
], columns=['quantity', 'value'])
assert out.value.tolist() == [1176, 260, 278, 69, 1059, 117, 117], out
out.to_csv(S.TAB / 'S14_calibration_set_departures.csv', index=False)
print(out.to_string(index=False))
