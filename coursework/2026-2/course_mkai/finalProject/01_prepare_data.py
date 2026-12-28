"""1단계: UCI 원본 txt 파일을 읽어 hyd.npz로 저장하고, 사이클 역할 분할(split.csv)을 만든다.

사용법:  python 01_prepare_data.py --raw data/raw
  --raw : UCI에서 받은 zip을 푼 폴더 (PS1.txt ... profile.txt 가 들어 있는 곳)
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from common import DATA_DIR, SENS17, RATE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--raw', default=str(DATA_DIR / 'raw'))
    args = ap.parse_args()
    raw = Path(args.raw)
    DATA_DIR.mkdir(exist_ok=True)

    # ---- 1) 원본 읽기 (몇 분 걸릴 수 있음)
    D = {}
    for s in SENS17 + ['profile']:
        f = raw / f'{s}.txt'
        if not f.exists():
            raise FileNotFoundError(f'{f} 가 없습니다. --raw 경로를 확인하세요.')
        D[s] = np.loadtxt(f)
        print(f'{s:8s} {D[s].shape}')
    for s in SENS17:
        exp = RATE[s] * 60
        assert D[s].shape == (2205, exp), f'{s} 크기 이상: {D[s].shape}'
    np.savez_compressed(DATA_DIR / 'hyd.npz', **D)

    # ---- 2) 사용 범위: 안정 사이클만 (미안정 756개는 모두 밸브 100%라 라벨과 겹침)
    P = pd.DataFrame(D['profile'].astype(int), columns=['cooler', 'valve', 'pump', 'acc', 'stable'])
    key = P[['cooler', 'valve', 'pump', 'acc']].astype(str).agg('-'.join, axis=1)
    P['run'] = (key != key.shift()).cumsum()       # 같은 상태 조합이 이어진 묶음 = 그룹
    P['label'] = (P.valve < 100).astype(int)
    S = P[P.stable == 0].copy()

    # ---- 3) 그룹 단위 분할 (발표자료와 동일한 시드)
    rng = np.random.default_rng(42)
    S['split'] = ''
    for c in sorted(S.cooler.unique()):
        nr = S[(S.cooler == c) & (S.label == 0)].run.unique(); rng.shuffle(nr)
        k = len(nr); a, b = round(k * 0.6), round(k * 0.8)
        S.loc[S.run.isin(nr[:a]), 'split'] = 'train'
        S.loc[S.run.isin(nr[a:b]), 'split'] = 'val'
        S.loc[S.run.isin(nr[b:]), 'split'] = 'test'
        for v in [90, 80, 73]:
            ar = S[(S.cooler == c) & (S.valve == v)].run.unique(); rng.shuffle(ar)
            h = len(ar) // 2
            S.loc[S.run.isin(ar[:h]), 'split'] = 'val'
            S.loc[S.run.isin(ar[h:]), 'split'] = 'test'
    # 학습 그룹 중 냉각기 상태별 2개 그룹을 정상 보정용으로 분리
    rng2 = np.random.default_rng(7)
    t = S[S.split == 'train']
    cal = []
    for c in sorted(t.cooler.unique()):
        r = t[t.cooler == c].run.unique(); rng2.shuffle(r); cal += list(r[:2])
    S.loc[S.run.isin(cal), 'split'] = 'calib'

    assert (S.split != '').all() and S.groupby('run').split.nunique().max() == 1
    S.index.name = 'cycle'
    S[['cooler', 'valve', 'pump', 'acc', 'run', 'label', 'split']].to_csv(DATA_DIR / 'split.csv')

    tab = pd.crosstab(S.split, S.valve).reindex(['train', 'calib', 'val', 'test'])[[100, 90, 80, 73]]
    tab = tab.assign(합계=tab.sum(1))
    print('\n사이클 역할 분할 (기대값: 학습 159 / 보정 60 / 검증 630 / 시험 600)')
    print(tab)


if __name__ == '__main__':
    main()
