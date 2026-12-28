"""3단계: 운영안 12개 적용 → 2단계 구성 선정(검증) → 시험 세트 평가 → 결과 요약.

사용법:  python 03_evaluate.py
결과:    results/summary.txt (발표자료 수치와 비교할 요약), results/*.csv
"""
import itertools, json

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, f1_score

from common import (RESULT_DIR, METHODS, SEEDS, RULES, SENS14, rule_id,
                    load_npz, load_split, RuleEvaluator)

pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
LINES = []


def say(*a):
    s = ' '.join(str(x) for x in a); print(s); LINES.append(s)


def main():
    S = np.load(RESULT_DIR / 'scores.npz'); SP = load_split()
    cycles = S['cycles']; ev = RuleEvaluator(SP, cycles)
    meta = pd.read_csv(RESULT_DIR / 'train_meta.csv')
    inputs = list(dict.fromkeys(meta.input))

    # ---- 검증 세트: 모든 입력·방법·시드·운영안
    rows = []
    for inp, me, sd in itertools.product(inputs, METHODS, SEEDS):
        sc = S[f'{inp}|{me}|{sd}']
        for ru in RULES:
            rows.append(dict(input=inp, method=me, seed=sd, rule=rule_id(ru), **ev.evaluate(sc, ru, 'val')))
    val = pd.DataFrame(rows); val.to_csv(RESULT_DIR / 'val_all.csv', index=False, encoding='utf-8-sig')
    agg = val.groupby(['input', 'method', 'rule']).mean(numeric_only=True).reset_index()

    # ---- 1단계: 입력·방법 (운영안 중 하나라도 FPR 5% 이하 & AUROC 최고)
    im = agg.groupby(['input', 'method']).agg(AUROC=('AUROC', 'first'), minFPR=('FPR', 'min')).reset_index()
    im['feasible'] = im.minFPR <= 0.05
    im = im.sort_values('AUROC', ascending=False)
    sel = im[im.feasible].iloc[0]
    # ---- 2단계: 운영안 (FPR 5% 이하 중 밸브 90% 탐지율 최고, 같으면 지연 짧은 것)
    rr = agg[(agg.input == sel.input) & (agg.method == sel.method)].copy()
    rr['feasible'] = rr.FPR <= 0.05
    rsel = rr[rr.feasible].sort_values(['Rec_90', 'DelayCyc'], ascending=[False, True]).iloc[0]
    rule = [r for r in RULES if rule_id(r) == rsel.rule][0]

    say('=' * 70); say('[1] 개발 실험 (검증 세트, 시드 평균)')
    say(f'구성 수: {len(agg)}  /  FPR 5% 이하 구성: {(agg.FPR <= 0.05).sum()}  /  1단계 통과 입력·방법: {im.feasible.sum()}/{len(im)}')
    say(f'선정: 입력={sel.input}, 방법={sel.method}, 운영안={rsel.rule}')
    say(f'검증 AUROC={sel.AUROC:.4f}, FPR={rsel.FPR:.2%}, 탐지율 90/80/73={rsel.Rec_90:.2%}/{rsel.Rec_80:.2%}/{rsel.Rec_73:.2%}, 지연={rsel.DelayCyc:.2f}사이클')

    # ---- 입력·방법별 AUROC 표 (운영안과 무관)
    tab = agg[agg.rule == rule_id(RULES[0])].pivot(index='input', columns='method', values='AUROC')
    say('\n[2] 입력·방법별 검증 AUROC'); say(tab.round(4).to_string())
    f = agg[agg.rule == rule_id(RULES[0])].copy()
    f[['hz', 'win', 'sens']] = f.input.str.split('_', expand=True)
    for col, a, b in [('win', 'full', 'w10s'), ('hz', '1Hz', '10Hz'), ('sens', 'S17', 'S14')]:
        g = f.groupby(col).AUROC.mean()
        if a in g and b in g:
            say(f'  요인 {col}: {a} {g[a]:.3f} → {b} {g[b]:.3f}')

    # ---- 운영안 비교 (선정 입력·방법)
    say('\n[3] 운영안 비교 (선정 입력·방법, 검증)')
    say(rr.sort_values('Rec_90', ascending=False)[['rule', 'FPR', 'Rec_90', 'Rec_73', 'DelayCyc', 'feasible']].round(4).to_string(index=False))

    # ---- 방법 비교: 선정 입력·운영안 고정, 검증 + 시험
    rows = []
    for split in ['val', 'test']:
        for me in METHODS:
            for sd in SEEDS:
                rows.append(dict(split=split, method=me, seed=sd, **ev.evaluate(S[f'{sel.input}|{me}|{sd}'], rule, split)))
    cmp = pd.DataFrame(rows); cmp.to_csv(RESULT_DIR / 'method_compare.csv', index=False, encoding='utf-8-sig')
    g = cmp.groupby(['split', 'method'])
    say('\n[4] 방법 비교 (선정 입력·운영안 고정, 시드 평균 ± 표준편차)')
    for (sp, me), d in g:
        say(f'  {sp:4s} {me}: AUROC {d.AUROC.mean():.4f} ± {d.AUROC.std():.4f}   AUROC_90 {d.AUROC_90.mean():.4f}')

    # ---- 최종 시험 (선정 구성)
    t = cmp[(cmp.split == 'test') & (cmp.method == sel.method)]
    say('\n[5] 최종 시험 (선정 구성, 시드 3개)')
    for k in ['AUROC', 'AUROC_90', 'FPR', 'Rec_90', 'Rec_80', 'Rec_73', 'F1', 'GroupDetect']:
        say(f'  {k:12s} {t[k].mean():.4f} ± {t[k].std():.4f}')
    say(f'  오경보 수(정상 60개 중) 평균 {t.FP.mean():.1f},  임계값 {t.thr.min():.4f}~{t.thr.max():.4f}')

    # ---- 기준선
    te = SP[SP.split == 'test']; y = (te.valve < 100).astype(int).values
    say(f'\n[6] 기준선: 항상 경보 F1 = {f1_score(y, np.ones_like(y)):.4f} (FPR 100%)')
    D = load_npz(); iv = SP.index[SP.split == 'val'].values; it = te.index.values
    yv = (SP.loc[iv, 'valve'] < 100).astype(int).values
    best = None
    for s in ['PS1', 'PS2', 'PS3', 'PS4', 'PS5', 'PS6', 'EPS1', 'FS1', 'FS2', 'TS1', 'TS2', 'TS3', 'TS4', 'VS1', 'CE', 'CP', 'SE']:
        for nm, fn in [('평균', lambda X: X.mean(1)), ('표준편차', lambda X: X.std(1))]:
            au = roc_auc_score(yv, fn(D[s][iv])); sign = 1 if au >= 0.5 else -1
            if best is None or max(au, 1 - au) > best[0]:
                best = (max(au, 1 - au), s, nm, sign, fn)
    say(f'    단순 통계({best[1]} {best[2]}, 검증으로 선택): 검증 AUROC {best[0]:.4f} → 시험 AUROC {roc_auc_score(y, best[4](D[best[1]][it]) * best[3]):.4f}')

    # ---- 오경보 원인: 시드 0의 시험 오경보가 난 운전조건
    sc = S[f'{sel.input}|{sel.method}|0']; thr = ev.threshold(sc, rule); fa = []
    for gg in ev.groups['test']:
        a = ev.alarm(ev.smooth(sc[[ev.pos[c] for c in gg]], rule['smooth']), thr, rule['trig'])
        for c, ai in zip(gg, a):
            r = SP.loc[c]
            if r.valve == 100 and ai:
                fa.append(f'냉각기{r.cooler}%·펌프{r.pump}·어큐뮬레이터{r.acc}bar')
    say(f'\n[7] 시드 0 시험 오경보 {len(fa)}개의 운전조건: {pd.Series(fa).value_counts().to_dict() if fa else "없음"}')
    say(f'    판정 시간(모델 점수): 사이클당 평균 {meta.score_ms_per_cycle.mean():.2f} ms,  학습 1회 평균 {meta.train_sec.mean():.1f} s')

    # ---- 센서별 오차 구분력 (선정 구성, 시드 0, 검증) — 14개 센서 입력일 때만
    if sel.input.endswith('S14'):
        ch = S[f'{sel.input}|{sel.method}|0|ch']; vm = SP.loc[iv]; p = [ev.pos[c] for c in iv]
        n = (vm.valve == 100).values; ma = (vm.valve < 100).values
        res = {s: roc_auc_score(np.r_[np.zeros(n.sum()), np.ones(ma.sum())], np.r_[ch[p, j][n], ch[p, j][ma]]) for j, s in enumerate(SENS14)}
        top = sorted(res.items(), key=lambda kv: -kv[1])[:3]
        say('\n[8] 센서별 복원 오차 AUROC 상위 3: ' + ', '.join(f'{k} {v:.3f}' for k, v in top))

    json.dump(dict(input=sel.input, method=sel.method, rule=rsel.rule), open(RESULT_DIR / 'selected.json', 'w'), indent=1)
    (RESULT_DIR / 'summary.txt').write_text('\n'.join(LINES), encoding='utf-8')
    say('\n요약 저장: results/summary.txt')


if __name__ == '__main__':
    main()
