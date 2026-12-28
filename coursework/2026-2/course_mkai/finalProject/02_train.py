"""2단계: 입력안 8개 x 방법 3개 x 시드 3개 = 72회 학습, 사이클 점수 저장.

사용법:  python 02_train.py            (CPU, 약 15~20분)
         python 02_train.py --device cuda   (GPU 사용 시)
         python 02_train.py --quick     (10Hz·10초·14개 입력만, 9회 학습으로 빠르게 확인)
"""
import argparse, json, time

import numpy as np
import pandas as pd
import torch

from common import (DATA_DIR, RESULT_DIR, SENS17, SENS14, METHODS, SEEDS,
                    load_npz, load_split, build_input, make_windows, train_model, cycle_scores)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--device', default='cpu', choices=['cpu', 'cuda'])
    ap.add_argument('--quick', action='store_true')
    args = ap.parse_args()
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise SystemExit('CUDA를 쓸 수 없습니다. --device cpu 로 실행하세요.')
    torch.set_num_threads(max(1, torch.get_num_threads()))
    RESULT_DIR.mkdir(exist_ok=True)

    D = load_npz(); SP = load_split()
    cycles = SP.index.values                       # 안정 사이클 1,449개
    tr = SP.index[SP.split == 'train'].values      # 정상 학습 159개
    pos = {c: i for i, c in enumerate(cycles)}

    grid = [(hz, sn, sens, wm) for hz in [1, 10] for sn, sens in [('S17', SENS17), ('S14', SENS14)] for wm in ['full', 'w10s']]
    if args.quick:
        grid = [(10, 'S14', SENS14, 'w10s')]

    out, meta = {}, []
    t_all = time.time()
    for hz, sname, sens, wmode in grid:
        X = build_input(D, hz, sens)
        mu = X[tr].reshape(-1, X.shape[2]).mean(0); sd = X[tr].reshape(-1, X.shape[2]).std(0) + 1e-6
        Xw4 = make_windows((X[cycles] - mu) / sd, hz, wmode)
        trw = Xw4[[pos[c] for c in tr]].reshape(-1, Xw4.shape[2], Xw4.shape[3])
        inp = f'{hz}Hz_{wmode}_{sname}'
        for method in METHODS:
            for seed in SEEDS:
                t0 = time.time()
                m, hist = train_model(trw, method, seed, args.device)
                tt = time.time() - t0
                t1 = time.time(); sc, ch = cycle_scores(m, Xw4, args.device); ts = (time.time() - t1) / len(cycles)
                out[f'{inp}|{method}|{seed}'] = sc
                out[f'{inp}|{method}|{seed}|ch'] = ch
                meta.append(dict(input=inp, method=method, seed=seed, n_train_windows=len(trw),
                                 train_sec=round(tt, 1), score_ms_per_cycle=round(ts * 1000, 3),
                                 loss_first=round(hist[0], 4), loss_last=round(hist[-1], 4)))
                print(f"[{len(meta):2d}] {inp:16s} {method} seed{seed}  학습 {tt:5.1f}s  loss {hist[0]:.4f}→{hist[-1]:.4f}", flush=True)

    np.savez_compressed(RESULT_DIR / 'scores.npz', cycles=cycles, **out)
    pd.DataFrame(meta).to_csv(RESULT_DIR / 'train_meta.csv', index=False, encoding='utf-8-sig')
    json.dump(dict(device=args.device, quick=args.quick, torch=torch.__version__,
                   total_min=round((time.time() - t_all) / 60, 1)), open(RESULT_DIR / 'run_info.json', 'w'), indent=1)
    print(f'완료: {len(meta)}회 학습, {(time.time() - t_all) / 60:.1f}분')


if __name__ == '__main__':
    main()
