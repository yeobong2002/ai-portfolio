"""공통 모듈: 센서 정의, 전처리, 모델, 학습, 점수 계산, 운영 규칙 평가.

제조AI실제 기말 프로젝트
주파수 영역 자기지도학습 기반 유압 설비 밸브 이상탐지 (UCI Hydraulic Systems)
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULT_DIR = ROOT / "results"

SENS17 = ['PS1', 'PS2', 'PS3', 'PS4', 'PS5', 'PS6', 'EPS1', 'FS1', 'FS2',
          'TS1', 'TS2', 'TS3', 'TS4', 'VS1', 'CE', 'CP', 'SE']
SENS14 = [s for s in SENS17 if s not in ('CE', 'CP', 'SE')]  # 가상 센서 제외
RATE = {s: (100 if s.startswith('PS') or s == 'EPS1' else 10 if s.startswith('FS') else 1) for s in SENS17}

# 실험 설정 (발표자료 5장과 동일)
EPOCHS, BATCH, LR = 30, 64, 1e-3
MASK_RATIO, LAMBDA = 0.3, 0.5
SEEDS = [0, 1, 2]
METHODS = ['M1', 'M2', 'M3']
RULES = [dict(q=q, smooth=sm, trig=tg)
         for q in [0.95, 0.975, 0.99] for sm in ['raw', 'ema3'] for tg in ['single', 'cons2']]


def rule_id(r):
    return f"q{r['q']}_{r['smooth']}_{r['trig']}"


# ------------------------------------------------------------------ 데이터
def load_npz():
    return np.load(DATA_DIR / "hyd.npz")


def load_split():
    return pd.read_csv(DATA_DIR / "split.csv").set_index("cycle")


def resample(X, rate, hz):
    """X: (사이클, 측정점). 높은 주파수는 구간 평균, 낮은 주파수는 반복으로 hz에 맞춤."""
    X = X.astype(np.float32)
    if rate > hz:
        k = rate // hz
        return X.reshape(len(X), -1, k).mean(2)
    if rate < hz:
        return np.repeat(X, hz // rate, axis=1)
    return X


def build_input(D, hz, sensors):
    return np.stack([resample(D[s], RATE[s], hz) for s in sensors], axis=2)  # (N, T, C)


def make_windows(X, hz, mode):
    """mode='full': 사이클 전체 1개 / 'w10s': 10초 윈도(5초 간격) 11개"""
    if mode == 'full':
        return X[:, None]
    W, st = 10 * hz, 5 * hz
    return np.stack([X[:, i:i + W] for i in range(0, X.shape[1] - W + 1, st)], axis=1)  # (N, K, W, C)


# ------------------------------------------------------------------ 모델
class AE(nn.Module):
    """1D 합성곱 오토인코더 (세 방법 공통 구조)"""

    def __init__(self, C, h=32, z=16):
        super().__init__()
        self.enc = nn.Sequential(nn.Conv1d(C, h, 5, padding=2), nn.GELU(),
                                 nn.Conv1d(h, h, 5, stride=2, padding=2), nn.GELU(),
                                 nn.Conv1d(h, z, 5, stride=2, padding=2))
        self.dec = nn.Sequential(nn.ConvTranspose1d(z, h, 4, stride=2, padding=1), nn.GELU(),
                                 nn.ConvTranspose1d(h, h, 4, stride=2, padding=1), nn.GELU(),
                                 nn.Conv1d(h, C, 5, padding=2))

    def forward(self, x):  # x: (B, T, C)
        T = x.shape[1]
        z = self.enc(x.transpose(1, 2))
        return self.dec(z)[:, :, :T].transpose(1, 2), z


def mask_probs(Xw, r=MASK_RATIO):
    """M3: 센서별 주파수 에너지 순위 → 가릴 확률. 강한 주파수는 덜, 약한 주파수는 더 가림 (평균 r)."""
    spec = (np.abs(np.fft.rfft(Xw, axis=1)) ** 2).mean(0)[1:]  # (F-1, C), DC 제외
    rank = np.argsort(np.argsort(-spec, axis=0), axis=0).astype(np.float32)  # 0 = 가장 강함
    p = 2 * r * rank / max(len(spec) - 1, 1)
    return np.vstack([np.zeros((1, spec.shape[1]), np.float32), np.clip(p, 0, 0.95)]).astype(np.float32)


def freq_mask(x, method, r, P):
    """주파수 일부를 가린 입력 생성. M2: 모든 센서 같은 위치 / M3: 센서별 확률 P"""
    X = torch.fft.rfft(x, dim=1)
    B, F, C = X.shape
    if method == 'M2':
        keep = (torch.rand(B, F, 1, device=x.device) >= r).float().expand(B, F, C).clone()
        keep[:, 0] = 1  # DC(평균) 보존
    else:
        keep = (torch.rand(B, F, C, device=x.device) >= P[None]).float()
    return torch.fft.irfft(X * keep, n=x.shape[1], dim=1)


def train_model(Xw, method, seed, device='cpu'):
    torch.manual_seed(seed); np.random.seed(seed)
    m = AE(Xw.shape[2]).to(device)
    opt = torch.optim.Adam(m.parameters(), LR)
    X = torch.tensor(Xw, device=device)
    P = torch.tensor(mask_probs(Xw), device=device) if method == 'M3' else None
    hist = []
    for _ in range(EPOCHS):
        perm = torch.randperm(len(X)).to(device); tot = 0.0
        for i in range(0, len(X), BATCH):
            xb = X[perm[i:i + BATCH]]
            rec, z = m(xb)
            lrec = ((rec - xb) ** 2).mean()
            loss = lrec
            if method != 'M1':
                xm = freq_mask(xb, method, MASK_RATIO, P)
                rm, zm = m(xm)
                zn_m = nn.functional.normalize(zm.flatten(1), dim=1)
                zn = nn.functional.normalize(z.detach().flatten(1), dim=1)
                lcons = ((zn_m - zn) ** 2).sum(1).mean()      # 가려도 같은 특징
                loss = loss + LAMBDA * (lcons + ((rm - xb) ** 2).mean())  # + 원본 복원
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
            tot += lrec.item() * len(xb)
        hist.append(tot / len(X))
    return m, hist


@torch.no_grad()
def cycle_scores(m, Xw4, device='cpu'):
    """사이클 점수 = 윈도별 복원 오차 중 최댓값. 센서별 오차(최댓값)도 함께 반환."""
    m.eval()
    N, K, T, C = Xw4.shape
    x = torch.tensor(Xw4.reshape(N * K, T, C), device=device)
    rec, _ = m(x)
    err = ((rec - x) ** 2)
    sc = err.mean((1, 2)).cpu().numpy().reshape(N, K).max(1)
    ch = err.mean(1).cpu().numpy().reshape(N, K, C).max(1)
    return sc, ch


# ------------------------------------------------------------------ 운영 규칙 평가
class RuleEvaluator:
    """정상 보정 점수로 기준선을 정하고, 그룹(조건 묶음) 순서대로 평활화·경보 규칙을 적용해 지표 계산"""

    def __init__(self, split_df, cycles):
        self.SP = split_df.loc[cycles]
        self.pos = {c: i for i, c in enumerate(cycles)}
        self.groups = {s: [g.index.values for _, g in self.SP[self.SP.split == s].groupby('run', sort=True)]
                       for s in ['calib', 'val', 'test']}

    @staticmethod
    def smooth(x, mode):
        if mode == 'raw':
            return x
        out = np.empty_like(x); s = x[0]
        for i, v in enumerate(x):
            s = v if i == 0 else 0.5 * v + 0.5 * s   # EMA(span=3): 이번 점수와 직전 평균을 반씩
            out[i] = s
        return out

    @staticmethod
    def alarm(x, thr, trig):
        a = (x > thr).astype(int)
        if trig == 'single':
            return a
        b = np.zeros_like(a); b[1:] = a[1:] & a[:-1]   # 2사이클 연속 초과
        return b

    def threshold(self, score, rule):
        cal = np.concatenate([self.smooth(score[[self.pos[c] for c in g]], rule['smooth']) for g in self.groups['calib']])
        return np.quantile(cal, rule['q'])

    def evaluate(self, score, rule, split):
        thr = self.threshold(score, rule)
        ys, ss, al, sev, delays = [], [], [], [], []
        for g in self.groups[split]:
            x = score[[self.pos[c] for c in g]]
            a = self.alarm(self.smooth(x, rule['smooth']), thr, rule['trig'])
            v = self.SP.loc[g, 'valve'].values
            ys.append((v < 100).astype(int)); ss.append(x); al.append(a); sev.append(v)
            if v[0] < 100:
                hit = np.where(a == 1)[0]
                delays.append(hit[0] if len(hit) else np.nan)
        y, s, a, v = map(np.concatenate, (ys, ss, al, sev))
        n = y == 0
        r = dict(thr=thr, AUROC=roc_auc_score(y, s), AP=average_precision_score(y, s),
                 FPR=a[n].mean(), FP=int(a[n].sum()), F1=f1_score(y, a))
        for lv in [90, 80, 73]:
            m = v == lv
            r[f'AUROC_{lv}'] = roc_auc_score(np.r_[np.zeros(n.sum()), np.ones(m.sum())], np.r_[s[n], s[m]])
            r[f'Rec_{lv}'] = a[m].mean()
        d = np.array(delays, float)
        r['GroupDetect'] = np.mean(~np.isnan(d))
        r['DelayCyc'] = np.nanmean(d) if (~np.isnan(d)).any() else np.nan
        return r
