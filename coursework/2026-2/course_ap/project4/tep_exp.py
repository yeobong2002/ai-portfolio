"""TEP 3단계 실험 공통 코드 (데이터, 모델, 주파수 마스킹, 학습, 평가)"""
import os, copy, time
import numpy as np, pandas as pd, torch, torch.nn as nn
from sklearn.metrics import f1_score, average_precision_score, roc_auc_score

DATA_DIR = 'data/tep'
SIM_FILE = 'data/tep_sim_normal.npz'
FAULT_START, Q, SMOOTH = 160, 0.99, 5
HARD = [3, 9, 15]
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
ALL_COLS = list(range(52))
NO_ANALYZER = list(range(22)) + list(range(41, 52))     # XMEAS1-22 + XMV1-11 (33개)


BRAATZ_URL = 'https://raw.githubusercontent.com/camaramm/tennessee-eastman-profBraatz/master/'


def ensure_braatz():
    """Braatz TEP 데이터(d00~d21, 학습·테스트)가 없으면 GitHub에서 내려받음"""
    import urllib.request
    os.makedirs(DATA_DIR, exist_ok=True)
    for i in range(22):
        for suf in ['', '_te']:
            fp = os.path.join(DATA_DIR, f'd{i:02d}{suf}.dat')
            if not os.path.exists(fp):
                urllib.request.urlretrieve(BRAATZ_URL + os.path.basename(fp), fp)


def load_braatz(i, test=False):
    a = np.loadtxt(os.path.join(DATA_DIR, f'd{i:02d}{"_te" if test else ""}.dat'))
    return a.T if a.shape[0] == 52 else a


def load_all():
    ensure_braatz()
    sim = np.load(SIM_FILE)
    d00 = load_braatz(0)
    train_runs = [d00] + list(sim['train'])            # run 0 = Braatz d00, 이후 시뮬레이션 run
    val_runs = list(sim['val'])
    test = {k: load_braatz(k, True) for k in range(22)}
    return train_runs, val_runs, test


y_te = {k: np.r_[np.zeros(FAULT_START), np.ones(960 - FAULT_START)] if k else np.zeros(960) for k in range(22)}


# ---------------- 전처리 ----------------
def windows(X, win, stride=1):
    return np.stack([X[i:i + win] for i in range(0, len(X) - win + 1, stride)]).astype(np.float32)


class Prep:
    def __init__(self, train_runs, cols):
        self.cols = cols
        A = np.concatenate([r[:, cols] for r in train_runs])
        self.mu, self.sd = A.mean(0), A.std(0)

    def __call__(self, X):
        return (X[:, self.cols] - self.mu) / self.sd


# ---------------- 주파수 마스킹 ----------------
def channel_spectra(train_z, win):
    """정상 학습 윈도의 채널별 평균 파워 스펙트럼 [C, F]"""
    W = torch.tensor(np.concatenate([windows(x, win, stride=win // 2) for x in train_z]))
    P = (torch.fft.rfft(W, dim=1).abs() ** 2).mean(0).T      # [C, F]
    return P.numpy()


class FreqMasker:
    """mode='random'  : 모든 채널·주파수 빈을 같은 확률 r로 마스킹
       mode='adaptive': 채널별 스펙트럼 특성에 따라 마스킹 확률을 다르게 배정
         - 채널 마스킹 비율 r_c : 스펙트럼 엔트로피가 높은(백색잡음형) 채널은 크게, 낮은(에너지 집중형) 채널은 작게
         - 채널 내 빈 확률      : 에너지가 큰 지배 주파수 빈은 보존하고 에너지가 작은 빈을 주로 마스킹
         - 전체 평균 마스킹 비율은 random 과 같게 맞춤 (공정 비교)"""
    def __init__(self, mode, P=None, r=0.3, r_min=0.1, r_max=0.5):
        self.mode, self.r = mode, r
        if mode == 'adaptive':
            Pn = P / P.sum(1, keepdims=True)
            H = -(Pn * np.log(Pn + 1e-12)).sum(1) / np.log(P.shape[1])          # [C] 정규화 엔트로피
            Hn = (H - H.min()) / (H.max() - H.min() + 1e-12)
            r_c = r_min + (r_max - r_min) * Hn
            w = 1 - Pn / Pn.max(1, keepdims=True)                                # 약한 빈일수록 1에 가까움
            w[:, 0] = 0                                                          # DC(평균) 성분은 마스킹하지 않음
            p = r_c[:, None] * w / w.mean(1, keepdims=True)
            p = np.clip(p * (r / p.mean()), 0, 0.95)
            self.p = torch.tensor(p.T, dtype=torch.float32)                      # [F, C]

    def __call__(self, x):
        Xf = torch.fft.rfft(x, dim=1)                                           # [B, F, C]
        if self.mode == 'random':
            keep = (torch.rand(Xf.shape, device=x.device) > self.r).float()
            keep[:, 0] = 1
        else:
            keep = (torch.rand(Xf.shape, device=x.device) > self.p.to(x.device)).float()
        return torch.fft.irfft(Xf * keep, n=x.size(1), dim=1)


# ---------------- 모델 ----------------
class TransformerAE(nn.Module):
    def __init__(self, d=52, win=30, dm=64, z=16, nhead=4, nl=2, p=.2):
        super().__init__()
        self.inp = nn.Linear(d, dm)
        self.pos = nn.Parameter(torch.randn(1, win, dm) * .02)
        mk = lambda: nn.TransformerEncoderLayer(dm, nhead, dm * 2, p, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(mk(), nl, enable_nested_tensor=False)
        self.to_z, self.from_z = nn.Linear(dm, z), nn.Sequential(nn.GELU(), nn.Linear(z, dm))
        self.decoder = nn.TransformerEncoder(mk(), 1, enable_nested_tensor=False)
        self.out = nn.Linear(dm, d)

    def encode(self, x):
        return self.to_z(self.encoder(self.inp(x) + self.pos))

    def forward(self, x, return_z=False):
        z = self.encode(x)
        y = self.out(self.decoder(self.from_z(z) + self.pos))
        return (y, z) if return_z else y


def augment(x):
    scale = 1 + (torch.rand(x.size(0), 1, x.size(2), device=x.device) - .5) * .1
    return x * scale + torch.randn_like(x) * .05


def train(W_tr, W_va, d, win, seed, masker=None, lam=0.1, epochs=200, patience=15, bs=128, lr=1e-3, wd=1e-4,
          max_steps_per_epoch=None):
    torch.manual_seed(seed); np.random.seed(seed)
    m = TransformerAE(d=d, win=win).to(DEVICE)
    opt = torch.optim.AdamW(m.parameters(), lr=lr, weight_decay=wd)
    tr, va = torch.tensor(W_tr, device=DEVICE), torch.tensor(W_va, device=DEVICE)
    best, state, wait, hist = 1e9, None, 0, []
    for ep in range(epochs):
        m.train(); perm = torch.randperm(len(tr), device=DEVICE)
        if max_steps_per_epoch:
            perm = perm[:max_steps_per_epoch * bs]
        tl = 0
        for i in range(0, len(perm), bs):
            xb = tr[perm[i:i + bs]]
            y0, z0 = m(augment(xb), return_z=True)
            loss = ((y0 - xb) ** 2).mean()
            if masker is not None:                                   # 주파수 마스킹 뷰: 재구성 + 잠재 일관성
                y1, z1 = m(masker(augment(xb)), return_z=True)
                loss = loss + ((y1 - xb) ** 2).mean() + lam * ((z1 - z0.detach()) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); tl += loss.item() * len(xb)
        m.eval()
        with torch.no_grad():
            vl = np.mean([((m(va[i:i + 1024]) - va[i:i + 1024]) ** 2).mean().item() for i in range(0, len(va), 1024)])
        hist.append((tl / len(perm), vl))
        if vl < best - 1e-5:
            best, state, wait = vl, copy.deepcopy(m.state_dict()), 0
        else:
            wait += 1
            if wait >= patience:
                break
    m.load_state_dict(state)
    return m, np.array(hist)


# ---------------- 점수 / 평가 ----------------
def smooth(s, k=SMOOTH):
    c = np.cumsum(np.r_[np.zeros(k), s]); out = (c[k:] - c[:-k]) / k
    out[:k - 1] = np.cumsum(s[:k - 1]) / np.arange(1, k)
    return out


@torch.no_grad()
def score(m, X, win):
    m.eval(); W = torch.tensor(windows(X, win), device=DEVICE)
    e = np.concatenate([((m(W[i:i + 1024]) - W[i:i + 1024]) ** 2).mean((1, 2)).cpu().numpy() for i in range(0, len(W), 1024)])
    return smooth(np.r_[np.full(win - 1, e[0]), e])


def evaluate(scores, thr, faults=range(1, 22)):
    ks = [0] + list(faults)
    y = np.concatenate([y_te[k] for k in ks]); s = np.concatenate([scores[k] for k in ks]); p = (s > thr).astype(int)
    far = np.mean(np.concatenate([(scores[k] > thr)[y_te[k] == 0] for k in ks]))
    return {'F1': f1_score(y, p), 'PR-AUC': average_precision_score(y, s), 'ROC-AUC': roc_auc_score(y, s), 'FAR': far,
            'DR': np.mean(np.concatenate([(scores[k] > thr)[y_te[k] == 1] for k in faults]))}


def dr_at_far(scores, far=.05, faults=range(1, 22)):
    thr = np.quantile(scores[0], 1 - far)
    return np.mean([(scores[k][y_te[k] == 1] > thr).mean() for k in faults])


def per_fault_dr(scores, thr):
    return pd.Series({f'IDV{k}': (scores[k][y_te[k] == 1] > thr).mean() for k in range(1, 22)})


def experiment(train_runs, val_runs, test, n_runs=1, win=30, cols=ALL_COLS, mask=None, seeds=(0, 1, 2), lam=0.1,
               max_steps_per_epoch=None, verbose=True):
    """하나의 실험 설정을 시드별로 학습·평가해 결과 dict 리스트 반환"""
    runs = train_runs[:n_runs]
    prep = Prep(runs, cols)
    tr_z, va_z = [prep(r) for r in runs], [prep(r) for r in val_runs]
    W_tr = np.concatenate([windows(x, win) for x in tr_z]); W_va = np.concatenate([windows(x, win) for x in va_z])
    masker = None
    if mask == 'random':
        masker = FreqMasker('random')
    elif mask == 'adaptive':
        masker = FreqMasker('adaptive', channel_spectra(tr_z, win))
    out = []
    for s in seeds:
        t0 = time.time()
        m, h = train(W_tr, W_va, len(cols), win, s, masker, lam=lam, max_steps_per_epoch=max_steps_per_epoch)
        thr = np.quantile(np.concatenate([score(m, x, win)[win - 1:] for x in va_z]), Q)
        sc = {k: score(m, prep(test[k]), win) for k in range(22)}
        easy = [k for k in range(1, 22) if k not in HARD]
        r = evaluate(sc, thr)
        r.update({'DR@FAR5%': dr_at_far(sc), 'DR@FAR5% (excl. 3,9,15)': dr_at_far(sc, faults=easy),
                  'epochs': len(h), 'sec': time.time() - t0, 'seed': s})
        r['_perfault'] = per_fault_dr(sc, thr); r['_hist'] = h
        out.append(r)
        if verbose:
            print(f"  seed{s}: {len(h)}ep {r['sec']:.0f}s | FAR {r['FAR']:.3f} DR {r['DR']:.3f} PR-AUC {r['PR-AUC']:.3f} DR@FAR5% {r['DR@FAR5%']:.3f}")
    return out


METRICS = ['FAR', 'DR', 'F1', 'PR-AUC', 'ROC-AUC', 'DR@FAR5%', 'DR@FAR5% (excl. 3,9,15)']


def summarize(results):
    rows = {}
    for name, res in results.items():
        df = pd.DataFrame([{k: v for k, v in r.items() if not k.startswith('_')} for r in res])
        rows[name] = df[METRICS].mean().map('{:.3f}'.format) + ' ± ' + df[METRICS].std().map('{:.3f}'.format)
    return pd.DataFrame(rows).T
