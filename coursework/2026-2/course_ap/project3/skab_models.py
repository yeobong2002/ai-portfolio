"""
SKAB 이상탐지 모델 2종
  1) GMMDetector    : 가우시안 혼합 모델 (밀도 기반)
  2) LSTMAEDetector : LSTM 오토인코더    (재구성 오차 기반)

두 모델 모두 같은 사용법을 따른다.
    det.fit(data)            # data = skab_preprocess.prepare_all() 결과 (파일별 dict 리스트)
    out = det.score(data)    # 파일별 {"train": 학습 구간 점수, "test": 테스트 구간 점수}
점수는 클수록 이상하다.
"""
import numpy as np
from sklearn.mixture import GaussianMixture

from skab_preprocess import make_windows


# ──────────────────────────────────────────────
# 1) 가우시안 혼합 모델(GMM): 정상 데이터의 확률 분포를 학습 → 확률(밀도)이 낮을수록 이상
# ──────────────────────────────────────────────
class GMMDetector:
    """
    파일마다 가우시안 혼합 모델을 따로 학습한다 (실험마다 정상 상태가 다르기 때문, EDA 발견 3).
    이상 점수 = -log p(x)  : 정상 분포에서 나올 확률이 낮을수록 점수가 크다.
    """

    def __init__(self, n_components=3, covariance_type="full", random_state=0):
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.random_state = random_state
        self.models = {}

    def fit(self, data):
        for d in data:
            # 학습 행이 적은 파일(other/2.csv: 104행)도 안정적으로 학습되도록 reg_covar를 조금 크게
            m = GaussianMixture(n_components=self.n_components,
                                covariance_type=self.covariance_type,
                                reg_covar=1e-3, random_state=self.random_state)
            m.fit(d["X_train"])
            self.models[d["file"]] = m
        return self

    def score(self, data):
        out = {}
        for d in data:
            m = self.models[d["file"]]
            out[d["file"]] = {"train": -m.score_samples(d["X_train"]),
                              "test": -m.score_samples(d["X_test"])}
        return out


# ──────────────────────────────────────────────
# 2) LSTM 오토인코더: 60초 윈도우를 압축했다가 복원 → 복원 오차가 클수록 이상
# ──────────────────────────────────────────────
def _torch():
    import torch  # PyTorch가 없을 때 가우시안 혼합 모델만이라도 쓸 수 있도록 함수 안에서 import
    return torch


def build_lstm_ae(n_features, hidden=64, latent=32):
    torch = _torch()
    nn = torch.nn

    class LSTMAE(nn.Module):
        """
        인코더: (배치, L, 8) → LSTM → 마지막 은닉 상태 → 잠재 벡터(latent)
        디코더: 잠재 벡터를 L번 복제 → LSTM → Linear → (배치, L, 8)
        """
        def __init__(self):
            super().__init__()
            self.enc = nn.LSTM(n_features, hidden, batch_first=True)
            self.to_latent = nn.Linear(hidden, latent)
            self.dec = nn.LSTM(latent, hidden, batch_first=True)
            self.out = nn.Linear(hidden, n_features)

        def forward(self, x):
            L = x.size(1)
            _, (h, _) = self.enc(x)                     # h: (1, 배치, hidden) = 윈도우 전체 요약
            z = self.to_latent(h[-1])                   # (배치, latent)  ← 잠재 벡터
            z_seq = z.unsqueeze(1).repeat(1, L, 1)      # (배치, L, latent) 시점마다 같은 z 입력
            y, _ = self.dec(z_seq)
            return self.out(y)                          # (배치, L, 8) 복원 결과

    return LSTMAE()


class LSTMAEDetector:
    """
    - 학습: 34개 파일의 학습 구간 윈도우를 모두 모아 모델 하나를 학습
            (파일별로 정규화했으므로 파일 간 기준값 차이는 이미 제거됨, 파일당 400행은 너무 적음)
    - 점수: 시점 t의 점수 = t로 끝나는 윈도우에서 '마지막 시점'의 복원 오차(센서 평균 제곱오차)
    - 윈도우가 없는 시점(긴 공백 직후 59초 등): 그 구간의 첫 윈도우에서 해당 위치의 오차를 사용,
      구간 자체가 L보다 짧으면 가장 가까운 시점의 점수로 채움
    """

    def __init__(self, L=60, hidden=64, latent=32, epochs=30, batch_size=128,
                 lr=1e-3, patience=5, seed=0, device=None, verbose=True):
        self.L, self.hidden, self.latent = L, hidden, latent
        self.epochs, self.batch_size, self.lr, self.patience = epochs, batch_size, lr, patience
        self.seed, self.verbose = seed, verbose
        self.device = device
        self.model = None
        self.history = []

    def fit(self, data):
        torch = _torch()
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        # 재현성: 미니배치 섞는 순서를 항상 CPU 난수 생성기로 만든다.
        #   GPU에서 randperm을 만들면 CPU와 다른 난수열이 나와, 같은 seed라도 결과가 달라지기 때문.
        self._gen = torch.Generator().manual_seed(self.seed)
        torch.backends.cudnn.deterministic = True     # GPU 연산도 가능한 한 같은 결과가 나오도록
        torch.backends.cudnn.benchmark = False
        if self.device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"

        W = np.concatenate([make_windows(d["X_all"], d["segment"], self.L, 0, d["n_train"])[0]
                            for d in data]).astype(np.float32)
        idx = np.random.permutation(len(W))
        n_val = int(len(W) * 0.1)                         # 10%는 검증용(조기 종료 판단)
        W_val, W_tr = W[idx[:n_val]], W[idx[n_val:]]
        if self.verbose:
            print(f"[LSTM 오토인코더] 학습 윈도우 {len(W_tr)}개, 검증 {len(W_val)}개, device={self.device}")

        self.model = build_lstm_ae(W.shape[2], self.hidden, self.latent).to(self.device)
        opt = torch.optim.Adam(self.model.parameters(), lr=self.lr)
        loss_fn = torch.nn.MSELoss()
        Xtr = torch.tensor(W_tr, device=self.device)
        Xva = torch.tensor(W_val, device=self.device)

        best, best_state, wait = np.inf, None, 0
        for ep in range(1, self.epochs + 1):
            self.model.train()
            perm = torch.randperm(len(Xtr), generator=self._gen).to(self.device)  # CPU에서 섞고 GPU로 이동
            tr_loss = 0.0
            for i in range(0, len(Xtr), self.batch_size):
                xb = Xtr[perm[i:i + self.batch_size]]
                opt.zero_grad()
                loss = loss_fn(self.model(xb), xb)        # 입력 자신을 복원하도록 학습
                loss.backward()
                opt.step()
                tr_loss += loss.item() * len(xb)
            tr_loss /= len(Xtr)
            va_loss = self._recon_error(Xva).mean()
            self.history.append((ep, tr_loss, va_loss))
            if self.verbose:
                print(f"  epoch {ep:2d}  train {tr_loss:.4f}  val {va_loss:.4f}")
            if va_loss < best - 1e-4:                     # 검증 오차가 좋아지면 저장
                best, wait = va_loss, 0
                best_state = {k: v.detach().clone() for k, v in self.model.state_dict().items()}
            else:
                wait += 1
                if wait >= self.patience:                 # patience번 연속 개선 없으면 종료
                    if self.verbose:
                        print(f"  조기 종료 (best val {best:.4f})")
                    break
        self.model.load_state_dict(best_state)
        return self

    def _recon_error(self, X, per_step=False, batch=1024):
        """윈도우별 복원 오차. per_step=True면 (윈도우 수, L) 시점별 오차."""
        torch = _torch()
        self.model.eval()
        errs = []
        with torch.no_grad():
            for i in range(0, len(X), batch):
                xb = X[i:i + batch]
                e = ((self.model(xb) - xb) ** 2).mean(dim=2)   # 센서 평균 → (배치, L)
                errs.append(e if per_step else e.mean(dim=1))
        return torch.cat(errs).cpu().numpy()

    def _point_scores(self, d):
        """파일 하나의 모든 시점 점수 (길이 = 전체 행 수)."""
        torch = _torch()
        X_all, seg, L = d["X_all"], d["segment"], self.L
        score = np.full(len(X_all), np.nan)

        W, end_idx = make_windows(X_all, seg, L)
        if len(W):
            E = self._recon_error(torch.tensor(W.astype(np.float32), device=self.device), per_step=True)
            score[end_idx] = E[:, -1]                    # 윈도우 마지막 시점의 오차

            # 각 구간의 처음 L-1개 시점: 그 구간 첫 윈도우의 해당 위치 오차 사용
            for s in np.unique(seg):
                rows = np.where(seg == s)[0]
                if len(rows) < L:
                    continue
                first_w = np.where(end_idx == rows[0] + L - 1)[0][0]
                score[rows[:L - 1]] = E[first_w, :L - 1]

        # 그래도 비어 있는 시점(L보다 짧은 구간): 가까운 시점 점수로 채움
        s = np.asarray(score, dtype=float)
        if np.isnan(s).any():
            import pandas as pd
            s = pd.Series(s).ffill().bfill().to_numpy()
        return s

    def score(self, data):
        out = {}
        for d in data:
            s = self._point_scores(d)
            out[d["file"]] = {"train": s[:d["n_train"]], "test": s[d["n_train"]:]}
        return out
