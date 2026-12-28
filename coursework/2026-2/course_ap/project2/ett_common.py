"""
ETT 프로젝트 공통 모듈

  - CONFIG        : 모든 실험 설정 (여기 한 곳만 고치면 전체에 반영)
  - 데이터 처리   : 로드 → 6:2:2 분할 → 정규화 → 슬라이딩 윈도우
  - 모델          : RNN / LSTM / GRU (셀 종류만 다르고 구조는 동일)
                    + 인스턴스 정규화 (입력 구간마다 자기 평균·표준편차로 정규화 후 되돌림)
  - 학습 / 평가   : 조기 종료 학습, °C 단위 예측, MAE·MSE·RMSE·R²
  - Naive 기준선  : 마지막 OT 값을 24시간 동안 그대로 유지하는 예측

step1_eda.py, step2_compare.py 가 이 파일을 import 해서 사용한다.
"""

import copy
import os
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

# ==================================================================
# 실험 설정 (1단계 결정사항 + 2단계 기본 하이퍼파라미터)
# ==================================================================
CONFIG = {
    # --- 1단계: 데이터와 문제 정의 ---
    "dataset": "ETTh1",
    "features": ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"],  # 입력변수 X (7개)
    "target": "OT",               # 예측변수 Y
    "split": (0.6, 0.2, 0.2),     # 학습 / 검증 / 테스트 비율 (시간 순서)
    "seq_len": 96,                # 입력: 과거 96시간
    "pred_len": 24,               # 출력: 미래 24시간
    "norm": "instance",           # 정규화 방식: "instance"(기본) / "global"(이전 방식, 비교용)

    # --- 2단계: 기본 하이퍼파라미터 (세 모델 공통) ---
    "hidden_size": 64,
    "num_layers": 2,
    "dropout": 0.1,
    "lr": 1e-3,
    "batch_size": 64,
    "epochs": 50,                 # 최대 epoch
    "patience": 7,                # 검증 손실이 7 epoch 연속 개선 없으면 조기 종료
    "grad_clip": 1.0,             # 기울기 클리핑 (RNN 계열의 기울기 폭주 방지)
    "seeds": [0, 1, 2],           # 시드 3개 반복 → 평균 ± 표준편차
}

DATA_URL = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/{}.csv"
DATA_DIR = "data"
RESULT_DIR = "results"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed):
    """난수 고정: 같은 시드면 같은 결과가 나오도록 한다 (재현성)."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # GPU 연산을 결정적으로 만들어 재현성을 높인다 (속도는 약간 느려질 수 있음)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def device_info():
    if DEVICE.type == "cuda":
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU  ※ GPU가 인식되지 않았습니다. PyTorch CUDA 버전 설치를 확인하세요."


# ==================================================================
# 데이터
# ==================================================================
def load_dataframe(name):
    """CSV를 읽는다. 처음 한 번만 인터넷에서 받아 data/ 폴더에 저장하고 이후에는 로컬 파일 사용."""
    os.makedirs(DATA_DIR, exist_ok=True)
    local = os.path.join(DATA_DIR, f"{name}.csv")
    if not os.path.exists(local):
        print(f"{name}.csv 다운로드 중...")
        pd.read_csv(DATA_URL.format(name)).to_csv(local, index=False)
    return pd.read_csv(local, parse_dates=["date"])


def split_points(n_rows, ratios):
    """6:2:2 분할 경계 계산. 학습·테스트는 비율로 자르고(소수점 버림) 검증은 나머지.
    ETTh1(17,420행) → 학습 10,452 / 검증 3,484 / 테스트 3,484
    """
    n_train = int(n_rows * ratios[0])
    n_test = int(n_rows * ratios[2])
    n_val = n_rows - n_train - n_test
    return n_train, n_train + n_val, n_rows       # 학습 끝, 검증 끝, 테스트 끝


class WindowDataset(Dataset):
    """슬라이딩 윈도우: 한 칸씩 밀면서 (입력, 정답) 묶음을 만든다.
    x: 과거 seq_len 시점의 입력변수 7개   → 모양 (seq_len, 7)
    y: 그 다음 pred_len 시점의 OT        → 모양 (pred_len,)
    """

    def __init__(self, x_data, y_data, seq_len, pred_len):
        self.x, self.y = x_data, y_data
        self.seq_len, self.pred_len = seq_len, pred_len

    def __len__(self):
        return len(self.x) - self.seq_len - self.pred_len + 1

    def __getitem__(self, i):
        s, p = self.seq_len, self.pred_len
        return (torch.from_numpy(self.x[i:i + s]),
                torch.from_numpy(self.y[i + s:i + s + p]))


def prepare_data(cfg, verbose=True):
    """데이터 로드 → 분할 → 정규화 → DataLoader 3개 반환.

    반환값
      loaders : {"train", "val", "test"} DataLoader
      inverse : (OT 평균, OT 표준편차) — 예측값을 °C로 되돌릴 때 사용
    """
    df = load_dataframe(cfg["dataset"])
    values = df[cfg["features"]].values.astype(np.float32)
    target_idx = cfg["features"].index(cfg["target"])
    tr_end, va_end, te_end = split_points(len(df), cfg["split"])

    # 전역 정규화: 평균·표준편차는 반드시 '학습 구간'으로만 계산 (데이터 누수 방지)
    #   - norm="global"   : 모델이 이 값을 그대로 입력받는다 (이전 방식)
    #   - norm="instance" : 모델 안에서 구간별로 한 번 더 정규화한다.
    #                       여기서의 전역 정규화는 변수 간 단위를 맞춰 손실(MSE) 크기를
    #                       두 방식에서 같게 유지하는 역할만 한다.
    mean = values[:tr_end].mean(axis=0)
    std = values[:tr_end].std(axis=0)
    scaled = ((values - mean) / std).astype(np.float32)
    y_all = scaled[:, target_idx]

    # 검증·테스트의 첫 예측에도 과거 seq_len개가 필요 → 앞 구간을 seq_len만큼 겹쳐 가져온다.
    # (겹친 부분은 '입력'으로만 쓰이고, 정답은 항상 해당 구간 안에 있으므로 누수가 아님)
    s = cfg["seq_len"]
    ranges = {"train": (0, tr_end), "val": (tr_end - s, va_end), "test": (va_end - s, te_end)}

    loaders = {}
    for name, (a, b) in ranges.items():
        ds = WindowDataset(scaled[a:b], y_all[a:b], s, cfg["pred_len"])
        loaders[name] = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=(name == "train"))

    if verbose:
        dates = df["date"]
        norm_label = {"instance": "인스턴스 정규화", "global": "전역 정규화"}[cfg["norm"]]
        print(f"데이터: {cfg['dataset']} ({len(df):,}행) | 입력 {s}시간 → 예측 {cfg['pred_len']}시간"
              f" | {norm_label}")
        spans = {"train": ("학습", 0, tr_end), "val": ("검증", tr_end, va_end),
                 "test": ("테스트", va_end, te_end)}
        for key, (label, lo, hi) in spans.items():
            print(f"  {label}: {dates.iloc[lo]:%Y-%m-%d} ~ {dates.iloc[hi - 1]:%Y-%m-%d}"
                  f"  ({hi - lo:,}시간, 샘플 {len(loaders[key].dataset):,}개)")

    inverse = (float(mean[target_idx]), float(std[target_idx]))
    return loaders, inverse


# ==================================================================
# 모델: RNN / LSTM / GRU
#   세 모델은 '순환 셀 종류'만 다르고 나머지 구조는 완전히 같다 → 동일 조건 비교
#
#   입력 (B, 96, 7)
#     → [인스턴스 정규화] 구간마다 자기 평균·표준편차로 정규화
#     → 순환층 2개 → 마지막 시점 은닉상태 (B, 64) → 선형층 → (B, 24)
#     → [되돌리기] OT의 구간 평균·표준편차로 원래 수준으로 복원
# ==================================================================
class RecurrentForecaster(nn.Module):
    CELLS = {"RNN": nn.RNN, "LSTM": nn.LSTM, "GRU": nn.GRU}

    def __init__(self, cell, n_features, hidden_size, num_layers, dropout, pred_len,
                 instance_norm=True, target_idx=-1, eps=1e-5):
        super().__init__()
        self.instance_norm = instance_norm
        self.target_idx = target_idx          # 되돌릴 때 사용할 변수(OT)의 위치
        self.eps = eps                        # 표준편차가 0에 가까울 때 0으로 나누기 방지
        self.rnn = self.CELLS[cell](
            input_size=n_features,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,                               # 입력 모양을 (배치, 시간, 변수)로 사용
            dropout=dropout if num_layers > 1 else 0.0,     # dropout은 층 '사이'에 적용되므로 1층이면 0
        )
        self.head = nn.Linear(hidden_size, pred_len)        # 은닉상태 64개 → 미래 24시간

    def forward(self, x):                   # x: (B, seq_len, n_features)
        if self.instance_norm:
            # ① 구간별 통계: 96시간 축(dim=1)을 따라 변수마다 평균·표준편차 계산 → (B, 1, 7)
            mean = x.mean(dim=1, keepdim=True)
            std = torch.sqrt(x.var(dim=1, keepdim=True, unbiased=False) + self.eps)
            # ② 구간 기준 정규화: 온도 '수준'은 지우고 '변화 모양'만 남긴다
            x = (x - mean) / std

        out, _ = self.rnn(x)                # out: (B, seq_len, hidden) — 모든 시점의 은닉상태
        last = out[:, -1, :]                # 마지막 시점만 사용: 96시간을 다 읽은 뒤의 '요약'
        pred = self.head(last)              # (B, pred_len)

        if self.instance_norm:
            # ③ 되돌리기: 예측(상대값) × OT 구간 표준편차 + OT 구간 평균
            t = self.target_idx
            pred = pred * std[:, :, t] + mean[:, :, t]      # std[:, :, t]: (B, 1) → 24개 시점에 공통 적용
        return pred


def build_model(cell, cfg):
    model = RecurrentForecaster(cell, len(cfg["features"]), cfg["hidden_size"],
                                cfg["num_layers"], cfg["dropout"], cfg["pred_len"],
                                instance_norm=(cfg["norm"] == "instance"),
                                target_idx=cfg["features"].index(cfg["target"]))
    return model.to(DEVICE)


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


# ==================================================================
# 학습
# ==================================================================
def _run_epoch(model, loader, loss_fn, optimizer=None, grad_clip=None):
    """optimizer가 있으면 학습, 없으면 검증. 정규화된 값 기준 평균 MSE를 반환."""
    training = optimizer is not None
    model.train(training)
    total, n = 0.0, 0
    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(DEVICE), y.to(DEVICE)
            loss = loss_fn(model(x), y)
            if training:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()
            total += loss.item() * len(x)
            n += len(x)
    return total / n


def train_model(cell, cfg, loaders, seed, verbose=True):
    """조기 종료로 학습하고, 검증 손실이 가장 낮았던 시점의 가중치로 되돌린 모델을 반환."""
    set_seed(seed)
    model = build_model(cell, cfg)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()

    history = {"train": [], "val": []}
    best_val, best_state, best_epoch, wait = float("inf"), None, 0, 0
    start = time.time()

    for epoch in range(1, cfg["epochs"] + 1):
        tr = _run_epoch(model, loaders["train"], loss_fn, optimizer, cfg["grad_clip"])
        va = _run_epoch(model, loaders["val"], loss_fn)
        history["train"].append(tr)
        history["val"].append(va)

        improved = va < best_val
        if improved:
            best_val, best_epoch, wait = va, epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
        if verbose:
            print(f"    [{cell} seed{seed}] epoch {epoch:2d}  train {tr:.4f}  val {va:.4f}"
                  + ("  ← best" if improved else ""))
        if wait >= cfg["patience"]:
            if verbose:
                print(f"    조기 종료 (최고 성능 epoch {best_epoch})")
            break

    model.load_state_dict(best_state)
    info = {"stop_epoch": epoch, "best_epoch": best_epoch, "best_val": best_val,
            "train_sec": time.time() - start}
    return model, history, info


# ==================================================================
# 예측 / 평가 (모두 원래 단위 °C로 되돌려서 계산)
# ==================================================================
@torch.no_grad()
def predict(model, loader, inverse):
    """반환: (예측, 정답) — 모양 (샘플 수, pred_len), 단위 °C"""
    model.eval()
    mean, std = inverse
    preds, trues = [], []
    for x, y in loader:
        preds.append(model(x.to(DEVICE)).cpu().numpy())
        trues.append(y.numpy())
    return np.concatenate(preds) * std + mean, np.concatenate(trues) * std + mean


def predict_naive(loader, inverse, target_idx):
    """Naive 기준선: 입력 구간의 마지막 OT 값이 앞으로 24시간 동안 그대로 유지된다고 예측."""
    mean, std = inverse
    preds, trues = [], []
    for x, y in loader:
        last = x[:, -1, target_idx].numpy()                       # (B,)
        preds.append(np.repeat(last[:, None], y.shape[1], axis=1))  # (B, pred_len)
        trues.append(y.numpy())
    return np.concatenate(preds) * std + mean, np.concatenate(trues) * std + mean


def metrics(pred, true):
    """MAE, MSE, RMSE, R². 모든 샘플 × 24개 예측 시점을 펼쳐서 한 번에 계산."""
    err = pred - true
    mse = float(np.mean(err ** 2))
    r2 = 1.0 - float(np.sum(err ** 2)) / float(np.sum((true - true.mean()) ** 2))
    return {"MAE": float(np.mean(np.abs(err))), "MSE": mse, "RMSE": mse ** 0.5, "R2": r2}


# ==================================================================
# 시각화 공통 설정
# ==================================================================
# 색각이상 검증을 통과한 3색 + 선 모양으로 이중 구분 (흑백 인쇄에서도 구분 가능)
MODEL_STYLE = {
    "RNN":   {"color": "#2a78d6", "linestyle": "-"},
    "LSTM":  {"color": "#eb6834", "linestyle": "--"},
    "GRU":   {"color": "#1baf7a", "linestyle": "-."},
    "Naive": {"color": "#8a8a8a", "linestyle": ":"},
}
ACTUAL_COLOR = "#222222"


def setup_matplotlib():
    import matplotlib
    import matplotlib.pyplot as plt
    matplotlib.rcParams.update({
        "font.family": "Malgun Gothic",     # Windows 한글 폰트
        "axes.unicode_minus": False,        # 마이너스 기호 깨짐 방지
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": "#e5e5e5",
        "grid.linewidth": 0.8,
        "lines.linewidth": 2,
        "figure.dpi": 110,
        "savefig.bbox": "tight",
    })
    return plt
