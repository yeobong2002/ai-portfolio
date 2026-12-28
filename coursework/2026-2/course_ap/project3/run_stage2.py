"""
2단계: 이상탐지 모델 2종(가우시안 혼합 모델, LSTM 오토인코더) 구현 및 비교
(코드·CSV의 모델 키: GMM = 가우시안 혼합 모델, LSTM-AE = LSTM 오토인코더)
사용법:
    python run_stage2.py --data SKAB/data --out stage2_out
    python run_stage2.py --skip-ae          # PyTorch 없이 가우시안 혼합 모델만 실행

임계값(기본 설정): 파일마다 '학습 구간 점수의 상위 1%' 경계(99퍼센타일)
  → 정상 데이터의 99%보다 이상한 시점이면 이상으로 판정
  → 점수를 그 임계값으로 나눈 '정규화 점수'(1보다 크면 이상)로 파일 간 점수 크기를 맞춘다
"""
import argparse
import os
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score, roc_curve

from skab_models import GMMDetector, LSTMAEDetector
from skab_preprocess import prepare_all
from skab_plot import MODEL_KO, set_korean_font

PCTL = 99
COLORS = {"GMM": "#2a78d6", "LSTM-AE": "#eb6834"}   # 범주형 팔레트 1·2번 슬롯
INK, INK2, BAND, GRID = "#0b0b0b", "#52514e", "#e6e5e0", "#ecebe7"


def normalize(scores, pctl=PCTL):
    """파일별 점수 ÷ (학습 구간 점수의 pctl 퍼센타일) → 1 초과면 이상."""
    out = {}
    for f, s in scores.items():
        thr = np.percentile(s["train"], pctl)
        out[f] = {"train": s["train"] / thr, "test": s["test"] / thr}
    return out


def metrics(y, s):
    """4개 지표: F1, FAR(오경보율), MAR(미탐율), ROC-AUC."""
    p = (s > 1).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"F1": f1_score(y, p), "FAR": fp / (fp + tn), "MAR": fn / (fn + tp),
            "ROC-AUC": roc_auc_score(y, s), "Precision": tp / max(tp + fp, 1), "Recall": tp / (tp + fn)}


def evaluate(name, norm, data):
    rows = []
    groups = {"전체": data}
    for g in ["valve1", "valve2", "other"]:
        groups[g] = [d for d in data if d["group"] == g]
    for g, ds in groups.items():
        y = np.concatenate([d["y_test"] for d in ds])
        s = np.concatenate([norm[d["file"]]["test"] for d in ds])
        rows.append({"model": name, "group": g, **metrics(y, s)})
    return rows


def plot_scores(data, norms, files, path):
    """선택 파일의 정규화 점수 추이 + 실제 이상 구간(회색 음영) + 임계값(점선)."""
    fig, axes = plt.subplots(len(files), 1, figsize=(11, 3.1 * len(files)), sharex=False)
    for ax, f in zip(np.atleast_1d(axes), files):
        d = next(x for x in data if x["file"] == f)
        t = np.arange(d["n_train"], d["n_train"] + len(d["y_test"]))
        ax.fill_between(t, 0, 1, where=d["y_test"] == 1, transform=ax.get_xaxis_transform(),
                        color=BAND, lw=0, label="실제 이상 구간")
        for name, norm in norms.items():
            s = np.clip(norm[f]["test"], 1e-2, None)
            ax.plot(t, s, lw=1.4, color=COLORS[name], label=MODEL_KO[name])
        ax.axhline(1, color=INK2, ls="--", lw=1, label="임계값 (=1)")
        ax.set_yscale("log")
        # 로그 눈금을 0.1, 1, 10 같은 일반 숫자로 표시 (10의 거듭제곱 수식 표기는 한글 폰트에서 − 기호가 깨짐)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_title(f, loc="left", fontsize=11, color=INK)
        ax.set_ylabel("정규화 점수 (로그)", color=INK2, fontsize=9)
        ax.grid(axis="y", color=GRID, lw=0.8)
        for sp in ["top", "right"]:
            ax.spines[sp].set_visible(False)
    np.atleast_1d(axes)[0].legend(loc="upper left", ncol=4, frameon=False, fontsize=9)
    np.atleast_1d(axes)[-1].set_xlabel("시점 (행 번호)", color=INK2)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_roc(data, norms, path):
    y = np.concatenate([d["y_test"] for d in data])
    fig, ax = plt.subplots(figsize=(5.2, 5))
    for name, norm in norms.items():
        s = np.concatenate([norm[d["file"]]["test"] for d in data])
        fpr, tpr, _ = roc_curve(y, s)
        ax.plot(fpr, tpr, lw=2, color=COLORS[name], label=f"{MODEL_KO[name]} (AUC {roc_auc_score(y, s):.3f})")
    ax.plot([0, 1], [0, 1], ls="--", lw=1, color=INK2, label="무작위 (AUC 0.5)")
    ax.set_xlabel("FPR (오경보율)", color=INK2)
    ax.set_ylabel("TPR (탐지율)", color=INK2)
    ax.set_title("ROC 곡선 (34개 파일 테스트 구간 전체)", loc="left", fontsize=11, color=INK)
    ax.grid(color=GRID, lw=0.8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc="lower right")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--out", default="stage2_out")
    ap.add_argument("--skip-ae", action="store_true")
    ap.add_argument("--epochs", type=int, default=150)
    ap.add_argument("--plots-only", action="store_true",
                    help="학습 없이 저장된 scores.npz로 그래프만 다시 그림")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_korean_font()

    data = prepare_all(args.data)
    norms, rows = {}, []

    if args.plots_only:
        z = np.load(f"{args.out}/scores.npz")
        for key in z.files:                       # 키 형식: "모델|파일|train/test"
            name, f, part = key.split("|")
            norms.setdefault(name, {}).setdefault(f, {})[part] = z[key]
        plot_scores(data, norms, ["valve1/1.csv", "valve2/0.csv", "other/9.csv"], f"{args.out}/scores_examples.png")
        plot_roc(data, norms, f"{args.out}/roc.png")
        print(f"그래프를 '{args.out}' 폴더에 다시 그렸습니다.")
        return

    t0 = time.time()
    gmm = GMMDetector(n_components=3).fit(data)
    norms["GMM"] = normalize(gmm.score(data))
    print(f"[가우시안 혼합 모델] 학습+점수 {time.time() - t0:.1f}초")

    if not args.skip_ae:
        t0 = time.time()
        ae = LSTMAEDetector(L=60, epochs=args.epochs).fit(data)
        norms["LSTM-AE"] = normalize(ae.score(data))
        print(f"[LSTM 오토인코더] 학습+점수 {time.time() - t0:.1f}초")
        pd.DataFrame(ae.history, columns=["epoch", "train_loss", "val_loss"]).to_csv(
            f"{args.out}/lstm_ae_history.csv", index=False)

    for name, norm in norms.items():
        rows += evaluate(name, norm, data)

    # 참고 기준선: 테스트 구간을 전부 '이상'으로 찍었을 때
    y_all = np.concatenate([d["y_test"] for d in data])
    p = y_all.mean()
    rows.append({"model": "전부 이상(기준선)", "group": "전체", "F1": 2 * p / (1 + p), "FAR": 1.0,
                 "MAR": 0.0, "ROC-AUC": 0.5, "Precision": p, "Recall": 1.0})

    res = pd.DataFrame(rows)
    res.to_csv(f"{args.out}/results.csv", index=False, encoding="utf-8-sig")
    pd.set_option("display.width", 200)
    print("\n", res.round(3).to_string(index=False))

    # 파일별 지표 (결과 분석용)
    per_file = []
    for name, norm in norms.items():
        for d in data:
            m = metrics(d["y_test"], norm[d["file"]]["test"])
            per_file.append({"model": name, "file": d["file"], **m})
    pd.DataFrame(per_file).to_csv(f"{args.out}/results_per_file.csv", index=False, encoding="utf-8-sig")

    np.savez_compressed(f"{args.out}/scores.npz", **{
        f"{name}|{f}|{part}": v for name, norm in norms.items() for f, s in norm.items() for part, v in s.items()})

    plot_scores(data, norms, ["valve1/1.csv", "valve2/0.csv", "other/9.csv"], f"{args.out}/scores_examples.png")
    plot_roc(data, norms, f"{args.out}/roc.png")
    print(f"\n결과가 '{args.out}' 폴더에 저장되었습니다.")


if __name__ == "__main__":
    main()
