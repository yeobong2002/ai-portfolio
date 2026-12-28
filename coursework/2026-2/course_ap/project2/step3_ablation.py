"""
3단계: Ablation Test — 변수 하나만 바꾸고 나머지는 2단계 설정(CONFIG) 그대로 고정

  - 세 모델(RNN / LSTM / GRU) 모두에 같은 변화를 주어 '어떤 모델이 더 민감한가'까지 비교
  - 값마다 시드 3개 반복 → 평균 ± 표준편차
  - 가장 좋은 값은 '검증 손실'로 선택하고, 테스트 성능은 보고만 한다 (테스트로 고르지 않음)

실행 (PyCharm에서는 Run 설정의 Parameters 칸에 변수 이름 입력)
  python step3_ablation.py                 → 기본: seq_len (입력 길이)
  python step3_ablation.py hidden_size     → 은닉 크기
  python step3_ablation.py num_layers      → 층 수
  python step3_ablation.py dropout         → 드롭아웃
  python step3_ablation.py seq_len --values 24 96 168    → 후보값 직접 지정

출력 (results/step3_<변수>/ 폴더)
  runs.csv          값 × 모델 × 시드별 개별 결과
  summary.csv       값 × 모델별 평균 ± 표준편차
  selection.csv     모델별 '검증 손실 기준' 최적값과 그때의 테스트 성능
  ablation.png      값 변화에 따른 검증 손실 / 테스트 MAE / 학습 시간
"""

import argparse
import copy
import os

import pandas as pd

from ett_common import (CONFIG, MODEL_STYLE, RESULT_DIR, device_info, metrics, predict,
                        predict_naive, prepare_data, setup_matplotlib, train_model)

MODELS = ["RNN", "LSTM", "GRU"]

# 변수별 후보값 (2단계 기본값이 반드시 포함되도록 구성)
ABLATIONS = {
    "seq_len":     {"values": [24, 48, 96, 168],     "label": "입력 길이 (시간)"},
    "hidden_size": {"values": [16, 32, 64, 128],     "label": "hidden size"},
    "num_layers":  {"values": [1, 2, 3, 4],          "label": "층 수"},       # 1층이면 dropout은 적용되지 않음
    "dropout":     {"values": [0.0, 0.1, 0.3, 0.5],  "label": "dropout"},
}


def parse_args():
    parser = argparse.ArgumentParser(description="3단계 Ablation Test")
    parser.add_argument("param", nargs="?", default="seq_len", choices=ABLATIONS.keys(),
                        help="바꿀 변수 (기본: seq_len)")
    parser.add_argument("--values", nargs="+", type=float, default=None,
                        help="후보값 직접 지정 (예: --values 24 96 168)")
    args = parser.parse_args()
    values = args.values or ABLATIONS[args.param]["values"]
    if args.param != "dropout":                       # dropout 외에는 정수
        values = [int(v) for v in values]
    return args.param, values


def main():
    param, values = parse_args()
    base_value = CONFIG[param]
    out_dir = os.path.join(RESULT_DIR, f"step3_{param}")
    os.makedirs(out_dir, exist_ok=True)

    total = len(values) * len(MODELS) * len(CONFIG["seeds"])
    print(f"장치: {device_info()}")
    print(f"Ablation 변수: {param} = {values}  (2단계 기본값 {base_value})")
    print(f"고정 조건: 나머지는 모두 CONFIG 값 | 정규화: {CONFIG['norm']} | 총 {total}회 학습\n")

    rows, naive_mae, done = [], None, 0
    for v in values:
        cfg = copy.deepcopy(CONFIG)
        cfg[param] = v
        # 입력 길이가 바뀌면 슬라이딩 윈도우를 다시 만들어야 하므로 값마다 데이터를 새로 준비
        loaders, inverse = prepare_data(cfg, verbose=(param == "seq_len"))

        if naive_mae is None:   # Naive는 모델 설정과 무관 (입력 길이와도 무관: 예측 대상이 동일)
            target_idx = cfg["features"].index(cfg["target"])
            naive_mae = metrics(*predict_naive(loaders["test"], inverse, target_idx))["MAE"]

        for cell in MODELS:
            for seed in cfg["seeds"]:
                model, _, info = train_model(cell, cfg, loaders, seed, verbose=False)
                pred, true = predict(model, loaders["test"], inverse)
                m = metrics(pred, true)
                rows.append({param: v, "model": cell, "seed": seed,
                             "val_loss": info["best_val"], "best_epoch": info["best_epoch"],
                             "train_sec": info["train_sec"], **m})
                done += 1
                print(f"[{done:2d}/{total}] {param}={v:<5} {cell:4s} seed{seed} | "
                      f"val {info['best_val']:.4f} | test MAE {m['MAE']:.3f}°C  R² {m['R2']:.3f}"
                      f" | best epoch {info['best_epoch']:2d}, {info['train_sec']:.1f}초")
        print()

    # ---------------- 결과 정리 ----------------
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_dir, "runs.csv"), index=False, encoding="utf-8-sig")

    cols = ["val_loss", "MAE", "MSE", "RMSE", "R2", "best_epoch", "train_sec"]
    summary = runs.groupby([param, "model"], sort=False)[cols].agg(["mean", "std"])
    summary.to_csv(os.path.join(out_dir, "summary.csv"), encoding="utf-8-sig")

    def pivot(col):
        return runs.pivot_table(index=param, columns="model", values=col, aggfunc="mean")[MODELS]

    def pivot_pm(col, digits):
        mean = pivot(col)
        std = runs.pivot_table(index=param, columns="model", values=col, aggfunc="std")[MODELS]
        fmt = lambda s: s.map(lambda v: f"{v:.{digits}f}")
        return mean.apply(fmt) + " ± " + std.apply(fmt)

    print("=" * 78)
    print(f"[선택 기준] 평균 검증 손실 (낮을수록 좋음) — 행: {param}, 열: 모델")
    print(pivot_pm("val_loss", 4).to_string())
    print(f"\n[보고용] 평균 테스트 MAE (°C) — Naive 기준선 {naive_mae:.3f}")
    print(pivot_pm("MAE", 3).to_string())
    print("\n평균 학습 시간 (초)")
    print(pivot("train_sec").round(1).to_string())

    # 모델별 최적값: 검증 손실 평균이 가장 낮은 값 (테스트 성능은 그 값에서 보고만 함)
    val_mean, mae_mean, mae_std, r2_mean = (pivot("val_loss"), pivot("MAE"),
                                            runs.pivot_table(index=param, columns="model",
                                                             values="MAE", aggfunc="std")[MODELS],
                                            pivot("R2"))
    selection = pd.DataFrame([{
        "model": cell,
        "best_value(검증 기준)": val_mean[cell].idxmin(),
        "val_loss": val_mean[cell].min(),
        "test_MAE": mae_mean.loc[val_mean[cell].idxmin(), cell],
        "test_MAE_std": mae_std.loc[val_mean[cell].idxmin(), cell],
        "test_R2": r2_mean.loc[val_mean[cell].idxmin(), cell],
        "기본값_test_MAE": mae_mean.loc[base_value, cell] if base_value in values else float("nan"),
    } for cell in MODELS])
    selection.to_csv(os.path.join(out_dir, "selection.csv"), index=False, encoding="utf-8-sig")
    print("\n[모델별 최적값] 검증 손실로 선택 → 그때의 테스트 성능")
    print(selection.round(4).to_string(index=False))

    # ---------------- 시각화 ----------------
    plt = setup_matplotlib()
    x = list(range(len(values)))                         # 값 간격을 균등하게 표시
    panels = [("val_loss", "검증 손실 (선택 기준, 낮을수록 좋음)", "MSE (정규화 기준)"),
              ("MAE", "테스트 MAE (보고용, 낮을수록 좋음)", "MAE (°C)"),
              ("train_sec", "학습 시간", "초")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, (col, title, ylabel) in zip(axes, panels):
        for cell in MODELS:
            g = runs[runs["model"] == cell].groupby(param)[col]
            mean, std = g.mean().loc[values], g.std().loc[values]
            ax.errorbar(x, mean, yerr=std, label=cell, marker="o", markersize=6, capsize=3,
                        **MODEL_STYLE[cell])
        if col == "MAE":
            ax.axhline(naive_mae, label="Naive", **MODEL_STYLE["Naive"])
        if base_value in values:
            ax.axvline(values.index(base_value), color="#cccccc", linestyle=":", linewidth=1, zorder=0)
        ax.set_xticks(x, [str(v) for v in values])
        ax.set_xlabel(ABLATIONS[param]["label"])
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.legend(frameon=False, fontsize=9)
    fig.suptitle(f"Ablation: {ABLATIONS[param]['label']} 변화에 따른 성능 "
                 f"(평균 ± 표준편차, 점선 = 2단계 기본값 {base_value})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "ablation.png"))

    print(f"\n결과 파일이 {out_dir}/ 폴더에 저장되었습니다.")
    plt.show()


if __name__ == "__main__":
    main()
