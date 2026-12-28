"""
2단계: RNN / LSTM / GRU 동일 조건 비교

  - 세 모델을 같은 데이터, 같은 하이퍼파라미터(CONFIG)로 학습 — 셀 종류만 다름
  - 시드 3개(0, 1, 2) 반복 → 평균 ± 표준편차로 보고
  - Naive 기준선(마지막 OT 값 유지)을 함께 계산해 '학습이 의미 있었는지' 판단
  - Test 구간 성능을 °C 단위 MAE / MSE / RMSE / R² 로 계산

실행:  python step2_compare.py

출력 (results/step2_<정규화 방식>/ 폴더 — 예: results/step2_instance/)
  step2_runs.csv           시드별 개별 결과
  step2_summary.csv        모델별 평균 ± 표준편차 (보고서 표에 사용)
  step2_loss_curves.png    학습 / 검증 손실 곡선
  step2_prediction.png     테스트 구간 실제값 vs 1시간 앞 예측 (앞 2주)
  step2_horizon_mae.png    예측 시점(1~24시간 뒤)별 MAE
  step2_metrics_bar.png    지표 비교 막대그래프
  models/<모델>_seed<n>.pt  학습된 가중치 (4단계 분석에서 재사용)
  step2_test_predictions.npz  테스트 예측값 (4단계 분석에서 재사용)
"""

import os

import numpy as np
import pandas as pd
import torch

from ett_common import (ACTUAL_COLOR, CONFIG, MODEL_STYLE, RESULT_DIR, count_params, device_info,
                        metrics, predict, predict_naive, prepare_data, setup_matplotlib,
                        train_model)

MODELS = ["RNN", "LSTM", "GRU"]


def main():
    cfg = CONFIG
    out_dir = os.path.join(RESULT_DIR, f"step2_{cfg['norm']}")    # 정규화 방식별로 결과 폴더 분리
    os.makedirs(os.path.join(out_dir, "models"), exist_ok=True)
    print(f"장치: {device_info()}")
    loaders, inverse = prepare_data(cfg)
    target_idx = cfg["features"].index(cfg["target"])

    # ---------------- Naive 기준선 (학습 없음) ----------------
    naive_pred, actual = predict_naive(loaders["test"], inverse, target_idx)
    rows = [{"model": "Naive", "seed": "-", "params": 0, **metrics(naive_pred, actual)}]
    print(f"\n[Naive 기준선] Test MAE {rows[0]['MAE']:.3f}°C  R² {rows[0]['R2']:.3f}")

    # ---------------- 세 모델 × 시드 3개 = 9회 학습 ----------------
    histories, first_preds = {}, {"Naive": naive_pred}
    all_preds = {}
    for cell in MODELS:
        for seed in cfg["seeds"]:
            print(f"\n=== {cell} / seed {seed} ===")
            model, hist, info = train_model(cell, cfg, loaders, seed)
            pred, _ = predict(model, loaders["test"], inverse)
            m = metrics(pred, actual)
            rows.append({"model": cell, "seed": seed, "params": count_params(model), **info, **m})
            print(f"  → Test MAE {m['MAE']:.3f}°C  RMSE {m['RMSE']:.3f}  R² {m['R2']:.3f}"
                  f"  | best epoch {info['best_epoch']}, {info['train_sec']:.1f}초")

            torch.save(model.state_dict(), os.path.join(out_dir, "models", f"{cell}_seed{seed}.pt"))
            all_preds[f"{cell}_seed{seed}"] = pred
            if seed == cfg["seeds"][0]:           # 그래프는 첫 번째 시드 기준
                histories[cell], first_preds[cell] = hist, pred

    np.savez_compressed(os.path.join(out_dir, "step2_test_predictions.npz"),
                        actual=actual, naive=naive_pred, **all_preds)

    # ---------------- 결과 표 ----------------
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(out_dir, "step2_runs.csv"), index=False, encoding="utf-8-sig")

    order = ["Naive"] + MODELS
    keys = ["MAE", "MSE", "RMSE", "R2"]
    agg = runs.groupby("model").agg(
        params=("params", "first"),
        **{f"{k}_mean": (k, "mean") for k in keys},
        **{f"{k}_std": (k, "std") for k in keys},
        best_epoch=("best_epoch", "mean"),
        train_sec=("train_sec", "mean"),
    ).reindex(order)
    agg.to_csv(os.path.join(out_dir, "step2_summary.csv"), encoding="utf-8-sig")

    print("\n" + "=" * 78)
    print(f"모델별 Test 성능 (평균 ± 표준편차, 시드 3개, 단위 °C, 정규화: {cfg['norm']})")
    print("=" * 78)
    for name, r in agg.iterrows():
        sd = (lambda k: "" if pd.isna(r[f"{k}_std"]) else f"±{r[f'{k}_std']:.3f}")
        extra = "" if name == "Naive" else \
            f" | 파라미터 {int(r.params):,} | {r.train_sec:.0f}초"
        print(f"{name:5s} | MAE {r.MAE_mean:.3f}{sd('MAE'):7s} | RMSE {r.RMSE_mean:.3f}{sd('RMSE'):7s}"
              f" | R² {r.R2_mean:.3f}{sd('R2'):7s}{extra}")

    # ---------------- 시각화 ----------------
    plt = setup_matplotlib()

    # (1) 손실 곡선: 과적합 여부, 수렴 속도
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), sharey=True)
    for ax, cell in zip(axes, MODELS):
        h, color = histories[cell], MODEL_STYLE[cell]["color"]
        ep = range(1, len(h["train"]) + 1)
        ax.plot(ep, h["train"], color=color, label="학습")
        ax.plot(ep, h["val"], color=color, linestyle="--", label="검증")
        best = int(np.argmin(h["val"])) + 1
        ax.axvline(best, color="#bbbbbb", linestyle=":", linewidth=1)
        ax.set_title(f"{cell} (best epoch {best})")
        ax.set_xlabel("epoch")
        ax.legend(frameon=False)
    axes[0].set_ylabel("MSE (정규화 기준)")
    fig.suptitle(f"학습 / 검증 손실 곡선 (seed {cfg['seeds'][0]})")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "step2_loss_curves.png"))

    # (2) 실제값 vs 예측값: 각 시점의 '1시간 뒤 예측'을 이어 붙여 테스트 앞 2주 표시
    n_show = 24 * 14
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(actual[:n_show, 0], color=ACTUAL_COLOR, linewidth=2.4, label="실제 OT")
    for cell in MODELS:
        ax.plot(first_preds[cell][:n_show, 0], linewidth=1.6, label=cell, **MODEL_STYLE[cell])
    ax.set_title("테스트 구간 실제값 vs 1시간 앞 예측 (앞 2주)")
    ax.set_xlabel("테스트 구간 시점 (시간)")
    ax.set_ylabel("OT (°C)")
    ax.legend(frameon=False, ncol=4)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "step2_prediction.png"))

    # (3) 예측 시점별 MAE: 멀리 내다볼수록 오차가 얼마나 커지는가
    steps = np.arange(1, cfg["pred_len"] + 1)
    fig, ax = plt.subplots(figsize=(8.5, 4))
    for name in order:
        ax.plot(steps, np.abs(first_preds[name] - actual).mean(axis=0), label=name,
                marker="o", markersize=4, **MODEL_STYLE[name])
    ax.set_title("예측 시점별 MAE")
    ax.set_xlabel("몇 시간 뒤 예측인가")
    ax.set_ylabel("MAE (°C)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "step2_horizon_mae.png"))

    # (4) 지표 막대그래프 (지표마다 단위가 달라 각각 별도 그래프)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, k in zip(axes, keys):
        means, stds = agg[f"{k}_mean"], agg[f"{k}_std"].fillna(0)
        bars = ax.bar(order, means, yerr=stds, capsize=4, width=0.62,
                      color=[MODEL_STYLE[n]["color"] for n in order], edgecolor="white", linewidth=2)
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height(), f"{v:.3f}",
                    ha="center", va="bottom", fontsize=9, color="#333333")
        better = "높을수록 좋음" if k == "R2" else "낮을수록 좋음"
        ax.set_title(f"{k.replace('R2', 'R²')} ({better})")
        ax.grid(axis="x", visible=False)
    fig.suptitle("모델별 Test 성능 (평균 ± 표준편차)")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "step2_metrics_bar.png"))

    print(f"\n결과 파일이 {out_dir}/ 폴더에 저장되었습니다.")
    plt.show()


if __name__ == "__main__":      # Windows에서 필요한 보호 구문
    main()
