"""
추가 실험: ETTh2 (변압기 2)

  실험 A. ETTh2 독립 실험 (ETTh2 학습 → ETTh2 테스트)
     - ETTh1과 같은 파이프라인을 그대로 적용해, ETTh1에서 얻은 결론이 다른 변압기에서도 성립하는지 확인
     - 전역 표준화 / 인스턴스 정규화를 모두 돌려 '정규화 효과는 분포 변화가 클수록 크다'는 해석을 검증
       (ETTh1: 학습-테스트 OT 평균 차이 약 10°C,  ETTh2: 약 3°C)

  실험 B. 교차 실험 (ETTh1 학습 → ETTh2 테스트)
     - 2단계에서 저장한 ETTh1 모델(인스턴스 정규화)을 다시 학습하지 않고 ETTh2 테스트 구간에 그대로 적용
     - 처음 보는 변압기에 대한 일반화 성능 확인. A와의 차이 = 변압기가 바뀌어서 생긴 성능 손실

  모든 비교는 ETTh2의 같은 테스트 구간(마지막 20%)에서 한다.

실행:  python step5_etth2.py    (step2_compare.py를 인스턴스 정규화로 먼저 실행해 두어야 B에서 모델을 재사용)

출력 (results/step5_etth2/ 폴더)
  runs.csv       실험·모델·시드별 개별 결과
  summary.csv    실험별 모델 성능 (평균 ± 표준편차, Naive 대비 개선율)
  etth2.png      실험별 MAE 비교 그래프
"""

import copy
import os

import numpy as np
import pandas as pd
import torch

from ett_common import (CONFIG, DEVICE, MODEL_STYLE, RESULT_DIR, build_model, device_info, metrics,
                        predict, predict_naive, prepare_data, setup_matplotlib, train_model)

MODELS = ["RNN", "LSTM", "GRU"]
OUT_DIR = os.path.join(RESULT_DIR, "step5_etth2")
EXPERIMENTS = {
    "h2_global":   "A. ETTh2→ETTh2 (전역 표준화)",
    "h2_instance": "A. ETTh2→ETTh2 (인스턴스 정규화)",
    "h1_to_h2":    "B. ETTh1→ETTh2 (인스턴스 정규화)",
}
EXP_COLOR = {"h2_global": "#b5b5b5", "h2_instance": "#2a78d6", "h1_to_h2": "#eb6834"}


def config_for(dataset, norm):
    cfg = copy.deepcopy(CONFIG)
    cfg["dataset"], cfg["norm"] = dataset, norm
    return cfg


def load_h1_model(cell, seed, cfg_h1, loaders_h1):
    """2단계에서 저장한 ETTh1 모델을 불러온다. 없으면 같은 설정으로 새로 학습."""
    path = os.path.join(RESULT_DIR, "step2_instance", "models", f"{cell}_seed{seed}.pt")
    if os.path.exists(path):
        model = build_model(cell, cfg_h1)
        model.load_state_dict(torch.load(path, map_location=DEVICE))
        return model, "저장된 모델 재사용"
    model, _, _ = train_model(cell, cfg_h1, loaders_h1(), seed, verbose=False)
    return model, "저장된 모델이 없어 새로 학습"


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    print(f"장치: {device_info()}\n")
    rows = []

    # ---------------- 실험 A: ETTh2 학습 → ETTh2 테스트 ----------------
    naive_mae = None
    for norm in ["global", "instance"]:
        exp = f"h2_{norm}"
        cfg = config_for("ETTh2", norm)
        print(f"===== {EXPERIMENTS[exp]} =====")
        loaders, inverse = prepare_data(cfg)
        if naive_mae is None:
            target_idx = cfg["features"].index(cfg["target"])
            m = metrics(*predict_naive(loaders["test"], inverse, target_idx))
            naive_mae = m["MAE"]
            rows.append({"experiment": "naive", "model": "Naive", "seed": "-", **m})
            print(f"[Naive 기준선] Test MAE {m['MAE']:.3f}°C  R² {m['R2']:.3f}")
        for cell in MODELS:
            for seed in cfg["seeds"]:
                model, _, info = train_model(cell, cfg, loaders, seed, verbose=False)
                m = metrics(*predict(model, loaders["test"], inverse))
                rows.append({"experiment": exp, "model": cell, "seed": seed,
                             "best_epoch": info["best_epoch"], **m})
                print(f"  {cell:4s} seed{seed} | test MAE {m['MAE']:.3f}°C  R² {m['R2']:.3f}"
                      f" | best epoch {info['best_epoch']}")
        print()

    # ---------------- 실험 B: ETTh1 모델 → ETTh2 테스트 ----------------
    exp = "h1_to_h2"
    print(f"===== {EXPERIMENTS[exp]} =====")
    cfg_h1 = config_for("ETTh1", "instance")
    cfg_h2 = config_for("ETTh2", "instance")
    loaders_h2, inverse_h2 = prepare_data(cfg_h2, verbose=False)
    # ETTh2 데이터는 ETTh2 학습 구간 통계로 전역 표준화된다. 모델 안의 인스턴스 정규화가
    # 입력 구간마다 다시 정규화하므로, 모델은 ETTh2의 값 크기와 상관없이 '변화 모양'만 보게 된다.
    h1_loader_cache = {}

    def loaders_h1():
        if "v" not in h1_loader_cache:
            h1_loader_cache["v"] = prepare_data(cfg_h1, verbose=False)[0]
        return h1_loader_cache["v"]

    for cell in MODELS:
        for seed in cfg_h1["seeds"]:
            model, how = load_h1_model(cell, seed, cfg_h1, loaders_h1)
            m = metrics(*predict(model, loaders_h2["test"], inverse_h2))
            rows.append({"experiment": exp, "model": cell, "seed": seed, **m})
            print(f"  {cell:4s} seed{seed} | test MAE {m['MAE']:.3f}°C  R² {m['R2']:.3f} | {how}")
    print()

    # ---------------- 결과 정리 ----------------
    runs = pd.DataFrame(rows)
    runs.to_csv(os.path.join(OUT_DIR, "runs.csv"), index=False, encoding="utf-8-sig")

    model_runs = runs[runs["model"] != "Naive"]
    agg = model_runs.groupby(["experiment", "model"], sort=False)[["MAE", "RMSE", "R2"]].agg(["mean", "std"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["Naive 대비 MAE 개선(%)"] = (naive_mae - agg["MAE_mean"]) / naive_mae * 100
    agg = agg.round(4)
    agg.to_csv(os.path.join(OUT_DIR, "summary.csv"), encoding="utf-8-sig")

    print("=" * 84)
    print(f"ETTh2 테스트 구간 성능 (시드 평균 ± 표준편차, 단위 °C) — Naive MAE {naive_mae:.3f}")
    print("=" * 84)
    print(f"{'실험':34s} {'모델':5s} {'MAE':>15s} {'R²':>15s} {'Naive 대비':>10s}")
    for (exp, cell), r in agg.iterrows():
        print(f"{EXPERIMENTS[exp]:34s} {cell:5s} {r.MAE_mean:8.3f} ± {r.MAE_std:.3f}"
              f" {r.R2_mean:8.3f} ± {r.R2_std:.3f} {r['Naive 대비 MAE 개선(%)']:+9.1f}%")

    # 핵심 비교 두 가지
    mae = agg["MAE_mean"].unstack(0)
    print("\n[정규화 효과] 전역 표준화 → 인스턴스 정규화 MAE 개선율 (ETTh2)")
    print(((mae["h2_global"] - mae["h2_instance"]) / mae["h2_global"] * 100).round(1).to_string())
    print("\n[교차 손실] ETTh1 모델을 그대로 쓸 때 늘어나는 MAE (B − A 인스턴스)")
    print((mae["h1_to_h2"] - mae["h2_instance"]).round(3).to_string())

    # ETTh1 결과와 나란히 보기 (2단계 결과가 있으면)
    s2 = os.path.join(RESULT_DIR, "step2_instance", "step2_summary.csv")
    if os.path.exists(s2):
        h1 = pd.read_csv(s2, index_col=0)
        h1_naive = h1.loc["Naive", "MAE_mean"]
        print("\n[데이터셋 비교] Naive 대비 MAE 개선율 (인스턴스 정규화, 각자 학습·테스트)")
        comp = pd.DataFrame({
            "ETTh1": ((h1_naive - h1.loc[MODELS, "MAE_mean"]) / h1_naive * 100).round(1),
            "ETTh2": agg.loc["h2_instance", "Naive 대비 MAE 개선(%)"].reindex(MODELS).round(1),
        })
        print(comp.to_string())
        comp.to_csv(os.path.join(OUT_DIR, "dataset_comparison.csv"), encoding="utf-8-sig")

    # ---------------- 시각화 ----------------
    plt = setup_matplotlib()
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    exps = list(EXPERIMENTS)
    width, x = 0.26, np.arange(len(MODELS))
    for k, exp in enumerate(exps):
        means = [agg.loc[(exp, c), "MAE_mean"] for c in MODELS]
        stds = [agg.loc[(exp, c), "MAE_std"] for c in MODELS]
        bars = ax.bar(x + (k - 1) * width, means, width, yerr=stds, capsize=3,
                      color=EXP_COLOR[exp], edgecolor="white", linewidth=2, label=EXPERIMENTS[exp])
        for b, v in zip(bars, means):
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.05, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=8.5, color="#333333")
    ax.axhline(naive_mae, **MODEL_STYLE["Naive"], linewidth=1.5, label=f"Naive ({naive_mae:.2f})")
    ax.set_xticks(x, MODELS)
    ax.set_ylabel("Test MAE (°C)")
    ax.set_ylim(0, max(naive_mae, agg["MAE_mean"].max()) * 1.2)
    ax.set_title("ETTh2 테스트 구간 MAE (낮을수록 좋음)")
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=9)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "etth2.png"))

    print(f"\n결과 파일이 {OUT_DIR}/ 폴더에 저장되었습니다.")
    plt.show()


if __name__ == "__main__":
    main()
