"""
4단계: 성능 평가 및 결과 분석 — 새로 학습하지 않고 2·3단계에서 저장한 결과만 읽어서 분석

입력 (앞 단계 결과)
  results/step2_instance/step2_test_predictions.npz   인스턴스 정규화 예측값 (필수)
  results/step2_global/step2_test_predictions.npz     전역 표준화 예측값 (있으면 비교에 사용)
  results/step3_seq_len/runs.csv                      3단계 결과 (있으면 표에 포함)

실행:  python step4_analysis.py

출력 (results/step4/ 폴더)
  table1_main.csv            최종 성능표: Naive + 세 모델, MAE·MSE·RMSE·R² (평균 ± 표준편차)
  table2_normalization.csv   전역 표준화 vs 인스턴스 정규화 (인스턴스 정규화의 기여도)
  table3_horizon.csv         예측 시점별 MAE (1·6·12·24시간 뒤)
  table4_month.csv           테스트 구간 월별 MAE
  table5_seq_len.csv         3단계 입력 길이별 검증 손실·테스트 MAE·R²
  fig1_normalization.png     정규화 방식별 MAE 비교
  fig2_horizon.png           예측 시점별 MAE — 몇 시간 뒤부터 모델이 Naive를 이기는가
  fig3_forecast.png          실제값 vs 예측값 (테스트 전체 + 변동이 큰 1주일 확대)
  fig4_month.png             월별 MAE — 기간에 따라 오차가 어떻게 달라지는가
  fig5_error_box.png         오차 분포 (상자 그림)
"""

import os

import numpy as np
import pandas as pd

from ett_common import (ACTUAL_COLOR, CONFIG, MODEL_STYLE, RESULT_DIR, load_dataframe, metrics,
                        setup_matplotlib, split_points)

MODELS = ["RNN", "LSTM", "GRU"]
OUT_DIR = os.path.join(RESULT_DIR, "step4")
NORM_COLOR = {"global": "#b5b5b5", "instance": "#2a78d6"}
NORM_LABEL = {"global": "전역 표준화", "instance": "인스턴스 정규화"}


# ------------------------------------------------------------------
# 결과 파일 읽기
# ------------------------------------------------------------------
def find_predictions(norm):
    """정규화 방식별 예측값 파일 경로. 전역 표준화는 이전 코드가 저장한 위치(results/)도 확인."""
    candidates = [os.path.join(RESULT_DIR, f"step2_{norm}", "step2_test_predictions.npz")]
    if norm == "global":
        candidates.append(os.path.join(RESULT_DIR, "step2_test_predictions.npz"))
    for path in candidates:
        if os.path.exists(path):
            return path
    return None


def load_predictions(path):
    """반환: actual (N, 24), naive (N, 24), preds {모델: [시드별 (N, 24)]}"""
    data = np.load(path)
    preds = {cell: [data[k] for k in sorted(data.files) if k.startswith(f"{cell}_seed")]
             for cell in MODELS}
    return data["actual"], data["naive"], preds


def summarize(actual, naive, preds):
    """모델별 지표의 시드 평균 ± 표준편차"""
    rows = [{"model": "Naive", **{f"{k}_mean": v for k, v in metrics(naive, actual).items()}}]
    for cell in MODELS:
        per_seed = pd.DataFrame([metrics(p, actual) for p in preds[cell]])
        row = {"model": cell}
        for k in per_seed.columns:
            row[f"{k}_mean"], row[f"{k}_std"] = per_seed[k].mean(), per_seed[k].std()
        rows.append(row)
    table = pd.DataFrame(rows).set_index("model")
    base = table.loc["Naive", "MAE_mean"]
    table["MAE_vs_Naive(%)"] = (base - table["MAE_mean"]) / base * 100
    return table


def pm(table, key, digits=3):
    """'평균 ± 표준편차' 문자열 열 만들기 (Naive는 평균만)"""
    std = table.get(f"{key}_std", pd.Series(index=table.index, dtype=float))
    return [f"{m:.{digits}f}" + ("" if pd.isna(s) else f" ± {s:.{digits}f}")
            for m, s in zip(table[f"{key}_mean"], std)]


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    plt = setup_matplotlib()

    path_inst = find_predictions("instance")
    if path_inst is None:
        raise FileNotFoundError("results/step2_instance/ 결과가 없습니다. step2_compare.py를 먼저 실행하세요.")
    actual, naive, preds = load_predictions(path_inst)
    n, H = actual.shape

    # 각 예측값의 실제 날짜: 샘플 i의 h번째(0부터) 예측 대상 = 테스트 구간 시작 + i + h
    df = load_dataframe(CONFIG["dataset"])
    _, va_end, te_end = split_points(len(df), CONFIG["split"])
    assert n == te_end - va_end - H + 1, "예측값 개수가 현재 CONFIG의 분할과 맞지 않습니다."
    target_idx = va_end + np.arange(n)[:, None] + np.arange(H)[None, :]      # (N, 24)
    target_dates = pd.DatetimeIndex(df["date"].values[target_idx.ravel()]).values.reshape(n, H)

    # ================================================================
    # Table 1. 최종 성능표
    # ================================================================
    t1 = summarize(actual, naive, preds)
    best = t1.drop(index="Naive")["MAE_mean"].idxmin()
    table1 = pd.DataFrame({"MAE (°C)": pm(t1, "MAE"), "MSE": pm(t1, "MSE"), "RMSE (°C)": pm(t1, "RMSE"),
                           "R²": pm(t1, "R2"), "Naive 대비 MAE 개선(%)": t1["MAE_vs_Naive(%)"].round(1)},
                          index=t1.index)
    table1.to_csv(os.path.join(OUT_DIR, "table1_main.csv"), encoding="utf-8-sig")
    print("=" * 80 + "\n[Table 1] 최종 성능 (Test, 인스턴스 정규화, 시드 평균 ± 표준편차)\n" + "=" * 80)
    print(table1.to_string())
    print(f"→ 테스트 MAE 기준 최저: {best}")

    # ================================================================
    # Table 2 / Fig 1. 정규화 방식 비교
    # ================================================================
    path_glob = find_predictions("global")
    if path_glob:
        g_actual, g_naive, g_preds = load_predictions(path_glob)
        t_glob = summarize(g_actual, g_naive, g_preds)
        table2 = pd.DataFrame({
            "전역 표준화 MAE": pm(t_glob.loc[MODELS], "MAE"),
            "인스턴스 정규화 MAE": pm(t1.loc[MODELS], "MAE"),
            "개선(%)": ((t_glob.loc[MODELS, "MAE_mean"] - t1.loc[MODELS, "MAE_mean"])
                      / t_glob.loc[MODELS, "MAE_mean"] * 100).round(1).values,
            "전역 표준화 R²": pm(t_glob.loc[MODELS], "R2"),
            "인스턴스 정규화 R²": pm(t1.loc[MODELS], "R2"),
        }, index=MODELS)
        table2.to_csv(os.path.join(OUT_DIR, "table2_normalization.csv"), encoding="utf-8-sig")
        print("\n[Table 2] 정규화 방식 비교 (인스턴스 정규화의 기여도)")
        print(table2.to_string())

        fig, ax = plt.subplots(figsize=(8, 4.2))
        width, x = 0.36, np.arange(len(MODELS))
        for k, (norm, t) in enumerate([("global", t_glob), ("instance", t1)]):
            means, stds = t.loc[MODELS, "MAE_mean"], t.loc[MODELS, "MAE_std"]
            bars = ax.bar(x + (k - 0.5) * width, means, width, yerr=stds, capsize=4,
                          color=NORM_COLOR[norm], edgecolor="white", linewidth=2, label=NORM_LABEL[norm])
            for b, v in zip(bars, means):
                ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.03, f"{v:.3f}",
                        ha="center", va="bottom", fontsize=9, color="#333333")
        ax.axhline(t1.loc["Naive", "MAE_mean"], **MODEL_STYLE["Naive"], linewidth=1.5,
                   label=f"Naive ({t1.loc['Naive', 'MAE_mean']:.3f})")
        ax.set_xticks(x, MODELS)
        ax.set_ylabel("Test MAE (°C)")
        ax.set_ylim(0, max(t_glob.loc[MODELS, "MAE_mean"].max(), t1.loc["Naive", "MAE_mean"]) * 1.2)
        ax.set_title("정규화 방식별 Test MAE (낮을수록 좋음)")
        ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=3)
        ax.grid(axis="x", visible=False)
        fig.tight_layout()
        fig.savefig(os.path.join(OUT_DIR, "fig1_normalization.png"))
    else:
        print("\n[Table 2] 전역 표준화 결과 파일이 없어 건너뜁니다. "
              "(CONFIG의 norm을 'global'로 바꿔 step2_compare.py를 실행하면 생성됩니다)")

    # ================================================================
    # Table 3 / Fig 2. 예측 시점별 MAE
    # ================================================================
    steps = np.arange(1, H + 1)
    horizon = {"Naive": np.abs(naive - actual).mean(axis=0)}
    for cell in MODELS:
        horizon[cell] = np.mean([np.abs(p - actual).mean(axis=0) for p in preds[cell]], axis=0)
    picks = [h for h in (1, 6, 12, 24) if h <= H]
    table3 = pd.DataFrame({f"{h}시간 뒤": [horizon[m][h - 1] for m in ["Naive"] + MODELS] for h in picks},
                          index=["Naive"] + MODELS).round(3)
    table3.to_csv(os.path.join(OUT_DIR, "table3_horizon.csv"), encoding="utf-8-sig")
    print("\n[Table 3] 예측 시점별 MAE (°C)")
    print(table3.to_string())
    cross = next((int(h) for h in steps if horizon[best][h - 1] < horizon["Naive"][h - 1]), None)
    if cross:
        print(f"→ {best}는 {cross}시간 뒤 예측부터 Naive보다 오차가 작습니다.")

    fig, ax = plt.subplots(figsize=(9, 4.2))
    for name in ["Naive"] + MODELS:
        ax.plot(steps, horizon[name], label=name, marker="o", markersize=3.5, **MODEL_STYLE[name])
    ax.set_xticks([1, 6, 12, 18, 24])
    ax.set_xlabel("몇 시간 뒤 예측인가")
    ax.set_ylabel("MAE (°C)")
    ax.set_title("예측 시점별 MAE (시드 평균)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig2_horizon.png"))

    # ================================================================
    # Fig 3. 실제값 vs 예측값
    #   (위) 테스트 전체: 각 시점의 '24시간 뒤 예측'
    #   (아래) 변동이 가장 큰 1주일: 매일 0시에 낸 24시간 예측을 이어 그림
    # ================================================================
    p_best = preds[best][0]                                   # 대표: 첫 번째 시드
    dates_last = target_dates[:, -1]
    fig, axes = plt.subplots(2, 1, figsize=(13, 7.5))
    ax = axes[0]
    ax.plot(dates_last, actual[:, -1], color=ACTUAL_COLOR, linewidth=1.2, label="실제 OT")
    ax.plot(dates_last, naive[:, -1], linewidth=1, alpha=0.9, label="Naive", **{**MODEL_STYLE["Naive"], "linestyle": "-"})
    ax.plot(dates_last, p_best[:, -1], linewidth=1, label=f"{best}", color=MODEL_STYLE[best]["color"])
    ax.set_title(f"테스트 구간 전체: 24시간 뒤 예측 ({best}, seed {CONFIG['seeds'][0]})")
    ax.set_ylabel("OT (°C)")
    ax.legend(frameon=False, ncol=3)

    # 변동이 가장 큰 7일 찾기 (자정에 시작하는 예측만 사용)
    starts = [i for i in range(n) if pd.Timestamp(target_dates[i, 0]).hour == 0]
    week = 7
    best_k = max(range(len(starts) - week),
                 key=lambda k: np.std(np.concatenate([actual[starts[k + d]] for d in range(week)])))
    ax = axes[1]
    for d in range(week):
        i = starts[best_k + d]
        lab = (d == 0)
        ax.plot(target_dates[i], actual[i], color=ACTUAL_COLOR, linewidth=2, label="실제 OT" if lab else None)
        ax.plot(target_dates[i], naive[i], label="Naive" if lab else None, linewidth=1.5, **MODEL_STYLE["Naive"])
        ax.plot(target_dates[i], p_best[i], label=best if lab else None, linewidth=1.8,
                color=MODEL_STYLE[best]["color"])
        ax.axvline(target_dates[i, 0], color="#e0e0e0", linewidth=0.8, zorder=0)
    ax.set_title("변동이 가장 큰 1주일 확대: 매일 0시에 낸 24시간 예측")
    ax.set_ylabel("OT (°C)")
    ax.legend(frameon=False, ncol=3)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig3_forecast.png"))

    # ================================================================
    # Table 4 / Fig 4. 월별 MAE
    # ================================================================
    months = np.asarray(pd.DatetimeIndex(target_dates.ravel()).strftime("%Y-%m"), dtype=str).reshape(n, H)
    month_list = sorted(set(months.ravel()))

    def month_mae(pred):
        err = np.abs(pred - actual)
        return [err[months == m].mean() for m in month_list]

    table4 = pd.DataFrame({"Naive": month_mae(naive),
                           **{c: np.mean([month_mae(p) for p in preds[c]], axis=0) for c in MODELS}},
                          index=month_list)
    table4["실제 OT 평균"] = [actual[months == m].mean() for m in month_list]
    table4["실제 OT 표준편차"] = [actual[months == m].std() for m in month_list]
    table4 = table4.round(3)
    table4.to_csv(os.path.join(OUT_DIR, "table4_month.csv"), encoding="utf-8-sig")
    print("\n[Table 4] 테스트 구간 월별 MAE (°C)")
    print(table4.to_string())

    fig, ax = plt.subplots(figsize=(9, 4.2))
    xm = np.arange(len(month_list))
    for name in ["Naive"] + MODELS:
        ax.plot(xm, table4[name], label=name, marker="o", markersize=6, **MODEL_STYLE[name])
    ax.set_xticks(xm, month_list)
    ax.set_ylabel("MAE (°C)")
    ax.set_title("테스트 구간 월별 MAE")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig4_month.png"))

    # ================================================================
    # Fig 5. 오차 분포 (예측 − 실제)
    # ================================================================
    errs = [(naive - actual).ravel()] + [(preds[c][0] - actual).ravel() for c in MODELS]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    bp = ax.boxplot(errs, tick_labels=["Naive"] + MODELS, showfliers=False, patch_artist=True,
                    medianprops={"color": "#222222"})
    for patch, name in zip(bp["boxes"], ["Naive"] + MODELS):
        patch.set_facecolor(MODEL_STYLE[name]["color"])
        patch.set_alpha(0.35)
    ax.axhline(0, color="#999999", linewidth=1)
    ax.set_ylabel("오차 = 예측 − 실제 (°C)")
    ax.set_title("오차 분포 (상자: 중간 50%, 수염: 극단값 제외 범위)")
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "fig5_error_box.png"))
    bias = pd.Series([e.mean() for e in errs], index=["Naive"] + MODELS).round(3)
    print("\n평균 오차(편향, +면 과대 예측):", bias.to_dict())

    # ================================================================
    # Table 5. 3단계 결과 요약
    # ================================================================
    s3 = os.path.join(RESULT_DIR, "step3_seq_len", "runs.csv")
    if os.path.exists(s3):
        runs = pd.read_csv(s3)
        table5 = runs.pivot_table(index="seq_len", columns="model",
                                  values=["val_loss", "MAE", "RMSE", "R2"], aggfunc="mean")
        table5 = table5.reindex(columns=MODELS, level=1).round(4)
        table5.to_csv(os.path.join(OUT_DIR, "table5_seq_len.csv"), encoding="utf-8-sig")
        print("\n[Table 5] 입력 길이별 평균 성능 (3단계)")
        print(table5.to_string())

    print(f"\n결과 파일이 {OUT_DIR}/ 폴더에 저장되었습니다.")
    plt.show()


if __name__ == "__main__":
    main()
