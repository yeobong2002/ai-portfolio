"""
1단계: 데이터 탐색(EDA) — 1단계 결정사항의 근거 자료 생성

실행:  python step1_eda.py

출력 (results/ 폴더)
  step1_summary.csv       변수별 기초 통계
  step1_split.csv         구간별 기간, 데이터 수, OT 평균
  step1_ot_timeline.png   전체 기간 OT 추이 + 학습/검증/테스트 구간 표시
  step1_correlation.png   변수 간 상관계수 (입력변수 X 선정 근거)
  step1_autocorr.png      OT 자기상관 (입력 길이 선정 근거)
"""

import os

import numpy as np
import pandas as pd

from ett_common import CONFIG, RESULT_DIR, load_dataframe, setup_matplotlib, split_points


def main():
    os.makedirs(RESULT_DIR, exist_ok=True)
    plt = setup_matplotlib()
    cols = CONFIG["features"]
    df = load_dataframe(CONFIG["dataset"])
    tr_end, va_end, te_end = split_points(len(df), CONFIG["split"])

    # ① 데이터 품질 점검
    gaps = (df["date"].diff().dropna() != pd.Timedelta(hours=1)).sum()
    print(f"데이터셋: {CONFIG['dataset']}  {df.shape[0]:,}행 × {df.shape[1]}열")
    print(f"기간: {df['date'].min()} ~ {df['date'].max()}")
    print(f"결측치: {int(df.isna().sum().sum())}개 | 중복 시각: {int(df['date'].duplicated().sum())}개"
          f" | 1시간 간격이 아닌 곳: {int(gaps)}곳")

    # ② 기초 통계
    summary = df[cols].describe().T
    summary.to_csv(os.path.join(RESULT_DIR, "step1_summary.csv"), encoding="utf-8-sig")
    print("\n기초 통계\n", summary.round(2).to_string())

    # 구간별 요약 (분할표)
    split = pd.DataFrame([
        {"구간": name, "시작": df["date"].iloc[a], "끝": df["date"].iloc[b - 1],
         "데이터 수": b - a, "OT 평균": df["OT"].iloc[a:b].mean(), "OT 표준편차": df["OT"].iloc[a:b].std()}
        for name, a, b in [("학습", 0, tr_end), ("검증", tr_end, va_end), ("테스트", va_end, te_end)]])
    split.to_csv(os.path.join(RESULT_DIR, "step1_split.csv"), index=False, encoding="utf-8-sig")
    print("\n분할표\n", split.round(2).to_string(index=False))

    # ③ OT 추이 + 분할 구간
    fig, ax = plt.subplots(figsize=(13, 4))
    ax.plot(df["date"], df["OT"], color="#2a78d6", linewidth=0.8)
    for label, a, b, shade in [("학습 60%", 0, tr_end, "#f3f3f3"), ("검증 20%", tr_end, va_end, "#e4e4e4"),
                               ("테스트 20%", va_end, te_end, "#d5d5d5")]:
        ax.axvspan(df["date"].iloc[a], df["date"].iloc[b - 1], color=shade, zorder=0)
        ax.text(df["date"].iloc[(a + b) // 2], df["OT"].max(), label,
                ha="center", va="bottom", fontsize=10, color="#555555")
    ax.set_title(f"{CONFIG['dataset']} 오일 온도(OT) 추이와 데이터 분할")
    ax.set_ylabel("OT (°C)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "step1_ot_timeline.png"))

    # ④ 상관관계 (학습 구간 기준) — -1~1 발산형 색상, 0은 흰색
    corr = df[cols].iloc[:tr_end].corr()
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(cols)), cols, rotation=45)
    ax.set_yticks(range(len(cols)), cols)
    ax.grid(False)
    for i in range(len(cols)):
        for j in range(len(cols)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=9,
                    color="white" if abs(v) > 0.6 else "#222222")
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("변수 간 상관계수 (학습 구간)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "step1_correlation.png"))
    print("\nOT와의 상관계수\n", corr["OT"].drop("OT").round(3).to_string())

    # ⑤ OT 자기상관: n시간 전 값과 얼마나 비슷한가 (학습 구간 기준)
    ot = df["OT"].values[:tr_end]
    max_lag = 24 * 8
    acf = [1.0] + [np.corrcoef(ot[:-k], ot[k:])[0, 1] for k in range(1, max_lag + 1)]
    fig, ax = plt.subplots(figsize=(10, 3.6))
    ax.plot(range(max_lag + 1), acf, color="#2a78d6")
    for lag in [24, 48, 96, 168]:                 # 입력 길이 후보 표시
        ax.axvline(lag, color="#bbbbbb", linestyle=":", linewidth=1)
        ax.text(lag, max(acf), f"{lag}h", ha="center", va="bottom", fontsize=9, color="#777777")
    ax.set_title("OT 자기상관 (점선 = 입력 길이 후보)")
    ax.set_xlabel("시차 (시간)")
    ax.set_ylabel("자기상관")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULT_DIR, "step1_autocorr.png"))

    print(f"\n결과 파일이 {RESULT_DIR}/ 폴더에 저장되었습니다.")
    plt.show()


if __name__ == "__main__":
    main()
