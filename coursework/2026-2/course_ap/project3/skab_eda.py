"""
SKAB 데이터셋 탐색적 데이터 분석(EDA)
사용법: python skab_eda.py --data SKAB/data --out eda_out
"""
import argparse
import glob
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from skab_plot import SENSOR_KO, set_korean_font

SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
           "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
TRAIN_LEN = 400  # 파일별 앞 400행을 '정상 학습 구간'으로 가정


def load_all(data_dir):
    """이상 포함 파일 34개를 읽어 하나의 DataFrame으로 합친다."""
    frames = []
    for group in ["valve1", "valve2", "other"]:
        for path in sorted(glob.glob(f"{data_dir}/{group}/*.csv"),
                           key=lambda p: int(os.path.basename(p)[:-4])):
            df = pd.read_csv(path, sep=";", index_col="datetime", parse_dates=True)
            df["group"] = group
            df["file"] = f"{group}/{os.path.basename(path)}"
            df["t"] = np.arange(len(df))  # 파일 내 시점 번호
            frames.append(df)
    return pd.concat(frames)


def file_summary(df):
    """파일별 길이, 이상 비율, 첫 이상 위치, 결측치 개수."""
    rows = []
    for f, g in df.groupby("file", sort=False):
        idx = np.where(g["anomaly"].values == 1)[0]
        rows.append({
            "file": f,
            "group": g["group"].iloc[0],
            "rows": len(g),
            "anomaly_ratio": g["anomaly"].mean(),
            "first_anomaly_t": int(idx[0]) if len(idx) else -1,
            "anomaly_in_first_400": int(g["anomaly"].values[:TRAIN_LEN].sum()),
            "missing": int(g[SENSORS].isna().sum().sum()),
        })
    return pd.DataFrame(rows)


def plot_timeseries(df, file, out):
    """센서 8개 시계열 + 이상 구간(빨간 음영)."""
    g = df[df["file"] == file]
    fig, axes = plt.subplots(len(SENSORS), 1, figsize=(12, 13), sharex=True)
    for ax, s in zip(axes, SENSORS):
        ax.plot(g["t"], g[s], lw=0.8, color="#2b6cb0")
        ax.fill_between(g["t"], 0, 1, where=g["anomaly"] == 1,
                        transform=ax.get_xaxis_transform(), color="red", alpha=0.15)
        ax.axvline(TRAIN_LEN, color="gray", ls="--", lw=0.8)
        ax.set_ylabel(SENSOR_KO[s], rotation=0, ha="right", fontsize=9)
    axes[0].set_title(f"{file} — 빨간 음영: 이상 구간 / 점선: 학습·테스트 경계(t=400)")
    axes[-1].set_xlabel("시점 (초)")
    plt.tight_layout()
    plt.savefig(out, dpi=120)
    plt.close()


def per_file_zscore(df):
    """파일마다 앞 400행의 평균·표준편차로 표준화 (파일 간 기준값 차이 제거)."""
    parts = []
    for _, g in df.groupby("file", sort=False):
        base = g[SENSORS].iloc[:TRAIN_LEN]
        z = (g[SENSORS] - base.mean()) / (base.std() + 1e-8)
        parts.append(pd.concat([z, g[["anomaly", "group", "file", "t"]]], axis=1))
    return pd.concat(parts)


def effect_size(z):
    """그룹별로 '이상 구간 평균 - 정상 구간 평균'(표준화 단위)을 계산 → 어떤 센서가 반응하는지."""
    res = {}
    for grp, g in z.groupby("group"):
        res[grp] = (g[g["anomaly"] == 1][SENSORS].mean()
                    - g[g["anomaly"] == 0][SENSORS].mean())
    return pd.DataFrame(res).T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--out", default="eda_out")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    set_korean_font()

    df = load_all(args.data)
    free = pd.read_csv(f"{args.data}/anomaly-free/anomaly-free.csv",
                       sep=";", index_col="datetime", parse_dates=True)

    # 1) 기본 정보
    print("전체 행 수:", len(df), "/ 파일 수:", df["file"].nunique())
    print("전체 이상 비율: %.3f" % df["anomaly"].mean())
    print("\n그룹별 이상 비율:\n", df.groupby("group")["anomaly"].agg(["count", "mean"]))
    print("\n기술 통계:\n", df[SENSORS].describe().T.round(3))

    # 2) 파일별 요약
    summ = file_summary(df)
    summ.to_csv(f"{args.out}/file_summary.csv", index=False, encoding="utf-8-sig")
    print("\n파일별 요약:\n", summ.to_string(index=False))

    # 3) 시계열 예시 (그룹별 1개씩)
    for f in ["valve1/1.csv", "valve2/1.csv", "other/9.csv"]:
        plot_timeseries(df, f, f"{args.out}/ts_{f.replace('/', '_')[:-4]}.png")

    # 4) 정상 vs 이상 분포 (파일별 표준화 후)
    z = per_file_zscore(df)
    zm = z.melt(id_vars=["anomaly"], value_vars=SENSORS, var_name="sensor", value_name="z")
    zm["label"] = zm["anomaly"].map({0: "정상", 1: "이상"})
    zm["sensor"] = zm["sensor"].map(SENSOR_KO)
    plt.figure(figsize=(13, 5))
    sns.boxplot(data=zm, x="sensor", y="z", hue="label", showfliers=False,
                palette={"정상": "#4c78a8", "이상": "#e45756"})
    plt.xticks(rotation=20)
    plt.ylabel("z-score (파일별 앞 400행 기준)")
    plt.title("센서별 정상 vs 이상 분포")
    plt.tight_layout()
    plt.savefig(f"{args.out}/box_normal_vs_anomaly.png", dpi=120)
    plt.close()

    # 5) 이상 유형별 센서 반응도
    es = effect_size(z)
    print("\n그룹별 센서 반응도(이상평균-정상평균, z 단위):\n", es.round(2))
    plt.figure(figsize=(11, 3.2))
    sns.heatmap(es.rename(columns=SENSOR_KO), annot=True, fmt=".2f", cmap="RdBu_r", center=0)
    plt.yticks(rotation=0)
    plt.title("이상 유형별 센서 반응도 (이상 평균 - 정상 평균, z 단위)")
    plt.tight_layout()
    plt.savefig(f"{args.out}/effect_size_heatmap.png", dpi=120)
    plt.close()

    # 6) 센서 간 상관관계 (정상 데이터 기준)
    corr = free[SENSORS].corr()
    plt.figure(figsize=(8, 6.5))
    sns.heatmap(corr.rename(index=SENSOR_KO, columns=SENSOR_KO), annot=True, fmt=".2f", cmap="coolwarm", vmin=-1, vmax=1)
    plt.title("센서 간 상관관계 (고장 없는 데이터 anomaly-free.csv)")
    plt.tight_layout()
    plt.savefig(f"{args.out}/corr_anomaly_free.png", dpi=120)
    plt.close()

    # 7) 파일별 기준값 차이 (정규화가 왜 필요한지)
    base_means = df[df["t"] < TRAIN_LEN].groupby("file", sort=False)[["Temperature", "Volume Flow RateRMS", "Current"]].mean()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, c in zip(axes, base_means.columns):
        ax.bar(range(len(base_means)), base_means[c], color="#4c78a8")
        ax.axhline(free[c].mean(), color="green", ls="--", label="고장 없는 데이터 평균")
        ax.set_title(f"{SENSOR_KO[c]}: 파일별 정상 구간 평균")
        ax.set_xlabel("파일 번호(34개)")
        ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(f"{args.out}/baseline_shift.png", dpi=120)
    plt.close()

    print(f"\n그래프와 요약표가 '{args.out}' 폴더에 저장되었습니다.")


if __name__ == "__main__":
    main()
