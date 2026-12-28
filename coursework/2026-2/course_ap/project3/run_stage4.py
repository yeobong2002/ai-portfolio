"""
4단계: 결과 분석 및 해석
3단계 최종 설정(stage3_out/best_config.json)과 캐시된 점수를 사용해, 해석에 필요한 분석을 추가로 수행한다.
(코드·CSV의 모델 키: GMM = 가우시안 혼합 모델, LSTM-AE = LSTM 오토인코더)

  A. 최종 모델 성능 비교 (전체 · 고장 유형 7종별)
  B. 탐지 지연: 고장 시작 후 첫 알람까지 걸린 시간 (현장 관점 지표)
  C. 파일별 쌍체 비교: 34개 파일의 ROC-AUC를 두 모델 간 Wilcoxon 부호순위 검정
  D. 오류 분석: 오경보·미탐이 어디서 생기는가 (고장 전 / 고장 중 / 고장 후)
  E. 고장 후 센서 상태: 고장이 끝난 뒤 센서 값이 고장 전 수준으로 돌아왔는가 (차이 크기와 방향)

사용법:
    python run_stage4.py --data SKAB/data --stage3 stage3_out --out stage4_out
(3단계를 먼저 실행해 stage3_out/cache 가 있어야 한다. 없으면 여기서 학습한다.)
"""
import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

import run_stage3 as s3
from skab_plot import MODEL_KO, SENSOR_KO, set_korean_font

COL = {"GMM": "#2a78d6", "LSTM-AE": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#ecebe7"

# 고장 유형 (data/README.md 기준)
def fault_type(file):
    g, n = file.split("/")[0], int(file.split("/")[1][:-4])
    if g == "valve1":
        return "입구 밸브 폐쇄"
    if g == "valve2":
        return "출구 밸브 폐쇄"
    if n <= 4:
        return "누수·물 추가"
    if n <= 9:
        return "회전축 불균형"
    if n <= 11:
        return "순환 수량 증가"
    if n <= 13:
        return "공동현상"
    return "고온수 공급"

TYPE_ORDER = ["입구 밸브 폐쇄", "출구 밸브 폐쇄", "누수·물 추가", "회전축 불균형",
              "순환 수량 증가", "공동현상", "고온수 공급"]


def per_file(model, cfg, epochs, seed):
    """파일별 y, 정규화 점수, 예측, 시각을 반환."""
    data = s3.get_data(cfg["sensors"])
    scores = s3.get_scores(model, cfg, epochs, seed)
    out = []
    for d in data:
        sc = scores[d["file"]]
        ns = sc["test"] / s3.threshold(sc["train"], cfg["thr"])
        p = s3.persistence((ns > 1).astype(int), cfg["k"])
        t = pd.to_datetime(d["datetime"][d["n_train"]:])
        out.append({"file": d["file"], "type": fault_type(d["file"]), "y": d["y_test"], "s": ns, "p": p,
                    "t": t, "X": d["X_test"], "sensors": d["sensors"]})
    return out


def m4(y, s, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    auc = roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan
    return {"F1": f1_score(y, p, zero_division=0), "FAR": fp / max(fp + tn, 1), "MAR": fn / max(fn + tp, 1), "ROC-AUC": auc}


def delay_seconds(f):
    """고장 시작 시각 → 고장 구간 안의 첫 알람 시각 (초). 고장 구간 안에서 알람이 없으면 NaN."""
    idx = np.where(f["y"] == 1)[0]
    a, b = idx[0], idx[-1]
    hit = np.where(f["p"][a:b + 1] == 1)[0]
    if len(hit) == 0:
        return np.nan
    return (f["t"][a + hit[0]] - f["t"][a]).total_seconds()


def error_breakdown(f):
    """오류를 구간별로 나눈다: 고장 전 정상 / 고장 중 / 고장 후 정상."""
    y, p = f["y"], f["p"]
    idx = np.where(y == 1)[0]
    pos = np.arange(len(y))
    pre, post, during = pos < idx[0], pos > idx[-1], (pos >= idx[0]) & (pos <= idx[-1])
    return {"pre_n": pre.sum(), "pre_fp": (p[pre] == 1).sum(),
            "post_n": post.sum(), "post_fp": (p[post] == 1).sum(),
            "dur_pos": ((y == 1) & during).sum(), "dur_fn": ((y == 1) & during & (p == 0)).sum()}


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--stage3", default="stage3_out")
    ap.add_argument("--out", default="stage4_out")
    ap.add_argument("--final-epochs", type=int, default=150)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    s3.ARGS = argparse.Namespace(data=args.data, out=args.stage3)
    set_korean_font()
    best = json.load(open(os.path.join(args.stage3, "best_config.json"), encoding="utf-8"))

    runs = {"GMM": [per_file("GMM", best["GMM"], None, 0)],
            "LSTM-AE": [per_file("LSTM-AE", best["LSTM-AE"], args.final_epochs, sd) for sd in args.seeds]}

    # ── A. 고장 유형별 성능 ──
    rows = []
    for model, seeds in runs.items():
        for typ in ["전체"] + TYPE_ORDER:
            vals = []
            for fs in seeds:
                sel = [f for f in fs if typ == "전체" or f["type"] == typ]
                y = np.concatenate([f["y"] for f in sel]); s = np.concatenate([f["s"] for f in sel])
                p = np.concatenate([f["p"] for f in sel])
                vals.append(m4(y, s, p))
            v = pd.DataFrame(vals).mean()
            n_files = len([f for f in seeds[0] if typ == "전체" or f["type"] == typ])
            rows.append({"model": model, "type": typ, "files": n_files, **v.to_dict()})
    by_type = pd.DataFrame(rows)
    by_type.to_csv(f"{args.out}/A_by_fault_type.csv", index=False, encoding="utf-8-sig")

    # ── B. 탐지 지연 ──
    # 고장 시작 직전에 이미 알람이 켜져 있으면(오경보가 이어지는 중) 지연이 0초로 계산되어 실제보다 좋아 보인다.
    # → 'already_on' 표시를 남기고, 요약은 알람이 꺼진 상태에서 고장이 시작된 경우만으로 계산한다.
    drows = []
    for model, seeds in runs.items():
        for sd_i, fs in enumerate(seeds):
            for f in fs:
                a = np.where(f["y"] == 1)[0][0]
                drows.append({"model": model, "seed_run": sd_i, "file": f["file"], "type": f["type"],
                              "delay_s": delay_seconds(f), "already_on": bool(a > 0 and f["p"][a - 1] == 1)})
    delay = pd.DataFrame(drows)
    clean = delay[~delay.already_on]
    already_on = (delay.groupby("model")["already_on"].sum() /
                  delay.groupby("model")["seed_run"].nunique()).round(1).to_dict()
    delay.to_csv(f"{args.out}/B_detection_delay.csv", index=False, encoding="utf-8-sig")

    # ── C. 파일별 AUC 쌍체 비교 ──
    auc_g = [m4(f["y"], f["s"], f["p"])["ROC-AUC"] for f in runs["GMM"][0]]
    auc_a = [np.mean([m4(fs[i]["y"], fs[i]["s"], fs[i]["p"])["ROC-AUC"] for fs in runs["LSTM-AE"]])
             for i in range(len(runs["GMM"][0]))]
    pf = pd.DataFrame({"file": [f["file"] for f in runs["GMM"][0]], "type": [f["type"] for f in runs["GMM"][0]],
                       "AUC_GMM": auc_g, "AUC_LSTM-AE": auc_a})
    pf.to_csv(f"{args.out}/C_per_file_auc.csv", index=False, encoding="utf-8-sig")
    stat, pval = wilcoxon(pf["AUC_GMM"], pf["AUC_LSTM-AE"])
    wins = int((pf["AUC_GMM"] > pf["AUC_LSTM-AE"]).sum())

    # ── D. 오류 분석 ──
    erows = []
    for model, seeds in runs.items():
        tot = pd.DataFrame([error_breakdown(f) for fs in seeds for f in fs]).sum()
        n_normal = tot.pre_n + tot.post_n
        erows.append({"model": model,
                      "고장 전 FAR": tot.pre_fp / tot.pre_n, "고장 후 FAR": tot.post_fp / tot.post_n,
                      "오경보 중 고장 후 비중": tot.post_fp / max(tot.pre_fp + tot.post_fp, 1),
                      "고장 후 정상 비중(전체 정상 중)": tot.post_n / n_normal,
                      "고장 중 MAR": tot.dur_fn / tot.dur_pos})
    err = pd.DataFrame(erows)
    err.to_csv(f"{args.out}/D_error_breakdown.csv", index=False, encoding="utf-8-sig")

    # ── E. 고장 후 장비 상태 (센서 8개, 파일별 정규화 z-score 기준) ──
    data8 = s3.get_data("all")
    srows = []
    for d in data8:
        y = d["y_test"]; idx = np.where(y == 1)[0]; pos = np.arange(len(y))
        pre = d["X_test"][pos < idx[0]]; post = d["X_test"][pos > idx[-1]]
        if len(pre) < 10 or len(post) < 10:
            continue
        for j, sname in enumerate(d["sensors"]):
            srows.append({"file": d["file"], "sensor": sname,
                          "pre_mean_z": pre[:, j].mean(), "post_mean_z": post[:, j].mean(),
                          "shift_abs": abs(post[:, j].mean() - pre[:, j].mean())})
    shift = pd.DataFrame(srows)
    shift.to_csv(f"{args.out}/E_post_fault_shift.csv", index=False, encoding="utf-8-sig")
    shift_sum = shift.groupby("sensor")[["shift_abs"]].median().sort_values("shift_abs", ascending=False)
    shift_sum["shift>1σ 파일 비율"] = shift.assign(big=shift.shift_abs > 1).groupby("sensor")["big"].mean()
    # 방향: 고장 후 평균이 고장 전보다 낮아진 파일 비율 (shift_abs는 방향을 뺀 크기이므로 따로 확인)
    shift_sum["고장 후 낮아진 파일 비율"] = shift.assign(down=shift.post_mean_z < shift.pre_mean_z).groupby("sensor")["down"].mean()
    shift_sum["파일 수"] = shift.groupby("sensor").size()

    # ── 출력 ──
    pd.set_option("display.width", 220)
    print("[A] 고장 유형별 성능\n", by_type.round(3).to_string(index=False))
    dsum = clean.groupby("model").agg(cases=("delay_s", "size"), median_delay_s=("delay_s", "median"),
                                      mean_delay_s=("delay_s", "mean"), max_delay_s=("delay_s", "max"),
                                      missed=("delay_s", lambda x: int(x.isna().sum())))
    dsum.to_csv(f"{args.out}/B_delay_summary.csv", encoding="utf-8-sig")
    print("\n[B] 탐지 지연 요약 (알람이 꺼진 상태에서 고장이 시작된 경우만)\n", dsum.round(1).to_string())
    print("[B] 고장 직전에 이미 알람이 켜져 있던 파일 수(seed 평균, 요약에서 제외):", already_on)
    print("\n[B] 유형별 중앙 지연(초, 같은 기준)\n", clean.pivot_table(index="type", columns="model", values="delay_s",
                                                       aggfunc="median").reindex(TYPE_ORDER).round(1).to_string())
    print(f"\n[C] 파일별 AUC: 가우시안 혼합 모델 우세 {wins}/34, 중앙값 가우시안 혼합 모델 {pf['AUC_GMM'].median():.3f} vs "
          f"LSTM 오토인코더 {pf['AUC_LSTM-AE'].median():.3f}, Wilcoxon p = {pval:.4f}")
    print("\n[D] 오류 분석\n", err.round(3).to_string(index=False))
    print("\n[E] 고장 후 센서 이동량 (|고장 후 평균 - 고장 전 평균|, z 단위, 파일 중앙값) 과 방향\n", shift_sum.round(2).to_string())

    summary = {"delay_median_s": dsum["median_delay_s"].to_dict(), "already_on_files": already_on, "wilcoxon_p": pval, "gmm_wins": wins, "n_files": len(pf),
               "auc_median_gmm": pf["AUC_GMM"].median(), "auc_median_ae": pf["AUC_LSTM-AE"].median()}
    json.dump(summary, open(f"{args.out}/summary.json", "w", encoding="utf-8"), ensure_ascii=False, indent=2)

    # ── 그래프 1: 고장 유형별 AUC ──
    fig, ax = plt.subplots(figsize=(11, 4))
    bt = by_type[by_type.type != "전체"]
    x = np.arange(len(TYPE_ORDER))
    for j, model in enumerate(["GMM", "LSTM-AE"]):
        v = bt[bt.model == model].set_index("type").reindex(TYPE_ORDER)["ROC-AUC"]
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.36, color=COL[model], label=MODEL_KO[model])
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.38, vi + 0.01, f"{vi:.2f}", ha="center", fontsize=8, color=INK2)
    nfiles = bt[bt.model == "GMM"].set_index("type").reindex(TYPE_ORDER)["files"]
    ax.set_xticks(x, [f"{t}\n({n}개 파일)" for t, n in zip(TYPE_ORDER, nfiles)], fontsize=9)
    ax.set_ylim(0.4, 1.05)
    ax.set_ylabel("ROC-AUC", color=INK2)
    ax.set_title("고장 유형별 ROC-AUC (최종 설정)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper left")
    style(ax)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig_A_auc_by_type.png", dpi=130); plt.close()

    # ── 그래프 2: 파일별 AUC 쌍체 비교 ──
    fig, ax = plt.subplots(figsize=(5.4, 5.2))
    markers = dict(zip(TYPE_ORDER, ["o", "s", "^", "D", "v", "P", "X"]))
    for typ in TYPE_ORDER:
        sub = pf[pf.type == typ]
        ax.scatter(sub["AUC_LSTM-AE"], sub["AUC_GMM"], marker=markers[typ], s=46, facecolor="white",
                   edgecolor=INK, linewidth=1.1, label=typ, zorder=3)
    lo = min(pf[["AUC_GMM", "AUC_LSTM-AE"]].min()) - 0.03
    ax.plot([lo, 1], [lo, 1], ls="--", color=INK2, lw=1)
    ax.text(lo + 0.02, 0.985, f"위쪽: 가우시안 혼합 모델 우세 ({wins}/34)", fontsize=9, color=COL["GMM"], va="top")
    ax.text(0.985, lo + 0.02, f"아래쪽: LSTM 오토인코더 우세 ({34 - wins}/34)", fontsize=9, color=COL["LSTM-AE"], ha="right")
    ax.set_xlim(lo, 1); ax.set_ylim(lo, 1)
    ax.set_xlabel("LSTM 오토인코더 ROC-AUC", color=INK2); ax.set_ylabel("가우시안 혼합 모델 ROC-AUC", color=INK2)
    ptxt = "p<0.001" if pval < 0.001 else f"p={pval:.3f}"
    ax.set_title(f"파일별 ROC-AUC 비교 (Wilcoxon {ptxt})", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(1.0, 0.0))
    style(ax); ax.grid(color=GRID, lw=0.8)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig_C_per_file_auc.png", dpi=130, bbox_inches="tight"); plt.close()

    # ── 그래프 3: 탐지 지연 ──
    fig, ax = plt.subplots(figsize=(11, 3.8))
    piv = clean.pivot_table(index="type", columns="model", values="delay_s", aggfunc="median").reindex(TYPE_ORDER)
    for j, model in enumerate(["GMM", "LSTM-AE"]):
        v = piv[model]
        ax.bar(x + (j - 0.5) * 0.38, v, width=0.36, color=COL[model], label=MODEL_KO[model])
        for xi, vi in zip(x, v):
            if np.isfinite(vi):
                ax.text(xi + (j - 0.5) * 0.38, vi + 2, f"{vi:.0f}", ha="center", fontsize=8, color=INK2)
    ax.set_xticks(x, TYPE_ORDER, fontsize=9)
    ax.set_ylabel("첫 알람까지 걸린 시간 (초, 중앙값)", color=INK2)
    ax.set_title("고장 유형별 탐지 지연 (낮을수록 빠름, 고장 직전 알람이 꺼져 있던 경우만)", loc="left", fontsize=11, color=INK)
    ax.legend(frameon=False, fontsize=9)
    style(ax)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig_B_delay.png", dpi=130); plt.close()

    # ── 그래프 4: 고장 후 센서 이동량 ──
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ss = shift_sum.sort_values("shift_abs")
    ax.barh([SENSOR_KO.get(i, i) for i in ss.index], ss["shift_abs"], color=INK2, height=0.6)
    ax.axvline(1, ls="--", color=INK2, lw=1)
    for i, (v, r) in enumerate(zip(ss["shift_abs"], ss["shift>1σ 파일 비율"])):
        ax.text(v + 0.05, i, f"{v:.2f}σ  (1σ 초과 파일 {r:.0%})", va="center", fontsize=8.5, color=INK,
                bbox=dict(facecolor="white", edgecolor="none", pad=1))
    ax.set_xlabel("|고장 후 평균 - 고장 전 평균| (학습 구간 표준편차 단위, 파일 중앙값)", color=INK2)
    ax.set_title("고장이 끝난 뒤에도 센서 값이 고장 전 수준으로 돌아오지 않는다", loc="left", fontsize=11, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)
    plt.tight_layout(); plt.savefig(f"{args.out}/fig_E_post_fault_shift.png", dpi=130); plt.close()
    print(f"\n결과가 '{args.out}' 폴더에 저장되었습니다.")


if __name__ == "__main__":
    main()
