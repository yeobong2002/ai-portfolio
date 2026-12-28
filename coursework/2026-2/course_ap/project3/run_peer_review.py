"""
동료검토 질문 3개에 대한 추가 실험
  Q1. 34개 파일 중 LSTM 오토인코더가 이긴 7개 파일에서는 무엇이 달랐나?
  Q2. 센서 3개 제거 효과가 고장 유형별로도 비슷했나?
  Q3. 고장 후 센서 값이 돌아오지 않을 때, 정상 상태를 어떻게 판단하면 좋은가?
      Q3-A 회복 구간 분리 : 센서의 hold초 이동평균이 기준 범위(±tol σ)에 들어올 때까지 '회복 중'으로 따로 표시
      Q3-B 기준 재보정   : 고장 해제 직후 N초(작업자가 정상 확인한 구간)로 임계값 재설정 / 모델 재학습
      Q3-C 센서별 처리   : 천천히 회복되는 온도 센서 2개를 고장 후 구간에서만 빼고 판단

전제
  - 3단계 최종 설정과 캐시된 점수(stage3_out/cache)를 그대로 쓴다. 가우시안 혼합 모델만 몇 번 다시 학습한다(수 초).
  - Q3에서는 '고장 해제 시점'을 정비 기록으로 안다고 가정한다(라벨의 마지막 이상 시점).
  - Q3의 방법들은 고장 후 구간의 판정만 바꾸므로, 고장 전·고장 중 구간의 결과는 그대로다.

실행: python run_peer_review.py --data SKAB/data --stage3 stage3_out --out peer_review_out
(코드·CSV의 모델 키: GMM = 가우시안 혼합 모델, LSTM-AE = LSTM 오토인코더)
"""
import argparse
import json
import os

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import run_stage3 as s3
import run_stage4 as s4
from skab_models import GMMDetector
from skab_plot import MODEL_KO, SENSOR_KO, set_korean_font
from skab_preprocess import SENSORS, prepare_all

COL = {"GMM": "#2a78d6", "LSTM-AE": "#eb6834"}
SEEDS = [0, 1, 2]
SLOW = ["Thermocouple", "Temperature"]       # 천천히 회복되는 센서 (4단계 분석 E: 3.10σ, 1.09σ)


def segments(y):
    """테스트 구간을 고장 전 / 고장 중 / 고장 후로 나누는 불리언 마스크."""
    idx = np.where(y == 1)[0]
    t = np.arange(len(y))
    return t < idx[0], (t >= idx[0]) & (t <= idx[-1]), t > idx[-1]


def auc(y, s):
    return roc_auc_score(y, s) if 0 < y.sum() < len(y) else np.nan


def final_runs(best):
    """최종 설정의 파일별 결과. LSTM 오토인코더는 seed 3개 각각."""
    runs = {"GMM": [s4.per_file("GMM", best["GMM"], 0, 0)]}
    runs["LSTM-AE"] = [s4.per_file("LSTM-AE", best["LSTM-AE"], ARGS.final_epochs, sd) for sd in SEEDS]
    return runs


# ──────────────────────────────────────────────
# Q1. LSTM 오토인코더가 이긴 파일 분석
# ──────────────────────────────────────────────
def q1(runs):
    rows = []
    for model, seed_runs in runs.items():
        for sd, rr in enumerate(seed_runs):
            for f in rr:
                pre, mid, post = segments(f["y"])
                keep = ~post
                rows.append({"model": model, "seed": sd, "file": f["file"], "type": f["type"],
                             "AUC": auc(f["y"], f["s"]),
                             "AUC_고장후제외": auc(f["y"][keep], f["s"][keep]),
                             "FAR_고장전": f["p"][pre].mean() if pre.any() else np.nan,
                             "FAR_고장후": f["p"][post].mean() if post.any() else np.nan,
                             "MAR": 1 - f["p"][mid].mean()})
    per = pd.DataFrame(rows).groupby(["model", "file", "type"]).mean(numeric_only=True).drop(columns="seed")
    wide = per.unstack("model")
    wide.columns = [f"{m}_{c}" for c, m in wide.columns]
    wide = wide.reset_index()
    wide["AUC_차이"] = wide["GMM_AUC"] - wide["LSTM-AE_AUC"]
    lost = wide[wide["AUC_차이"] <= 0].sort_values("AUC_차이").copy()

    def cause(r):
        if r["GMM_AUC"] > 0.99 and r["LSTM-AE_AUC"] > 0.99:
            return "사실상 동점 (둘 다 0.99 이상)"
        if r["GMM_AUC_고장후제외"] > r["LSTM-AE_AUC_고장후제외"]:
            return "고장 후 오경보 (고장 후 제외 시 가우시안 혼합 모델 우세)"
        if r["GMM_MAR"] > r["LSTM-AE_MAR"]:
            return "미탐이 많음"
        return "고장 전 오경보가 많음"
    lost["원인"] = lost.apply(cause, axis=1)
    lost.to_csv(f"{ARGS.out}/Q1_lstm_wins.csv", index=False, encoding="utf-8-sig")
    wide.to_csv(f"{ARGS.out}/Q1_per_file.csv", index=False, encoding="utf-8-sig")

    # 전체 34개 파일에서도, 고장 후 구간을 빼면 몇 개를 이기는가
    wins_all = int((wide["AUC_차이"] > 0).sum())
    wins_nopost = int((wide["GMM_AUC_고장후제외"] > wide["LSTM-AE_AUC_고장후제외"]).sum())
    print(f"\n[Q1] 가우시안 혼합 모델 우세: 전체 {wins_all}/34 → 고장 후 구간 제외 시 {wins_nopost}/34")
    print(lost[["file", "type", "GMM_AUC", "LSTM-AE_AUC", "GMM_AUC_고장후제외", "LSTM-AE_AUC_고장후제외",
                "GMM_FAR_고장후", "원인"]].round(3).to_string(index=False))

    # 그래프: 전체 AUC vs 고장 후 제외 AUC (LSTM 오토인코더가 이긴 파일 강조)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.4), sharey=True)
    for ax, (suffix, title) in zip(axes, [("AUC", "전체 테스트 구간"), ("AUC_고장후제외", "고장 후 구간 제외")]):
        x, y = wide[f"LSTM-AE_{suffix}"], wide[f"GMM_{suffix}"]
        hl = wide["file"].isin(lost["file"])
        ax.scatter(x[~hl], y[~hl], s=26, color="#9aa3b5", label="나머지 파일")
        ax.scatter(x[hl], y[hl], s=40, color=COL["LSTM-AE"], label="LSTM 오토인코더가 이긴 7개")
        for _, r in wide[hl].iterrows():
            if r["GMM_AUC"] < 0.99:
                off = {"valve1/3.csv": (-48, -12), "valve1/1.csv": (6, 4)}.get(r["file"], (5, -11))
                ax.annotate(r["file"].replace(".csv", ""), (r[f"LSTM-AE_{suffix}"], r[f"GMM_{suffix}"]),
                            fontsize=7.5, xytext=off, textcoords="offset points")
        ax.plot([0.2, 1], [0.2, 1], ls="--", color="#52514e", lw=1)
        ax.set_title(f"{title} (가우시안 혼합 모델 우세 {int((y > x).sum())}/34)", loc="left", fontsize=10.5)
        ax.set_xlabel("LSTM 오토인코더 ROC-AUC"); ax.set_xlim(0.2, 1.02); ax.set_ylim(0.2, 1.02)
        s4.style(ax)
    axes[0].set_ylabel("가우시안 혼합 모델 ROC-AUC"); axes[0].legend(frameon=False, fontsize=8.5, loc="lower right")
    plt.tight_layout(); plt.savefig(f"{ARGS.out}/Q1_auc_post_excluded.png", dpi=130); plt.close()
    return {"wins_all": wins_all, "wins_without_post_fault": wins_nopost}


# ──────────────────────────────────────────────
# Q2. 센서 제거 효과의 고장 유형별 차이
# ──────────────────────────────────────────────
def type_auc(rr):
    out = {}
    for t in s4.TYPE_ORDER:
        g = [f for f in rr if f["type"] == t]
        out[t] = auc(np.concatenate([f["y"] for f in g]), np.concatenate([f["s"] for f in g]))
    return out


def q2():
    base = dict(s3.BASE, thr="p99", k=1)            # 점수 비교이므로 판정 설정은 기준값(AUC에는 영향 없음)
    rows, file_rows = [], []
    configs = [("GMM", "8개 센서, 성분 3", dict(base, sensors="all", gmm_k=3), 0, [0]),
               ("GMM", "5개 센서, 성분 3", dict(base, sensors="-P-V-C", gmm_k=3), 0, [0]),
               ("GMM", "8개 센서, 성분 5", dict(base, sensors="all", gmm_k=5), 0, [0]),
               ("GMM", "5개 센서, 성분 5 (최종)", dict(base, sensors="-P-V-C", gmm_k=5), 0, [0]),
               ("LSTM-AE", "8개 센서 (150에포크)", dict(base, sensors="all"), ARGS.final_epochs, SEEDS),
               ("LSTM-AE", "6개 센서 (150에포크, 최종)", dict(base, sensors="-P-V"), ARGS.final_epochs, SEEDS)]
    for model, name, cfg, ep, seeds in configs:
        per_seed = [s4.per_file(model, cfg, ep, sd) for sd in seeds]
        ta = pd.DataFrame([type_auc(rr) for rr in per_seed]).mean()
        rows.append({"model": model, "config": name, **ta.to_dict()})
        for rr in per_seed:
            for f in rr:
                file_rows.append({"model": model, "config": name, "file": f["file"], "AUC": auc(f["y"], f["s"])})
    tab = pd.DataFrame(rows).set_index(["model", "config"]).T
    n_files = {t: sum(s4.fault_type(f) == t for f in pd.DataFrame(file_rows)["file"].unique()) for t in s4.TYPE_ORDER}
    tab.insert(0, "파일 수", pd.Series(n_files))
    g = ("GMM", "5개 센서, 성분 3"), ("GMM", "8개 센서, 성분 3"), ("GMM", "5개 센서, 성분 5 (최종)"), ("GMM", "8개 센서, 성분 5")
    tab["센서 제거 효과 (성분 3)"] = tab[g[0]] - tab[g[1]]
    tab["센서 제거 효과 (성분 5)"] = tab[g[2]] - tab[g[3]]
    tab["센서 제거 효과 (LSTM 오토인코더)"] = tab[("LSTM-AE", "6개 센서 (150에포크, 최종)")] - tab[("LSTM-AE", "8개 센서 (150에포크)")]
    tab.to_csv(f"{ARGS.out}/Q2_by_fault_type.csv", encoding="utf-8-sig")

    fr = pd.DataFrame(file_rows).groupby(["model", "config", "file"])["AUC"].mean().unstack(["model", "config"])
    improved = {
        "GMM 성분 3": int((fr[g[0]] > fr[g[1]]).sum()),
        "GMM 성분 5": int((fr[g[2]] > fr[g[3]]).sum()),
        "LSTM-AE": int((fr[("LSTM-AE", "6개 센서 (150에포크, 최종)")] > fr[("LSTM-AE", "8개 센서 (150에포크)")]).sum()),
    }
    print("\n[Q2] 센서 제거 효과 (고장 유형별 ROC-AUC 변화)")
    print(tab[["파일 수", "센서 제거 효과 (성분 3)", "센서 제거 효과 (성분 5)", "센서 제거 효과 (LSTM 오토인코더)"]].round(3).to_string())
    print("   센서 제거로 AUC가 오른 파일 수:", {k: f"{v}/34" for k, v in improved.items()})

    # 그래프: 유형별 센서 제거 효과
    eff = tab[["센서 제거 효과 (성분 3)", "센서 제거 효과 (성분 5)", "센서 제거 효과 (LSTM 오토인코더)"]]
    fig, ax = plt.subplots(figsize=(11, 4))
    x = np.arange(len(eff)); w = 0.27
    colors = ["#9cc1ee", COL["GMM"], COL["LSTM-AE"]]
    labels = ["가우시안 혼합 모델 (성분 3)", "가우시안 혼합 모델 (성분 5, 최종)", "LSTM 오토인코더 (압력·전압 제외)"]
    for j, c in enumerate(eff.columns):
        ax.bar(x + (j - 1) * w, eff[c], width=w * 0.95, color=colors[j], label=labels[j])
    ax.axhline(0, color="#52514e", lw=1)
    ax.set_xticks(x, [f"{t}\n({n}개 파일)" for t, n in zip(eff.index, tab["파일 수"])], fontsize=9)
    ax.set_ylabel("센서 제거 후 ROC-AUC 변화")
    ax.set_title("고장 유형별 센서 제거 효과 (+ = 향상)", loc="left", fontsize=11)
    s4.style(ax)
    fig.legend(*ax.get_legend_handles_labels(), frameon=False, fontsize=8.5, ncol=3, loc="upper right")
    plt.tight_layout(rect=(0, 0, 1, 0.93)); plt.savefig(f"{ARGS.out}/Q2_sensor_removal_by_type.png", dpi=130); plt.close()
    return improved


# ──────────────────────────────────────────────
# Q3. 고장 후 정상 상태 판단 방법
# ──────────────────────────────────────────────
def recovery_mask(z_post, tol, hold):
    """
    고장 후 구간에서 '회복 중'인 시점(True).
    각 센서의 최근 hold초 이동평균이 모두 학습 기준 ±tol(σ) 안에 처음 들어온 시점부터 '정상'으로 본다.
    (시점마다 ±tol을 요구하면 정상 구간에서도 거의 통과하지 못하므로 이동평균을 쓴다. 과거 값만 사용)
    """
    ma = pd.DataFrame(z_post).rolling(hold, min_periods=hold).mean().to_numpy()
    ok = np.zeros(len(z_post), dtype=bool)
    valid = ~np.isnan(ma).any(axis=1)
    ok[valid] = (np.abs(ma[valid]) <= tol).all(axis=1)
    first = np.argmax(ok) if ok.any() else len(z_post)
    rec = np.ones(len(z_post), dtype=bool)
    rec[first:] = False
    return rec


def gmm_scores(X_fit, X_eval, k):
    det = GMMDetector(k, "full")
    det.fit([{"file": "x", "X_train": X_fit}])
    m = det.models["x"]
    return -m.score_samples(X_fit), -m.score_samples(X_eval)


def q3(best, runs):
    gcfg, acfg = best["GMM"], best["LSTM-AE"]
    data_g = {d["file"]: d for d in s3.get_data(gcfg["sensors"])}
    slow_free = [s for s in s3.SENSOR_SETS[gcfg["sensors"]] if s not in SLOW]
    data_ns = {d["file"]: d for d in prepare_all(ARGS.data, sensors=slow_free, download=False)}
    rows = []

    def add(method, model, seed, f, post, p_post, extra=None):
        r = {"method": method, "model": model, "seed": seed, "file": f, "post_n": int(post.sum()),
             "FA_고장후": int(p_post.sum())}
        r.update(extra or {})
        rows.append(r)

    for model, seed_runs in runs.items():
        cfg = gcfg if model == "GMM" else acfg
        for sd, rr in enumerate(seed_runs):
            for f in rr:
                y, s, p = f["y"], f["s"], f["p"]
                pre, mid, post = segments(y)
                if post.sum() < ARGS.min_post:
                    continue
                pp = p[post]
                add("0 기존", model, sd, f["file"], post, pp)

                # Q3-A 회복 구간 분리: 회복 중 알람은 '회복 중 상태'로 표시하고 오경보로 세지 않음
                fast = [j for j, sn in enumerate(f["sensors"]) if sn not in SLOW]
                for label, cols in [("전체 센서", slice(None)), ("빠른 센서만", fast)]:
                    rec = recovery_mask(f["X"][post][:, cols], ARGS.tol, ARGS.hold)
                    # 같은 기준을 고장 전 정상 구간에 적용했을 때 통과하는가 (기준이 너무 엄격하지 않은지 확인)
                    pre_ok = (bool((~recovery_mask(f["X"][pre][:, cols], ARGS.tol, ARGS.hold)).any())
                              if pre.sum() >= ARGS.hold else np.nan)
                    add(f"A 회복 구간 분리 ({label}, ±{ARGS.tol:g}σ)", model, sd, f["file"], post, pp[~rec],
                        {"회복중_비율": rec.mean(), "정상확정_n": int((~rec).sum()), "회복판정": bool((~rec).any()),
                         "고장전_통과": pre_ok})

                # Q3-B 기준 재보정: 고장 해제 직후 N초를 정상으로 확인했다고 보고, 그 뒤 구간을 평가
                post_idx = np.where(post)[0]
                for n in ARGS.calib:
                    if len(post_idx) <= n + 30:
                        continue
                    cal, ev = post_idx[:n], post_idx[n:]
                    base_fa = p[ev].sum()
                    # B1 임계값 재설정: 확인 구간 점수의 같은 백분위로 새 임계값 (학습 때보다 낮아지지는 않게)
                    q = float(cfg["thr"][1:]) if cfg["thr"].startswith("p") else 99.0
                    thr_new = max(1.0, np.percentile(s[cal], q))
                    p_b1 = s3.persistence((s[ev] / thr_new > 1).astype(int), cfg["k"])
                    extra = {"평가_n": len(ev), "기존_FA": int(base_fa)}
                    # 새 임계값으로 원래 고장 구간을 판정하면 얼마나 놓치는가 (새 고장을 놓칠 위험의 대리 지표)
                    p_fault = s3.persistence((s / thr_new > 1).astype(int), cfg["k"])[mid]
                    add(f"B1 임계값 재설정 ({n}초)", model, sd, f["file"], post, p_b1,
                        dict(extra, 고장구간_MAR=1 - p_fault.mean(), 기존_고장구간_MAR=1 - p[mid].mean()))
                    # B2 모델 재학습 (가우시안 혼합 모델만): 학습 구간 + 확인 구간으로 다시 학습
                    if model == "GMM":
                        d = data_g[f["file"]]
                        X_fit = np.vstack([d["X_train"], d["X_test"][cal]])
                        tr, te = gmm_scores(X_fit, d["X_test"], cfg["gmm_k"])
                        thr = s3.threshold(tr, cfg["thr"])
                        p_new = s3.persistence((te / thr > 1).astype(int), cfg["k"])
                        miss_fault = 1 - p_new[mid].mean()          # 다시 배운 모델이 원래 고장을 여전히 잡는가
                        add(f"B2 모델 재학습 ({n}초)", model, sd, f["file"], post, p_new[ev],
                            dict(extra, 고장구간_MAR=miss_fault, 기존_고장구간_MAR=1 - p[mid].mean()))

                # Q3-C 센서별 처리 (가우시안 혼합 모델만): 고장 후 구간에서만 온도 센서 2개를 빼고 판단
                if model == "GMM":
                    d = data_ns[f["file"]]
                    tr, te = gmm_scores(d["X_train"], d["X_test"], cfg["gmm_k"])
                    p_ns = s3.persistence((te / s3.threshold(tr, cfg["thr"]) > 1).astype(int), cfg["k"])
                    add("C 고장 후 온도 센서 제외", model, sd, f["file"], post, p_ns[post],
                        {"고장구간_MAR_온도제외": 1 - p_ns[mid].mean()})

    raw = pd.DataFrame(rows)
    raw.to_csv(f"{ARGS.out}/Q3_raw.csv", index=False, encoding="utf-8-sig")

    # 요약: 고장 후 구간 오경보율 (seed 평균)
    def summarize(g, method):
        out = {"파일 수": g["file"].nunique()}
        if method.startswith("A"):
            n_ok = g["정상확정_n"].sum()
            out["오경보율"] = g["FA_고장후"].sum() / n_ok if n_ok else np.nan   # 정상으로 확정된 시점 기준
            out["회복 중 비율"] = (g["회복중_비율"] * g["post_n"]).sum() / g["post_n"].sum()
            out["회복 판정 파일 비율"] = g["회복판정"].mean()
            out["고장 전 정상 구간 통과 비율"] = g["고장전_통과"].dropna().astype(float).mean()
        elif method.startswith("B"):
            out["오경보율"] = g["FA_고장후"].sum() / g["평가_n"].sum()
            out["같은 구간 기존 오경보율"] = g["기존_FA"].sum() / g["평가_n"].sum()
            if "고장구간_MAR" in g and g["고장구간_MAR"].notna().any():
                out["원래 고장 미탐율 (바꾼 뒤)"] = g["고장구간_MAR"].mean()
                out["원래 고장 미탐율 (기존)"] = g["기존_고장구간_MAR"].mean()
        else:
            out["오경보율"] = g["FA_고장후"].sum() / g["post_n"].sum()
            if "고장구간_MAR_온도제외" in g and g["고장구간_MAR_온도제외"].notna().any():
                out["고장 구간 미탐율 (온도 제외 모델)"] = g["고장구간_MAR_온도제외"].mean()
        return out

    recs = [dict(model=m, method=me, seed=sd, **summarize(g, me))
            for (m, me, sd), g in raw.groupby(["model", "method", "seed"])]
    summ = pd.DataFrame(recs).drop(columns="seed").groupby(["model", "method"]).mean()
    summ.to_csv(f"{ARGS.out}/Q3_summary.csv", encoding="utf-8-sig")
    print("\n[Q3] 고장 후 구간의 정상 판단 방법별 오경보율")
    print(summ.round(3).to_string())

    # 그래프: 방법별 고장 후 오경보율
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharey=True)
    for ax, model in zip(axes, ["GMM", "LSTM-AE"]):
        sm = summ.loc[model].reset_index()
        ax.barh(sm["method"], sm["오경보율"], color=COL[model], height=0.6)
        for i, v in enumerate(sm["오경보율"]):
            if np.isfinite(v):
                ax.text(v + 0.01, i, f"{v:.0%}", va="center", fontsize=8.5)
        ax.invert_yaxis(); ax.set_xlim(0, 1.05)
        ax.set_title(MODEL_KO[model], loc="left", fontsize=11); ax.set_xlabel("고장 후 구간 오경보율")
        s4.style(ax)
    fig.suptitle("고장 후 정상 판단 방법별 오경보율 (A는 '정상 확정' 시점 기준, B는 확인 구간 이후 기준)",
                 x=0.01, ha="left", fontsize=10)
    plt.tight_layout(); plt.savefig(f"{ARGS.out}/Q3_post_fault_methods.png", dpi=130); plt.close()
    return summ


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--stage3", default="stage3_out")
    ap.add_argument("--out", default="peer_review_out")
    ap.add_argument("--final-epochs", type=int, default=150)
    ap.add_argument("--hold", type=int, default=60, help="Q3-A: 이동평균 길이(초)")
    ap.add_argument("--tol", type=float, default=2.0, help="Q3-A: 기준 범위 (학습 구간 표준편차 단위)")
    ap.add_argument("--calib", type=int, nargs="+", default=[60, 120], help="Q3-B: 고장 해제 후 확인 구간 길이(초)")
    ap.add_argument("--min-post", type=int, default=30, help="고장 후 구간이 이보다 짧은 파일은 Q3에서 제외")
    ARGS = ap.parse_args()
    os.makedirs(ARGS.out, exist_ok=True)
    set_korean_font()
    s3.ARGS = argparse.Namespace(data=ARGS.data, out=ARGS.stage3)   # 3단계 캐시 사용

    with open(f"{ARGS.stage3}/best_config.json", encoding="utf-8") as f:
        best = json.load(f)
    runs = final_runs(best)
    res = {"Q1": q1(runs), "Q2_improved_files": q2()}
    q3(best, runs)
    with open(f"{ARGS.out}/summary.json", "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"\n결과를 '{ARGS.out}' 폴더에 저장했습니다.")


if __name__ == "__main__":
    main()
