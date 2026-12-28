"""
3단계: 성능 개선 및 최적화 (한 번에 한 요인씩 바꾸는 실험)
기준 설정에서 '한 번에 한 가지만' 바꿔 효과를 측정하고, 실험별 최적 설정을 합쳐 최종 모델을 만든다.
(모델 키: GMM = 가우시안 혼합 모델, LSTM-AE = LSTM 오토인코더)

  E1 임계값        : 학습 점수의 상위 5/1/0.5/0.1% (p95/p99/p99.5/p99.9), 평균+3σ
  E2 센서 선택     : 8개 전체 / 압력 제외 / 압력·전압 제외 / 압력·전압·전류 제외
  E3 윈도우 길이   : (LSTM 오토인코더) 30 / 60 / 120초
  E4 연속 k초 후처리: k초(1/3/5/10) 연속으로 임계값을 넘을 때만 알람
  E5 모델 크기     : (가우시안 혼합 모델) 성분 수 1/2/3/5, 공분산 full/diag
                     (LSTM 오토인코더) 잠재 크기 16/32/64

선정 기준
  - 점수 자체를 바꾸는 실험(E2, E3, E5): ROC-AUC (임계값과 무관한 구분 능력)
      · LSTM 오토인코더는 seed 3개 평균으로 비교 (신경망은 seed에 따라 결과가 흔들리므로)
      · 기준 설정보다 AUC가 max(0.005, seed 표준편차) 넘게 높을 때만 설정을 바꾼다
        → 우연한 작은 차이로 설정이 바뀌는 것을 막는다 (실행 환경이 달라도 같은 결론)
  - 판정 방식을 바꾸는 실험(E1, E4): F1 (계획서의 주 지표, seed 평균), FAR·MAR 함께 보고

사용법:
    python run_stage3.py --data SKAB/data --out stage3_out
    python run_stage3.py --ae-epochs 60 --final-epochs 150 --seeds 0 1 2 --ablation-seeds 0 1 2
학습한 점수는 stage3_out/cache/ 에 저장되어, 다시 실행하면 학습을 건너뛴다.
"""
import argparse
import hashlib
import json
import os
import pickle
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score

from skab_models import GMMDetector, LSTMAEDetector
from skab_preprocess import SENSORS, prepare_all
from skab_plot import MODEL_KO, MODEL_SHORT, set_korean_font

ARGS = None
DATA_CACHE = {}
CACHE_VERSION = 2   # 학습 방식이 바뀌면 올린다 (v2: CPU 난수로 미니배치 섞기)
MIN_GAIN = 0.005    # 설정을 바꾸기 위한 최소 AUC 향상폭

BASE = {"sensors": "all", "gmm_k": 3, "gmm_cov": "full",
        "L": 60, "latent": 32, "thr": "p99", "k": 1}
SENSOR_SETS = {
    "all": SENSORS,
    "-P": [s for s in SENSORS if s != "Pressure"],
    "-P-V": [s for s in SENSORS if s not in ("Pressure", "Voltage")],
    "-P-V-C": [s for s in SENSORS if s not in ("Pressure", "Voltage", "Current")],
}
THR_KO = {"p95": "상위 5%", "p99": "상위 1%", "p99.5": "상위 0.5%", "p99.9": "상위 0.1%", "mean3sd": "평균+3σ"}
SENSOR_SET_KO = {"all": "8개", "-P": "-압력", "-P-V": "-압력·전압", "-P-V-C": "-압력·전압·전류"}


# ──────────────────────────────────────────────
# 데이터·점수 준비 (캐시 사용)
# ──────────────────────────────────────────────
def get_data(sensors):
    if sensors not in DATA_CACHE:
        DATA_CACHE[sensors] = prepare_all(ARGS.data, sensors=SENSOR_SETS[sensors], download=(not DATA_CACHE))
    return DATA_CACHE[sensors]


def get_scores(model, cfg, epochs=None, seed=0):
    """모델 점수(정규화 전 원점수)를 계산하거나 캐시에서 읽는다."""
    if model == "GMM":
        keycfg = {k: cfg[k] for k in ("sensors", "gmm_k", "gmm_cov")}
    else:
        keycfg = {k: cfg[k] for k in ("sensors", "L", "latent")}
        keycfg.update(epochs=epochs, seed=seed, v=CACHE_VERSION)
    key = model + "_" + hashlib.md5(json.dumps(keycfg, sort_keys=True).encode()).hexdigest()[:10]
    path = os.path.join(ARGS.out, "cache", key + ".pkl")
    if os.path.exists(path):
        with open(path, "rb") as f:
            return pickle.load(f)

    t0 = time.time()
    if model == "GMM":
        data = get_data(cfg["sensors"])
        scores = GMMDetector(cfg["gmm_k"], cfg["gmm_cov"]).fit(data).score(data)
    else:
        data = get_data(cfg["sensors"])
        det = LSTMAEDetector(L=cfg["L"], latent=cfg["latent"], epochs=epochs, seed=seed, verbose=False)
        scores = det.fit(data).score(data)
    print(f"  [{model}] {keycfg} 학습 {time.time() - t0:.0f}초", flush=True)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(scores, f)
    return scores


# ──────────────────────────────────────────────
# 판정 (임계값 + 후처리) 과 평가
# ──────────────────────────────────────────────
def threshold(train_scores, method):
    if method.startswith("p"):
        return np.percentile(train_scores, float(method[1:]))
    if method == "mean3sd":
        return train_scores.mean() + 3 * train_scores.std()
    raise ValueError(method)


def persistence(pred, k):
    """[E4] 최근 k초가 모두 임계값을 넘었을 때만 알람 (과거 값만 사용 → 실시간 적용 가능)."""
    if k <= 1:
        return pred
    run = np.zeros(len(pred), dtype=int)
    c = 0
    for i, p in enumerate(pred):
        c = c + 1 if p else 0
        run[i] = c
    return (run >= k).astype(int)


def decide(scores, data, thr="p99", k=1):
    """파일별로 임계값을 정해 판정. 반환: y, 정규화 점수, 예측, 그룹."""
    ys, ss, ps, gs = [], [], [], []
    for d in data:
        s = scores[d["file"]]
        t = threshold(s["train"], thr)
        ns = s["test"] / t
        ys.append(d["y_test"]); ss.append(ns); gs += [d["group"]] * len(ns)
        ps.append(persistence((ns > 1).astype(int), k))
    return np.concatenate(ys), np.concatenate(ss), np.concatenate(ps), np.array(gs)


def metrics(y, s, p):
    tn, fp, fn, tp = confusion_matrix(y, p, labels=[0, 1]).ravel()
    return {"F1": f1_score(y, p), "FAR": fp / (fp + tn), "MAR": fn / (fn + tp), "ROC-AUC": roc_auc_score(y, s)}


def evaluate_seeds(model, cfg, epochs, seeds):
    """여러 seed로 평가해 평균과 표준편차를 반환. (GMM은 seed와 무관하게 결과가 같다)"""
    rs = pd.DataFrame([evaluate(model, cfg, epochs, sd) for sd in seeds])
    out = rs.mean().to_dict()
    out.update({f"{c}_std": (rs[c].std(ddof=0) if len(seeds) > 1 else 0.0) for c in rs.columns})
    return out


def evaluate(model, cfg, epochs=None, seed=0, by_group=False):
    data = get_data(cfg["sensors"])
    scores = get_scores(model, cfg, epochs, seed)
    y, s, p, g = decide(scores, data, cfg["thr"], cfg["k"])
    out = metrics(y, s, p)
    if by_group:
        for grp in ["valve1", "valve2", "other"]:
            m = g == grp
            out.update({f"{grp}_{k}": v for k, v in metrics(y[m], s[m], p[m]).items()})
    return out


# ──────────────────────────────────────────────
# 실험
# ──────────────────────────────────────────────
def run_experiments():
    rows = []

    def add(exp, model, name, value, cfg, epochs=None):
        seeds = [0] if model == "GMM" else ARGS.ablation_seeds
        r = evaluate_seeds(model, cfg, epochs, seeds)
        rows.append({"exp": exp, "model": model, "factor": name, "value": str(value), "seeds": len(seeds), **r})
        pm = f" ±{r['ROC-AUC_std']:.3f}" if len(seeds) > 1 else ""
        print(f"{exp} {model:8s} {name}={value!s:12s} F1 {r['F1']:.3f} FAR {r['FAR']:.3f} "
              f"MAR {r['MAR']:.3f} AUC {r['ROC-AUC']:.3f}{pm}", flush=True)

    E = ARGS.ae_epochs
    models = [("GMM", None), ("LSTM-AE", E)]

    for m, ep in models:                                   # E1 임계값
        for v in ["p95", "p99", "p99.5", "p99.9", "mean3sd"]:
            add("E1", m, "thr", v, {**BASE, "thr": v}, ep)
    for m, ep in models:                                   # E2 센서
        for v in SENSOR_SETS:
            add("E2", m, "sensors", v, {**BASE, "sensors": v}, ep)
    for v in [30, 60, 120]:                                # E3 윈도우 (LSTM 오토인코더)
        add("E3", "LSTM-AE", "L", v, {**BASE, "L": v}, E)
    for m, ep in models:                                   # E4 연속 k초 후처리
        for v in [1, 3, 5, 10]:
            add("E4", m, "k", v, {**BASE, "k": v}, ep)
    for v in [1, 2, 3, 5]:                                 # E5 모델 크기
        add("E5", "GMM", "gmm_k", v, {**BASE, "gmm_k": v})
    add("E5", "GMM", "gmm_cov", "diag", {**BASE, "gmm_cov": "diag"})
    for v in [16, 32, 64]:
        add("E5", "LSTM-AE", "latent", v, {**BASE, "latent": v}, E)
    return pd.DataFrame(rows)


MAX_FAR = 0.9   # 오경보율이 이보다 높으면 판정이 무너진 것으로 보고 후보에서 제외


SELECTION_LOG = []


def pick_score_config(res, model):
    """
    1단계 선택: 점수 자체를 바꾸는 요인(E2·E3·E5)을 ROC-AUC로 선택.
      - 기준 임계값(p99)에서 FAR > MAX_FAR인 설정(판정이 무너진 설정)은 후보에서 제외
      - 가장 AUC가 높은 후보가 기준 설정보다 max(MIN_GAIN, 두 설정의 seed 표준편차) 넘게
        높을 때만 그 값으로 바꾸고, 아니면 기준 값을 유지한다.
    """
    cfg = dict(BASE)
    r = res[res.model == model]
    factors = [("sensors", "sensors"), ("L", "L"), ("gmm_k", "gmm_k"), ("latent", "latent"), ("gmm_cov", "gmm_cov")]
    for factor, key in factors:
        sub = r[r.factor == factor]
        if factor == "gmm_cov" and len(sub):               # diag 1개뿐 → 기준(full, K=3)과 비교
            sub = pd.concat([r[(r.factor == "gmm_k") & (r.value == str(BASE["gmm_k"]))].assign(value="full"), sub])
        if not len(sub):
            continue
        base_row = sub[sub.value == str(BASE[key])].iloc[0]
        cand = sub[(sub.FAR <= MAX_FAR) & (sub.value != str(BASE[key]))]
        if not len(cand):
            continue
        best = cand.loc[cand["ROC-AUC"].idxmax()]
        need = max(MIN_GAIN, base_row["ROC-AUC_std"], best["ROC-AUC_std"])
        gain = best["ROC-AUC"] - base_row["ROC-AUC"]
        adopt = gain > need
        if adopt:
            v = best["value"]
            cfg[key] = int(v) if key in ("L", "latent", "gmm_k") else v
        SELECTION_LOG.append({"model": model, "factor": factor, "base": str(BASE[key]),
                              "base_AUC": base_row["ROC-AUC"], "best_candidate": best["value"],
                              "best_AUC": best["ROC-AUC"], "gain": gain, "required_gain": need,
                              "adopted": adopt, "final": str(cfg[key])})
    return cfg


def tune_decision(model, cfg, epochs, seeds):
    """2단계 선택: 고른 점수 설정 위에서 임계값(E1) × 연속 k초 후처리(E4)를 함께 탐색해 F1(seed 평균) 최대 조합 선택."""
    rows = []
    for thr in ["p95", "p99", "p99.5", "p99.9", "mean3sd"]:
        for k in [1, 3, 5, 10]:
            m = evaluate_seeds(model, {**cfg, "thr": thr, "k": k}, epochs, seeds)
            rows.append({"model": model, "thr": thr, "k": k, **m})
    grid = pd.DataFrame(rows)
    ok = grid[grid.FAR <= MAX_FAR]
    best = ok.loc[ok["F1"].idxmax()]
    return {**cfg, "thr": best["thr"], "k": int(best["k"])}, grid


def final_eval(res):
    rows, cfgs, grids = [], {}, []
    for model in ["GMM", "LSTM-AE"]:
        seeds = [0] if model == "GMM" else ARGS.seeds
        ep = None if model == "GMM" else ARGS.final_epochs
        best, grid = tune_decision(model, pick_score_config(res, model), ep, seeds)
        cfgs[model] = best
        grids.append(grid)
        for stage, cfg in [("개선 전 (2단계 기준)", BASE), ("개선 후 (최종)", best)]:
            rs = pd.DataFrame([evaluate(model, cfg, ep, sd, by_group=True) for sd in seeds])
            row = {"model": model, "stage": stage, "seeds": len(seeds)}
            for c in rs.columns:
                row[c] = rs[c].mean()
                row[c + "_std"] = rs[c].std(ddof=0) if len(seeds) > 1 else 0.0
            rows.append(row)
    pd.concat(grids).to_csv(f"{ARGS.out}/decision_grid.csv", index=False, encoding="utf-8-sig")
    sel = pd.DataFrame(SELECTION_LOG)
    sel.to_csv(f"{ARGS.out}/selection.csv", index=False, encoding="utf-8-sig")
    print("\n[점수 설정 선정 근거]  (gain > required_gain 일 때만 변경)")
    print(sel.round(4).to_string(index=False))
    return pd.DataFrame(rows), cfgs


# ──────────────────────────────────────────────
# 그래프
# ──────────────────────────────────────────────
COL = {"GMM": "#2a78d6", "LSTM-AE": "#eb6834"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#ecebe7"


def style(ax):
    ax.grid(axis="y", color=GRID, lw=0.8)
    for sp in ["top", "right"]:
        ax.spines[sp].set_visible(False)


def plot_e1_e4(res, path):
    """E1·E4: 설정에 따른 FAR·MAR 변화 (모델별 한 칸씩)."""
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
    for row, (exp, factor, label) in enumerate([("E1", "thr", "임계값"), ("E4", "k", "연속 초과 k (초)")]):
        for col, model in enumerate(["GMM", "LSTM-AE"]):
            ax = axes[row, col]
            sub = res[(res.exp == exp) & (res.model == model)]
            x = np.arange(len(sub))
            ax.plot(x, sub["FAR"], marker="o", lw=2, color=COL[model], label="FAR (오경보율)")
            ax.plot(x, sub["MAR"], marker="s", lw=2, ls="--", color=INK2, label="MAR (미탐율)")
            ax.plot(x, sub["F1"], marker="^", lw=1.5, ls=":", color=INK, label="F1")
            ax.set_xticks(x, [THR_KO.get(v, v) for v in sub["value"]])
            ax.set_ylim(0, 1)
            ax.set_title(f"{MODEL_KO[model]} · {exp} {label}", loc="left", fontsize=11, color=INK)
            style(ax)
    h, l = axes[0, 0].get_legend_handles_labels()       # 범례는 그림 위쪽에 한 번만 (선과 겹치지 않게)
    fig.legend(h, l, frameon=False, fontsize=9, ncol=3, loc="upper center")
    plt.tight_layout(rect=(0, 0, 1, 0.95))
    plt.savefig(path, dpi=130)
    plt.close()


def plot_auc_factors(res, path):
    """E2·E3·E5: 점수 실험의 ROC-AUC 비교."""
    panels = [("E2", None, "sensors", "E2 센서 선택"),
              ("E3", "LSTM-AE", "L", "E3 윈도우 길이 (LSTM 오토인코더)"), ("E5", None, None, "E5 모델 크기")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True)
    for ax, (exp, model, factor, title) in zip(axes, panels):
        sub = res[res.exp == exp]
        if model:
            sub = sub[sub.model == model]
        labels = [f"{r.value}" if exp != "E5" and exp != "E2" else
                  (f"{MODEL_SHORT[r.model]} {SENSOR_SET_KO[r.value]}" if exp == "E2" else f"{'성분' if r.factor == 'gmm_k' else ('공분산' if r.factor == 'gmm_cov' else '잠재')} {r.value}")
                  for r in sub.itertuples()]
        colors = [COL[m] for m in sub.model]
        err = sub["ROC-AUC_std"] if "ROC-AUC_std" in sub else None
        ax.bar(range(len(sub)), sub["ROC-AUC"], color=colors, width=0.7, yerr=err, capsize=3,
               error_kw=dict(ecolor=INK2, lw=1))           # LSTM 오토인코더: seed 표준편차 막대
        for i, (v, far) in enumerate(zip(sub["ROC-AUC"], sub["FAR"])):
            e = float(err.iloc[i]) if err is not None else 0.0
            ax.text(i, v + e + 0.004, f"{v:.3f}", ha="center", fontsize=8, color=INK2)
            if far > MAX_FAR:   # 판정이 무너져 최종 선택에서 제외된 설정 표시
                ax.text(i, 0.61, f"FAR {far:.2f}\n제외", ha="center", fontsize=8, color="white")
        ax.set_xticks(range(len(sub)), labels, rotation=35, ha="right", fontsize=8.5)
        ax.set_ylim(0.6, 0.86)
        ax.set_title(title, loc="left", fontsize=11, color=INK)
        style(ax)
    axes[0].set_ylabel("ROC-AUC", color=INK2)
    from matplotlib.patches import Patch
    axes[-1].legend(handles=[Patch(color=COL[m], label=MODEL_KO[m]) for m in COL], frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def plot_before_after(fin, path):
    mets = ["F1", "FAR", "MAR", "ROC-AUC"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, model in zip(axes, ["GMM", "LSTM-AE"]):
        sub = fin[fin.model == model].set_index("stage")
        x = np.arange(len(mets))
        for j, (stage, alpha) in enumerate([("개선 전 (2단계 기준)", 0.35), ("개선 후 (최종)", 1.0)]):
            vals = [sub.loc[stage, m] for m in mets]
            errs = [sub.loc[stage, m + "_std"] for m in mets]
            ax.bar(x + (j - 0.5) * 0.36, vals, width=0.34, color=COL[model], alpha=alpha,
                   yerr=errs if max(errs) > 0 else None, capsize=3, label=stage)
            for xi, v, e in zip(x, vals, errs):
                ax.text(xi + (j - 0.5) * 0.36, v + e + 0.02, f"{v:.2f}", ha="center", fontsize=8, color=INK2)
        ax.set_xticks(x, ["F1 ↑", "FAR ↓", "MAR ↓", "ROC-AUC ↑"])
        ax.set_ylim(0, 1.05)
        ax.set_title(MODEL_KO[model], loc="left", fontsize=11, color=INK)
        ax.legend(frameon=False, fontsize=9, loc="upper right")
        style(ax)
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--out", default="stage3_out")
    ap.add_argument("--ae-epochs", type=int, default=60, help="E1~E5 실험용 LSTM 오토인코더 에포크 (모든 비교에 동일)")
    ap.add_argument("--final-epochs", type=int, default=150, help="최종 비교용 LSTM 오토인코더 에포크")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2], help="최종 비교용 LSTM 오토인코더 seed")
    ap.add_argument("--ablation-seeds", type=int, nargs="+", default=[0, 1, 2], help="E1~E5 실험용 LSTM 오토인코더 seed")
    ap.add_argument("--only-experiments", action="store_true")
    ARGS = ap.parse_args()
    os.makedirs(ARGS.out, exist_ok=True)
    set_korean_font()
    try:
        import torch
        torch.set_num_threads(max(1, os.cpu_count() or 1))
    except ImportError:
        pass

    print("=== E1~E5 성능 개선 실험 ===", flush=True)
    res = run_experiments()
    res.to_csv(f"{ARGS.out}/ablation.csv", index=False, encoding="utf-8-sig")
    plot_e1_e4(res, f"{ARGS.out}/e1_e4_threshold_postproc.png")
    plot_auc_factors(res, f"{ARGS.out}/e2_e3_e5_auc.png")
    if ARGS.only_experiments:
        return

    print("\n=== 최종 설정 (개선 전 vs 후) ===", flush=True)
    fin, cfgs = final_eval(res)
    fin.to_csv(f"{ARGS.out}/final.csv", index=False, encoding="utf-8-sig")
    with open(f"{ARGS.out}/best_config.json", "w", encoding="utf-8") as f:
        json.dump(cfgs, f, ensure_ascii=False, indent=2)
    pd.set_option("display.width", 220)
    print(json.dumps(cfgs, ensure_ascii=False))
    print(fin[["model", "stage", "seeds", "F1", "FAR", "MAR", "ROC-AUC", "F1_std", "ROC-AUC_std"]].round(3).to_string(index=False))
    plot_before_after(fin, f"{ARGS.out}/before_after.png")
    print(f"\n결과가 '{ARGS.out}' 폴더에 저장되었습니다.")


if __name__ == "__main__":
    main()
