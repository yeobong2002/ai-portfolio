"""Project 1: 전국 산업단지 입주업체 수 예측 (회귀)

실행:  python src/project1_pipeline.py
원칙:  - 데이터 분할 6:2:2 (학습/검증/테스트), 테스트는 마지막에 1회만 평가
       - 하이퍼파라미터·모델·스케일러 선택은 검증 점수만 사용
       - 스케일러는 학습 데이터로만 fit (데이터 누수 방지)
"""
from pathlib import Path
import itertools
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.preprocessing import MinMaxScaler, StandardScaler, RobustScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data/raw/한국산업단지공단_전국산업단지현황통계_일반_20251231.csv"
OUT = ROOT / "results"
SEED = 42
NUM = ["지정면적(천제곱미터)", "산업시설구역_분양률(퍼센트)"]
CAT = ["시도", "조성상태"]
TARGET = "입주업체(개)"


def load():
    df = pd.read_csv(CSV, encoding="utf-8-sig")
    df.columns = df.columns.str.strip()          # 컬럼명 뒤 공백 제거
    for c in df.columns:
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(str).str.strip()
    for c in NUM + [TARGET]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


def metrics(y, p):
    rmse = float(np.sqrt(mean_squared_error(y, p)))
    return dict(MAE=mean_absolute_error(y, p), RMSE=rmse, R2=r2_score(y, p))


def main():
    df = load()
    y = df[TARGET]
    X_all = pd.concat([df[NUM], pd.get_dummies(df[CAT]).astype(int)], axis=1)
    onehot = [c for c in X_all.columns if c not in NUM]

    # 6:2:2 분할 (shuffle=True: 원본이 지역순 정렬이라 섞어야 함)
    tr_i, te_i = train_test_split(df.index, test_size=0.2, random_state=SEED)
    tr_i, va_i = train_test_split(tr_i, test_size=0.25, random_state=SEED)
    print(f"학습 {len(tr_i)} / 검증 {len(va_i)} / 테스트 {len(te_i)}")

    # 기준선: 학습 평균으로 예측
    base = metrics(y[va_i], np.full(len(va_i), y[tr_i].mean()))
    print("기준선(평균 예측) 검증:", {k: round(v, 2) for k, v in base.items()})

    scalers = {"None": None, "MinMax": MinMaxScaler, "Standard": StandardScaler, "Robust": RobustScaler}

    def make(Xtr, Xva, name):
        """학습 데이터로만 fit, 연속형 컬럼에만 적용"""
        Xtr, Xva = Xtr.copy(), Xva.copy()
        if scalers[name] is not None:
            s = scalers[name]().fit(Xtr[NUM])
            Xtr[NUM], Xva[NUM] = s.transform(Xtr[NUM]), s.transform(Xva[NUM])
        return Xtr, Xva

    # 하이퍼파라미터 탐색 (검증 RMSE 기준)
    rows = []
    for d, leaf in itertools.product([2, 3, 4, 5, 6, 8, 10, None], [1, 3, 5, 10, 20]):
        m = DecisionTreeRegressor(max_depth=d, min_samples_leaf=leaf, random_state=SEED)
        m.fit(X_all.loc[tr_i], y[tr_i])
        rows.append(("의사결정나무", "None", dict(max_depth=d, min_samples_leaf=leaf),
                     metrics(y[va_i], m.predict(X_all.loc[va_i]))["RMSE"]))
    for k, w, sc in itertools.product([1, 3, 5, 7, 9, 11, 15], ["uniform", "distance"], list(scalers)):
        Xtr, Xva = make(X_all.loc[tr_i], X_all.loc[va_i], sc)
        m = KNeighborsRegressor(n_neighbors=k, weights=w).fit(Xtr, y[tr_i])
        rows.append(("KNN", sc, dict(K=k, weights=w), metrics(y[va_i], m.predict(Xva))["RMSE"]))

    res = pd.DataFrame(rows, columns=["model", "scaler", "params", "val_RMSE"])
    res.sort_values("val_RMSE").to_csv(OUT / "tuning_validation.csv", index=False, encoding="utf-8-sig")
    best = {m: res[res.model == m].sort_values("val_RMSE").iloc[0] for m in res.model.unique()}
    for m, r in best.items():
        print(f"[{m}] 검증 최적: {r.params} scaler={r.scaler} val_RMSE={r.val_RMSE:.2f}")

    final = res.sort_values("val_RMSE").iloc[0]            # 검증 점수로만 최종 모델 결정
    print("\n최종 선택(검증 기준):", final.model, final.params, final.scaler)

    # 최종 학습: 학습+검증 데이터, 테스트는 1회만 평가
    tv_i = tr_i.union(va_i)
    if final.model == "KNN":
        Xtv, Xte = make(X_all.loc[tv_i], X_all.loc[te_i], final.scaler)
        p = final.params
        model = KNeighborsRegressor(n_neighbors=p["K"], weights=p["weights"]).fit(Xtv, y[tv_i])
    else:
        Xtv, Xte = X_all.loc[tv_i], X_all.loc[te_i]
        model = DecisionTreeRegressor(random_state=SEED, **final.params).fit(Xtv, y[tv_i])
    test = metrics(y[te_i], model.predict(Xte))
    print("테스트(1회):", {k: round(v, 2) for k, v in test.items()})
    pd.DataFrame([test]).to_csv(OUT / "final_test_metrics.csv", index=False)


if __name__ == "__main__":
    main()
