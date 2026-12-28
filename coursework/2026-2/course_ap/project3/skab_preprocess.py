"""
SKAB 전처리 모듈
- 2단계 모델(가우시안 혼합 모델, LSTM 오토인코더)이 공통으로 불러 쓰는 전처리 함수 모음
- 단독 실행 시 34개 파일 전처리 결과 요약을 출력하고 점검(sanity check)을 수행

사용 예)
    from skab_preprocess import prepare_all, make_windows
    data = prepare_all("SKAB/data")          # 파일별 dict 34개
    d = data[0]
    d["X_train"].shape, d["X_test"].shape     # 시점 단위 입력 (가우시안 혼합 모델용)
    W, end_idx = make_windows(d["X_all"], d["segment"], L=60, start=0, stop=d["n_train"])  # LSTM 오토인코더 학습용

단독 실행 (데이터가 없으면 GitHub에서 자동 다운로드):
    python skab_preprocess.py --data SKAB/data
데이터만 다운로드:
    python skab_preprocess.py --download-only
"""
import argparse
import glob
import os
import shutil
import subprocess
import tempfile
import urllib.request
import zipfile

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

# ──────────────────────────────────────────────
# 설정값 (데이터 분석 결과로 정한 값)
# ──────────────────────────────────────────────
SENSORS = ["Accelerometer1RMS", "Accelerometer2RMS", "Current", "Pressure",
           "Temperature", "Thermocouple", "Voltage", "Volume Flow RateRMS"]
GROUPS = ["valve1", "valve2", "other"]   # anomaly-free는 정답 라벨이 없어 제외
TRAIN_LEN = 400                          # 기본 학습 구간: 파일별 앞 400행 (EDA 발견 2)
TRAIN_LEN_EXCEPT = {"other/2.csv": 104}  # 104행에서 247초 공백 후 바로 이상 시작
GAP_SEC = 10                             # 이 값(초)보다 긴 기록 공백은 구간을 나눔

SKAB_ZIP_URL = "https://github.com/waico/SKAB/archive/refs/heads/master.zip"
SKAB_GIT_URL = "https://github.com/waico/SKAB.git"
N_CSV_EXPECTED = 35                      # anomaly-free 1 + valve1 16 + valve2 4 + other 14


# ──────────────────────────────────────────────
# 데이터 다운로드
# ──────────────────────────────────────────────
def _count_csv(data_dir):
    return len(glob.glob(os.path.join(data_dir, "*", "*.csv")))


def download_skab(data_dir="SKAB/data", url=SKAB_ZIP_URL, force=False):
    """
    SKAB 데이터(data 폴더)를 GitHub에서 내려받아 data_dir에 저장한다.
      1) 이미 CSV 35개가 있으면 건너뜀 (force=True면 다시 받음)
      2) GitHub zip 파일을 받아 data/ 폴더만 압축 해제  ← git 설치가 필요 없음
      3) zip 다운로드가 실패하면 git clone으로 재시도
    반환: data_dir 경로
    """
    if not force and os.path.isdir(data_dir) and _count_csv(data_dir) >= N_CSV_EXPECTED:
        print(f"[다운로드] 이미 데이터가 있습니다: {data_dir} (CSV {_count_csv(data_dir)}개)")
        return data_dir

    os.makedirs(data_dir, exist_ok=True)
    try:
        _download_zip(url, data_dir)
    except Exception as e:
        print(f"[다운로드] zip 다운로드 실패 ({e}) → git clone으로 재시도")
        _download_git(data_dir)

    n = _count_csv(data_dir)
    if n < N_CSV_EXPECTED:
        raise RuntimeError(f"CSV가 {n}개만 있습니다(기대값 {N_CSV_EXPECTED}개). "
                           f"수동으로 {SKAB_ZIP_URL} 을 받아 data 폴더를 {data_dir} 에 풀어 주세요.")
    print(f"[다운로드] 완료: {data_dir} (CSV {n}개)")
    return data_dir


def _download_zip(url, data_dir):
    """zip을 임시 파일로 받은 뒤, 'SKAB-master/data/...' 항목만 data_dir 아래로 풀어 놓는다."""
    print(f"[다운로드] {url}")
    with tempfile.TemporaryDirectory() as tmp:
        zip_path = os.path.join(tmp, "skab.zip")
        urllib.request.urlretrieve(url, zip_path)
        with zipfile.ZipFile(zip_path) as zf:
            for member in zf.namelist():
                parts = member.split("/")             # 예: ['SKAB-master', 'data', 'valve1', '0.csv']
                if len(parts) < 4 or parts[1] != "data" or not member.endswith(".csv"):
                    continue                          # data 폴더의 CSV만 추출
                target = os.path.join(data_dir, *parts[2:])
                os.makedirs(os.path.dirname(target), exist_ok=True)
                with zf.open(member) as src, open(target, "wb") as dst:
                    shutil.copyfileobj(src, dst)


def _download_git(data_dir):
    """git이 설치되어 있으면 저장소를 임시로 clone한 뒤 data 폴더만 복사한다."""
    if shutil.which("git") is None:
        raise RuntimeError("git이 설치되어 있지 않습니다.")
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "--depth", "1", SKAB_GIT_URL, os.path.join(tmp, "SKAB")], check=True)
        shutil.copytree(os.path.join(tmp, "SKAB", "data"), data_dir, dirs_exist_ok=True)


def list_files(data_dir):
    """이상이 포함된 CSV 34개의 경로를 폴더 → 파일 번호 순으로 반환."""
    files = []
    for g in GROUPS:
        paths = glob.glob(os.path.join(data_dir, g, "*.csv"))
        paths.sort(key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))  # 0,1,2,...,10 숫자 순
        files += paths
    return files


def file_key(path):
    """경로를 'other/2.csv' 형태의 이름으로 변환 (Windows 경로 \\ 도 처리)."""
    parts = path.replace("\\", "/").split("/")
    return f"{parts[-2]}/{parts[-1]}"


def load_file(path):
    """CSV 하나를 읽어 DataFrame으로 반환. 구분자는 세미콜론(;)."""
    df = pd.read_csv(path, sep=";", parse_dates=["datetime"])
    df = df.sort_values("datetime").reset_index(drop=True)
    return df


def make_segments(datetimes, gap_sec=GAP_SEC):
    """
    기록 공백이 gap_sec초보다 긴 곳에서 구간 번호를 1씩 올린다.
    예) 간격 [1,1,76,1] → 구간 [0,0,0,1,1]
    윈도우를 같은 구간 안에서만 자르면 '공백을 건너뛴 가짜 급변'을 피할 수 있다.
    """
    gap = datetimes.diff().dt.total_seconds().fillna(1)
    return (gap > gap_sec).cumsum().to_numpy()


def preprocess_file(path, sensors=SENSORS):
    """
    파일 하나를 전처리해 dict로 반환.
      X_all   : 정규화된 전체 센서 값 (행 수 × 센서 수)
      X_train : 학습 구간 (앞 n_train행)
      X_test  : 테스트 구간 (나머지)
      y_train, y_test : anomaly 라벨
      segment : 행별 구간 번호 (긴 공백 기준)
    """
    key = file_key(path)
    df = load_file(path)
    n_train = TRAIN_LEN_EXCEPT.get(key, TRAIN_LEN)

    X = df[sensors].to_numpy(dtype=float)
    y = df["anomaly"].to_numpy(dtype=int)

    # 파일별 정규화: 학습 구간의 평균·표준편차만 사용 (데이터 누수 방지)
    scaler = StandardScaler().fit(X[:n_train])
    X_all = scaler.transform(X)

    return {
        "file": key,
        "group": key.split("/")[0],
        "datetime": df["datetime"].to_numpy(),
        "n_train": n_train,
        "X_all": X_all,
        "X_train": X_all[:n_train],
        "X_test": X_all[n_train:],
        "y_train": y[:n_train],
        "y_test": y[n_train:],
        "segment": make_segments(df["datetime"]),
        "scaler": scaler,
        "sensors": list(sensors),
    }


def prepare_all(data_dir="SKAB/data", sensors=SENSORS, download=True):
    """34개 파일을 모두 전처리해 리스트로 반환. 데이터가 없으면 먼저 다운로드."""
    if download:
        download_skab(data_dir)
    return [preprocess_file(p, sensors) for p in list_files(data_dir)]


def make_windows(X_all, segment, L=60, start=0, stop=None):
    """
    LSTM 오토인코더용 슬라이딩 윈도우 생성.
      - 윈도우의 '마지막 행'이 [start, stop) 범위에 있는 것만 만든다.
      - 윈도우 L행이 모두 같은 구간(segment)에 있어야 한다.
    반환:
      W       : (윈도우 수, L, 센서 수)
      end_idx : 각 윈도우의 마지막 행 번호 → 이 시점의 이상 점수로 사용
    테스트 윈도우는 start=n_train으로 두면, 앞쪽 학습 구간 값도 '문맥'으로 활용된다.
    """
    stop = len(X_all) if stop is None else stop
    W, end_idx = [], []
    for t in range(max(start, L - 1), stop):
        s = t - L + 1
        if segment[s] == segment[t]:          # 같은 구간 안에서만
            W.append(X_all[s:t + 1])
            end_idx.append(t)
    if not W:
        return np.empty((0, L, X_all.shape[1])), np.array([], dtype=int)
    return np.stack(W), np.array(end_idx)


def summary(data, L=60):
    """파일별 전처리 결과 요약표."""
    rows = []
    for d in data:
        _, tr_end = make_windows(d["X_all"], d["segment"], L, 0, d["n_train"])
        _, te_end = make_windows(d["X_all"], d["segment"], L, d["n_train"])
        rows.append({
            "file": d["file"],
            "n_train": d["n_train"],
            "n_test": len(d["y_test"]),
            "train_anomaly": int(d["y_train"].sum()),
            "test_anomaly_ratio": round(d["y_test"].mean(), 3),
            "segments": int(d["segment"].max()) + 1,
            "train_windows": len(tr_end),
            "test_windows": len(te_end),
            "test_no_window": len(d["y_test"]) - len(te_end),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--window", type=int, default=60)
    ap.add_argument("--out", default="preprocess_summary.csv")
    ap.add_argument("--download-only", action="store_true", help="데이터만 내려받고 종료")
    ap.add_argument("--force-download", action="store_true", help="이미 있어도 다시 내려받기")
    args = ap.parse_args()

    download_skab(args.data, force=args.force_download)
    if args.download_only:
        return

    data = prepare_all(args.data, download=False)
    s = summary(data, args.window)
    pd.set_option("display.width", 200)
    print(s.to_string(index=False))
    s.to_csv(args.out, index=False, encoding="utf-8-sig")

    # ── 점검(sanity check) ──
    print("\n[점검]")
    print("파일 수:", len(data))
    print("학습 구간에 이상이 섞인 파일:", int((s["train_anomaly"] > 0).sum()), "개")
    tr = np.vstack([d["X_train"] for d in data])
    print("학습 구간 정규화 후 평균(≈0):", np.round(tr.mean(0), 3))
    print("학습 구간 정규화 후 표준편차(≈1):", np.round(tr.std(0), 3))
    print("학습 행 합계:", int(s["n_train"].sum()), "/ 테스트 행 합계:", int(s["n_test"].sum()))
    print(f"윈도우(L={args.window}) 학습 {int(s['train_windows'].sum())}개 / "
          f"테스트 {int(s['test_windows'].sum())}개, 윈도우 없는 테스트 시점 {int(s['test_no_window'].sum())}개")
    print("긴 공백(>10초)으로 구간이 나뉜 파일:", ", ".join(s.loc[s["segments"] > 1, "file"]))


if __name__ == "__main__":
    main()
