# 유압 설비 밸브 이상탐지 실험 (제조AI실제 기말 프로젝트)

주파수 영역 자기지도학습 기반 유압 설비 밸브 이상탐지 — 발표자료의 실험을 PC에서 재현하는 코드입니다.

## 폴더 구성

```
hyd_project/
├─ common.py            # 공통: 센서 정의, 전처리, 모델(M1/M2/M3), 운영 규칙 평가
├─ 01_prepare_data.py   # 원본 txt → data/hyd.npz, 사이클 역할 분할 → data/split.csv
├─ 02_train.py          # 입력 8 × 방법 3 × 시드 3 = 72회 학습 → results/scores.npz
├─ 03_evaluate.py       # 운영안 12개, 2단계 선정, 시험 평가 → results/summary.txt
├─ requirements.txt
└─ data/raw/            # ← UCI 원본 txt 파일을 여기에 넣기
```

## 1. 데이터 준비

1. UCI 페이지에서 zip을 받습니다.
   https://archive.ics.uci.edu/dataset/447/condition+monitoring+of+hydraulic+systems
2. 압축을 풀어 `PS1.txt ~ PS6.txt, EPS1.txt, FS1.txt, FS2.txt, TS1.txt ~ TS4.txt, VS1.txt, CE.txt, CP.txt, SE.txt, profile.txt`
   (총 18개)를 `data/raw/` 폴더에 넣습니다.

## 2. 환경 설치 (Windows, PowerShell)

```powershell
cd hyd_project
python -m venv .venv
.\.venv\Scripts\activate
pip install numpy pandas scikit-learn
pip install torch --index-url https://download.pytorch.org/whl/cpu
```

- CPU 버전 torch를 권장합니다. 이 실험은 모델이 작아서 CPU로도 충분히 빠릅니다.
- 이미 쓰고 있는 가상환경(torch 설치됨)이 있으면 그대로 써도 됩니다.

## 3. 실행 순서

```powershell
python 01_prepare_data.py          # 약 1~3분 (txt 읽기)
python 02_train.py                 # 약 10~20분 (CPU), 72회 학습
python 03_evaluate.py              # 약 1분
```

- 빠르게 동작만 확인하려면: `python 02_train.py --quick` (선정 입력 1개만, 9회 학습, 약 2분) → `python 03_evaluate.py`
- GPU로 돌리려면: `python 02_train.py --device cuda` (결과가 CPU와 소수점 아래에서 조금 다를 수 있음)

`01_prepare_data.py` 실행 끝에 분할 표가 **학습 159 / 보정 60 / 검증 630 / 시험 600** 으로 나오면 발표자료와 같은 분할입니다.

## 4. 결과 확인

`results/summary.txt` 에 발표자료와 비교할 수치가 정리됩니다. 발표자료(클라우드 CPU 실행) 값은 다음과 같습니다.

| 항목 | 발표자료 값 |
|---|---|
| 선정 구성 | 10Hz_w10s_S14 · M3 · q0.95_ema3_single |
| 검증 AUROC / FPR | 0.9601 / 3.33% |
| 검증 탐지율 90·80·73% | 52.78% / 75.74% / 98.15% |
| 시험 AUROC | 0.8564 ± 0.0730 |
| 시험 FPR | 17.78% ± 2.55% |
| 시험 탐지율 90·80·73% | 52.59% / 73.89% / 99.07% |
| 방법 비교 (시험 AUROC) | M1 0.8554 · M2 0.8566 · M3 0.8564 |

- PC의 CPU 종류, torch 버전, 스레드 수에 따라 학습 결과가 소수점 아래에서 달라질 수 있습니다.
  특히 M3는 시드에 따라 변동이 커서 선정 구성이나 시험 수치가 조금 다르게 나올 수 있습니다.
- 결과를 공유할 때는 `results/summary.txt` 내용과 `results/run_info.json`(torch 버전, 소요 시간)을 함께 보내 주세요.

## 5. 설정 바꾸기

`common.py` 상단에서 바꿀 수 있습니다.

| 변수 | 의미 | 기본값 |
|---|---|---|
| EPOCHS | 학습 반복 횟수 | 30 |
| MASK_RATIO | 평균 가리는 비율 | 0.3 |
| LAMBDA | "가려도 같은 특징" 손실의 비중 | 0.5 |
| SEEDS | 반복 실험 시드 | [0, 1, 2] |
