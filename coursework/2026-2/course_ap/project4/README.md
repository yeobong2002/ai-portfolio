# 프로젝트4 — TEP 화학공정 결함의 비지도 시계열 이상탐지

충북대학교 대학원 산업인공지능학과 · 어프렌티스 프로젝트 4 · 여인봉 (2026254010)

정상 운전 데이터만으로 학습한 Transformer 오토인코더로 Tennessee Eastman Process(TEP)의 21종 공정 결함을 탐지한다.

## 폴더 구조

```
TEP_Project4_final/
├── README.md                  이 파일
├── requirements.txt           필요 패키지
├── tep_exp.py                 3·4단계 공통 코드 (데이터 로드, Transformer-AE, 주파수 마스킹, 학습, 평가)
├── 01_EDA.ipynb               1단계: 데이터 구조·통계·상관·주파수 특성·결함 영향 분석
├── 02_Models.ipynb            2단계: PCA / LSTM-AE / Transformer-AE 구현 및 비교
├── 03_Improvement.ipynb       3단계: 성능 개선 실험 E1~E5 (데이터, 윈도, 변수, 주파수 마스킹)
├── 04_Evaluation.ipynb        4단계: 최종 성능 평가, 결함별 분석, 원인 변수 추정, 한계·활용
├── data/
│   ├── tep_sim_normal.npz     시뮬레이터로 생성한 정상 run 33개 (학습 30, 검증 3, 각 500×52)
│   └── tep/                   Braatz 원본 데이터 (첫 실행 때 GitHub에서 자동 다운로드)
├── sim/                       정상 데이터 생성용 TEP 시뮬레이터 (수정한 Fortran 코드 + gen.py + README)
└── results/                   실행 결과가 모두 담긴 HTML 4개 + 3단계 요약표(csv)
```

모든 노트북에는 실행 결과가 저장되어 있다. 다시 실행하지 않아도 그대로 열어서 볼 수 있다.

## 실행 방법

```bash
conda activate grad-school
pip install -r requirements.txt
jupyter notebook          # 01 → 02 → 03 → 04 순서로 실행
```

- 노트북은 반드시 이 폴더를 작업 폴더로 두고 실행한다. 경로가 모두 상대경로(`data/...`, `tep_exp.py`)다.
- `data/tep/`가 없으면 01·02 노트북과 `tep_exp.load_all()`이 자동으로 내려받는다(인터넷 필요).
- GPU가 있으면 자동으로 사용한다.

| 노트북 | CPU 실행 시간(참고) | 비고 |
|---|---|---|
| 01_EDA | 1분 이내 | |
| 02_Models | 약 1분 | 시드 3개 |
| 03_Improvement | 약 90분 | 설정 11개 × 시드 3개. GPU에서는 크게 단축 |
| 04_Evaluation | 약 25분 | 최종 모델 재학습 포함 |

결과 수치는 CPU(PyTorch 2.15) 기준이다. GPU나 다른 버전에서는 소수점 셋째 자리 수준에서 달라질 수 있다.

## 단계별 핵심 결과

| 단계 | 내용 | 핵심 결과 |
|---|---|---|
| 1. 데이터·문제 정의 | TEP 52변수, 3분 샘플링, 정상만 학습하는 비지도 이상탐지 | 계단형 분석변수 19개, 제어 루프 쌍 \|r\|≈1, 채널별 스펙트럼 엔트로피 0.28~0.99 |
| 2. 모델 구현 | PCA, LSTM-AE, Transformer-AE | Transformer-AE의 분리 능력이 가장 좋음(PR-AUC 0.984). 그러나 오경보율 29% |
| 3. 성능 개선 | 독립 검증 run, 윈도 60, 변수 33개, 주파수 마스킹 | 오경보율 26% → 0.1%, FAR 5% 기준 탐지율 0.78 → 0.85. 적응형 마스킹은 유의한 효과 없음 |
| 4. 평가·분석 | 지표 7종, 결함별 분석, 원인 변수 추정 | 최종 모델: 오경보율 0.1%, 탐지율 0.820, F1 0.901 (PCA 탐지율 0.704). 탐지 지연은 증가 |

### 최종 모델 설정
Transformer 오토인코더(인코더 2층, d_model 64, 시점별 병목 16차원, 디코더 1층, 파라미터 약 11만 개)
- 입력: 윈도 60샘플(3시간) × 변수 33개 (XMEAS1–22 + XMV1–11)
- 학습: 정상 run 5개 (Braatz d00 + 시뮬레이션 4개). 잡음 제거 학습 + 약한 증강, AdamW, 조기 종료
- 임계값: 독립 정상 검증 run 3개의 이상 점수(5샘플 이동평균) 99% 분위수

## 데이터 출처
- Braatz TEP 데이터: Russell, Chiang & Braatz 공개 데이터, GitHub 미러 `camaramm/tennessee-eastman-profBraatz`
- 추가 정상 데이터: 같은 저장소의 폐루프 시뮬레이터(`temain_mod.f`, `teprob.f`)를 컴파일해 시드만 바꿔 생성. 시드 4243534565로 `d00.dat` 재현을 확인함. 자세한 내용은 `sim/README.md` 참고
- 시뮬레이터를 다시 돌릴 때만 gfortran이 필요하다(Windows는 WSL 권장). 노트북 실행에는 필요 없다.

## 발표 자료
https://claude.ai/artifact/EL8GxKR6aBP6GgUvwsEKPw (14장, 슬라이드 화면의 내보내기에서 PowerPoint·PDF로 저장 가능)
