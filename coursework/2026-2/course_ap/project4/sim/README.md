# TEP 정상 데이터 추가 생성 (Braatz 폐루프 시뮬레이터)

`temain_mod.f`, `teprob.f`는 Braatz 공개 저장소(camaramm/tennessee-eastman-profBraatz)의 원본 코드에서 다음 세 부분만 바꾼 것입니다.

1. `teprob.f`: 고정 난수 시드 `G=4651207995.D0` 대신 `seed.txt` 파일에서 시드를 읽음
2. `temain_mod.f`: `fault.txt`에서 `결함번호 시뮬레이션초`를 읽음. 결함번호 0이면 정상 운전, 1~20이면 8시간 시점부터 해당 결함 발생
3. 출력 파일 경로를 현재 폴더로 바꾸고, 이미 있는 파일은 덮어쓰도록 함(`STATUS='replace'`)

## 재현 검증
`seed.txt`에 `4243534565.D0`(Braatz 코드 주석의 d00_tr 시드), `fault.txt`에 `0 90000`을 넣고 실행하면 `d00.dat`(500×52)이 출력 반올림 오차(≤0.1) 안에서 그대로 재현됩니다.

## 실행 방법
Windows에서는 WSL(Ubuntu)을 쓰는 것이 가장 간단합니다.

```bash
sudo apt install gfortran
gfortran -std=legacy -O2 -w -o tesim temain_mod.f teprob.f
python gen.py          # ../data/tep_sim_normal.npz 생성 (정상 run 33개, 약 15초)
                       # 마지막 비교 출력은 ../data/tep/d00.dat 가 있어야 함 (노트북을 한 번 실행하면 자동으로 받아짐)
```

- `gen.py`의 `run(seed, n, fault)`로 다른 시드, 다른 길이, 결함 run도 만들 수 있습니다.
- 3단계 실험에 쓴 데이터: 시드 생성기 `numpy.random.default_rng(2026)`로 뽑은 33개 시드 (학습 30 + 검증 3). 시드 목록은 npz 안의 `seeds`에 저장되어 있습니다.
- 출력 컬럼 순서: XMEAS1–41, XMV1–11 (Braatz `.dat` 파일과 동일)
