"""
프로젝트3 SKAB 이상탐지 — 1~4단계 통합 실행

  0. 데이터 다운로드 + 전처리 점검   (skab_preprocess.py)
  1. 데이터 분석 (EDA)               (skab_eda.py)
  2. 모델 구현 및 비교               (run_stage2.py)
  3. 성능 개선 및 최적화             (run_stage3.py)
  4. 결과 분석 및 해석               (run_stage4.py)

사용법:
    python run_all.py                      # 전체 실행 → results/ 폴더
    python run_all.py --out results_pc     # 결과 폴더 이름 지정
    python run_all.py --from-stage 3       # 3단계부터 다시 실행 (앞 단계 결과는 그대로 사용)
    python run_all.py --quick              # 동작 확인용 빠른 실행 (에포크·seed 축소, 결과는 보고서용 아님)

모든 화면 출력은 results/run_all.log 에도 저장된다.
필요 패키지: numpy pandas scikit-learn scipy matplotlib seaborn torch
"""
import argparse
import os
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def run(step, cmd, log):
    """하위 스크립트를 실행하고 출력을 화면과 로그 파일에 동시에 남긴다."""
    title = f"\n{'=' * 70}\n[{step}] {' '.join(cmd[1:])}\n{'=' * 70}"
    print(title, flush=True)
    log.write(title + "\n")
    t0 = time.time()
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    proc = subprocess.Popen(cmd, cwd=HERE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                            text=True, encoding="utf-8", errors="replace", env=env)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    proc.wait()
    msg = f"[{step}] {'완료' if proc.returncode == 0 else '실패'} ({time.time() - t0:.0f}초)"
    print(msg, flush=True)
    log.write(msg + "\n")
    if proc.returncode != 0:
        sys.exit(f"{step} 단계에서 오류가 발생해 중단합니다. 위 메시지와 {log.name}을 확인하세요.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="SKAB/data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--from-stage", type=int, default=0, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--quick", action="store_true", help="빠른 동작 확인 (보고서용 결과 아님)")
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    py = sys.executable
    d = ["--data", args.data]
    # 보고서용 기본값 / 빠른 확인용 값
    s2_ep, ab_ep, fin_ep, seeds = (("150", "60", "150", ["0", "1", "2"]) if not args.quick
                                   else ("3", "2", "3", ["0", "1"]))

    steps = [
        (0, "0 전처리", [py, "skab_preprocess.py", *d, "--out", f"{out}/preprocess_summary.csv"]),
        (1, "1 EDA", [py, "skab_eda.py", *d, "--out", f"{out}/eda_out"]),
        (2, "2 모델", [py, "run_stage2.py", *d, "--out", f"{out}/stage2_out", "--epochs", s2_ep]),
        (3, "3 개선", [py, "run_stage3.py", *d, "--out", f"{out}/stage3_out", "--ae-epochs", ab_ep,
                      "--final-epochs", fin_ep, "--seeds", *seeds, "--ablation-seeds", *seeds]),
        (4, "4 분석", [py, "run_stage4.py", *d, "--stage3", f"{out}/stage3_out", "--out", f"{out}/stage4_out",
                      "--final-epochs", fin_ep, "--seeds", *seeds]),
    ]

    # 필요한 패키지가 모두 있는지 먼저 확인 (중간에 멈추지 않도록)
    import importlib.util
    need = {"numpy": "numpy", "pandas": "pandas", "sklearn": "scikit-learn", "scipy": "scipy",
            "matplotlib": "matplotlib", "seaborn": "seaborn", "torch": "torch"}
    missing = [pkg for mod, pkg in need.items() if importlib.util.find_spec(mod) is None]
    if missing:
        sys.exit(f"필요한 패키지가 없습니다: {' '.join(missing)}\n설치: pip install {' '.join(missing)}")

    t0 = time.time()
    with open(f"{out}/run_all.log", "a", encoding="utf-8") as log:
        log.write(f"\n##### run_all 시작 {time.strftime('%Y-%m-%d %H:%M:%S')} "
                  f"(quick={args.quick}, from_stage={args.from_stage}) #####\n")
        try:
            import torch
            info = f"PyTorch {torch.__version__}, GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else '없음 (CPU)'}"
        except ImportError:
            info = "PyTorch 미설치 — LSTM 오토인코더를 실행할 수 없습니다 (pip install torch)"
        print(info); log.write(info + "\n")

        for no, name, cmd in steps:
            if no >= args.from_stage:
                run(name, cmd, log)
        msg = f"\n전체 완료 ({(time.time() - t0) / 60:.1f}분). 결과 폴더: {out}"
        print(msg); log.write(msg + "\n")


if __name__ == "__main__":
    main()
