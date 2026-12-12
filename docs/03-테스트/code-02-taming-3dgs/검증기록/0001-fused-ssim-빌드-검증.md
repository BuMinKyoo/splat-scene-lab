# 0001 Fused SSIM 빌드 검증

- 검증일: 2026-12-12
- 대상: `code-02-taming-3dgs`의 레포 내부 Fused SSIM
- 결과: 재빌드·CUDA 순전파와 역전파·실제 데이터 학습 검증 통과

## 환경과 소스

| 항목 | 실제 값 |
| --- | --- |
| Conda 환경 | `gaussian_splatting` |
| Python | `C:\Users\user\anaconda3\envs\gaussian_splatting\python.exe` |
| PyTorch / CUDA 런타임 | `2.5.1+cu121` / `12.1` |
| CUDA Toolkit | `12.4.99` |
| 빌드 도구 | Visual Studio 2022, MSVC 14.44 |
| GPU / CUDA 아키텍처 | RTX 4060 Laptop / `8.9` |
| 원본 커밋 | `1272e21a282342e89537159e4bad508b19b34157` |
| 빌드 소스 SHA256 | `7f9aa2d533bc29cae1dce07127f11346a8f3475771bbc9d996a6e3d11f8ffb53` |
| 설치 바이너리 SHA256 | `bbaa550e768dae3953f48b99cd3bcea816330907525d0a886718ea5738312335` |

원본 추적 파일 15개의 반입 해시를 검사했다. 변경된 원본 파일은 패키지 데이터 설정을 추가한 `setup.py`와 산출물 제외 규칙을 추가한 `.gitignore`뿐이다. 라이선스와 CUDA·C++·Python 래퍼는 원본과 일치했다.

## 빌드와 설치

일반 PowerShell에서 기존 환경의 Python으로 실행했다.

```powershell
conda activate gaussian_splatting
$repo = 'C:\Users\user\OneDrive\바탕 화면\splat-scene-lab'
python -B "$repo\tools\build\rebuild-fused-ssim.py"
python -B "$repo\tools\checks\check-fused-ssim.py"
```

Visual Studio 최신 버전 자동 선택으로 실패한 첫 시도 이후, VS 2022를 선택한 재시도에서 wheel 빌드와 기존 환경 재설치가 종료 코드 0으로 완료됐다. `--no-build-isolation --no-deps --no-index --force-reinstall --no-cache-dir`를 사용했다. 새 임시 경로에서 빌드했고 종료 후 빌드 폴더가 비어 있음을 확인했다.

설치된 `fused_ssim/_build_info.json`의 `built_from`은 레포 내부 소스를 가리켰다. 현재 소스 해시, 설치된 빌드의 소스 해시와 학습 실행에 기록된 소스 해시가 모두 일치했다.

## CUDA 값·기울기

고정 시드 123의 CUDA float32 입력을 사용했다. PyTorch 기준 연산의 TF32를 비활성화하고, 원본과 같은 11×11·sigma 1.5 가우시안 창과 C1·C2로 계산했다. 값의 허용 오차는 `atol=2e-5, rtol=2e-4`, 기울기는 `atol=2e-6, rtol=2e-4`다.

| 입력 NCHW | padding | 조건 | 값 절대 오차 | 기울기 최대 절대 오차 |
| --- | --- | --- | --- | --- |
| 1×3×32×40 | same | 무작위 두 이미지 | 8.94e-8 | 2.21e-9 |
| 2×3×17×19 | same | 배치·홀수 크기 | 7.45e-8 | 3.84e-9 |
| 1×3×32×40 | valid | 가장자리 제외 | 9.31e-8 | 4.66e-9 |
| 1×3×16×16 | same | 동일 이미지, SSIM=1 | 0 | 2.27e-9 |

재설치 전에 기존 설치본으로 위의 무작위 입력 3개와 값·기울기를 저장했다. 재빌드 후 같은 입력으로 실행한 결과, 3개 모두 SSIM 값과 기울기의 최대 절대 차이가 0이었다. 이 이전 설치본 비교는 로컬 `before.pt`를 `check-fused-ssim.py --reference`로 지정해 실행했다. 일반 검증 명령은 별도 기준 파일 없이 실행할 수 있다.

## 실제 데이터 학습

- 입력: `C:\BMK\splat-data\0007-room01-sift4000`
- 출력: `C:\BMK\splat-data\fused-ssim-repo\code-02-smoke-3-20261212`
- 설정: Sparse Adam, `--iterations 3 --test_iterations 1 3 --save_iterations 3 --eval --disable_viewer --data_device cpu -r 32`
- 등록 카메라 69개: 학습 60개, 평가 9개. 학습 중 train 평가는 그중 5개 시점이다.

```powershell
$scene = 'C:\BMK\splat-data\0007-room01-sift4000'
$run = 'C:\BMK\splat-data\fused-ssim-repo\code-02-smoke-3-mytest'
if (Test-Path -LiteralPath $run) { throw '새 출력 폴더명을 사용하세요' }
Set-Location -LiteralPath "$repo\training\code-02-taming-3dgs"
python -B train.py -s $scene -m $run --optimizer_type sparse_adam --iterations 3 --test_iterations 1 3 --save_iterations 3 --eval --disable_viewer --data_device cpu -r 32
```

학습이 종료 코드 0으로 끝나고 `Training complete.`가 출력됐다.

| 확인 항목 | 결과 |
| --- | --- |
| `losses.csv` | 학습 3행 + train 평가 2행 + test 평가 2행 = 7행 |
| 수치 | 기록된 L1·D-SSIM·Loss·PSNR·위치 LR가 모두 유한함 |
| Loss 구성 | 학습은 `0.8×L1 + 0.2×D-SSIM + depth_loss`, 평가는 `0.8×L1 + 0.2×D-SSIM`과 일치 |
| Loss 허용 오차 | `rel_tol=2e-6, abs_tol=2e-7` |
| `point_cloud/iteration_3/point_cloud.ply` | 20,051개, 4,974,178바이트, 모든 부동소수점 속성이 유한함 |
| `run_info.json` | code-02, Sparse Adam, 가속 렌더러와 Fused SSIM 사용 확인 |
| `fused_ssim_build` | 현재 소스·설치된 빌드의 소스 SHA256 및 바이너리 SHA256 일치 |

3회 평가의 평균 PSNR은 `10.085389 dB`, L1은 `0.262648`, D-SSIM은 `0.660926`이었다. 이번 3회 실행은 연산과 학습 연동을 확인한 범위다.

## 재빌드 누락 감지

임시 디렉터리에 소스를 복사하고 `ssim.cu`에 주석을 추가했다. 설치 빌드와 소스 해시가 달라졌을 때 `installed_build_info()`가 재빌드를 요구하는 오류를 발생시켰다.

별도의 학습 진입점 검사에서는 이 임시 소스 경로를 검사하도록 연결해 `training()`을 호출했다. 같은 오류로 중단됐고 새 출력 폴더가 만들어지지 않았다. 실제 저장소의 CUDA 소스는 이 검사에서 변경하지 않았다.

## 로컬 증거

`C:\Users\user\AppData\Local\splat-scene-lab\verification\fused-ssim-20261212\`에 다음 자료를 저장했다.

- `before.pt`: 재설치 전 비교 입력·값·기울기
- `build.log`: 최신 Visual Studio 자동 선택으로 실패한 첫 빌드
- `build-vs2022.log`: VS 2022를 선택해 성공한 빌드
- `checks.json`: 값·기울기·이전 설치본 비교와 재빌드 누락 검사
- `training.log`: 실제 방 데이터의 3회 학습 로그
- `training-checks.json`: CSV·PLY·실행 메타데이터와 학습 진입점 검사 결과

위 대용량·실행 산출물은 로컬 경로에서 관리한다. 문서에는 조건과 결과를 기록한다.

[구현 작업기록](../../../02-구현/code-02-taming-3dgs/작업기록/0001-fused-ssim-소스-반입.md) · [실행 안내](../../../04-배포-실행/code-02-taming-3dgs/학습과-평가.md#fused-ssim-로컬-소스-빌드) · [실행 검증 요약](../실행-검증.md)
