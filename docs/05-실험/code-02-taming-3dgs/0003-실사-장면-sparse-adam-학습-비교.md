# 0003 실사 장면 Sparse Adam 학습 비교

2026-12-12

## 질문과 조건

같은 실사 장면에서 2,000회와 10,000회 학습의 품질·시간·모델 크기를 비교한다. COLMAP 장면은 `0007-room01-sift4000`이며 등록된 69장 중 학습 60장과 평가 9장을 사용한다. `--eval -r 4 --data_device cpu --disable_viewer`, 978×730, seed 0, `lambda_dssim=0.2`를 공통 적용했다.

학습은 `gaussian_splatting` 환경의 `code-02-taming-3dgs`와 `--optimizer_type sparse_adam`를 사용했다. 가속 래스터라이저와 Fused SSIM을 사용했다. 이전 실험 0001·0002의 일반 Adam 결과와 구분한다.

두 반복 횟수는 각각 처음부터 독립적으로 학습했다. 평가 반복은 500·1,000·2,000이며 10,000회 실행에는 5,000·10,000을 추가했다. 각 실행은 최종 반복에서만 PLY를 저장했다.

## 실행 명령

아래는 실행 조건을 재현하는 PowerShell 명령이다. 같은 경로에 이미 결과가 있으면 새 출력 경로를 지정한다.

```powershell
conda activate gaussian_splatting
$repo = 'C:\Users\user\OneDrive\바탕 화면\splat-scene-lab'
$scene = 'C:\BMK\splat-data\0007-room01-sift4000'
Set-Location -LiteralPath "$repo\training\code-02-taming-3dgs"
foreach ($iterations in 2000, 10000) {
    $steps = if ($iterations -eq 2000) { @(500, 1000, 2000) } else { @(500, 1000, 2000, 5000, 10000) }
    $run = "$scene\comparison-20261212\code-02-taming-3dgs\run-$iterations"
    if (Test-Path -LiteralPath $run) { throw "결과 폴더가 이미 있습니다. 새 출력 경로를 지정하세요. $run" }
    python -B train.py -s $scene -m $run --optimizer_type sparse_adam --iterations $iterations --test_iterations $steps --save_iterations $iterations --eval --disable_viewer --data_device cpu -r 4
    if ($LASTEXITCODE -ne 0) { throw "학습 실패" }
}
```

## 결과

| 코드 | 반복 | 시간 (초) | PSNR (dB) ↑ | L1 ↓ | D-SSIM ↓ | 가우시안 수 | PLY (MB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| code-02-taming-3dgs | 2,000 | 44.51 | 20.1659 | 0.074842 | 0.220992 | 331,871 | 82.31 |
| code-02-taming-3dgs | 10,000 | 360.98 | 19.8602 | 0.077364 | 0.198202 | 1,550,381 | 384.50 |

같은 코드에서 2,000회 대비 10,000회의 평가 PSNR 변화는 **-0.3056 dB**였다. 아래 표는 저장된 PLY를 공통 표준 렌더러와 PyTorch SSIM으로 다시 평가한 사진별 PSNR이다.

| 평가 사진 | 2,000회 (dB) | 10,000회 (dB) | 변화 (dB) |
| --- | ---: | ---: | ---: |
| `KakaoTalk_20261211_145633236.jpg` | 20.6661 | 21.1436 | +0.4775 |
| `KakaoTalk_20261211_145633236_13.jpg` | 23.4403 | 22.4257 | -1.0146 |
| `KakaoTalk_20261211_145633236_21.jpg` | 20.9635 | 19.1974 | -1.7661 |
| `KakaoTalk_20261211_145719236_02.jpg` | 21.6453 | 22.2871 | +0.6418 |
| `KakaoTalk_20261211_145719236_10.jpg` | 18.3860 | 18.3028 | -0.0832 |
| `KakaoTalk_20261211_145719236_18.jpg` | 16.0577 | 15.0979 | -0.9598 |
| `KakaoTalk_20261211_145719236_29.jpg` | 22.0397 | 21.8094 | -0.2303 |
| `KakaoTalk_20261211_145753979_09.jpg` | 20.0272 | 20.3100 | +0.2828 |
| `KakaoTalk_20261211_145753979_17.jpg` | 18.2669 | 18.1683 | -0.0987 |

## 실행 근거와 한계

- Python 소스 SHA-256은 `74816fc7448a4084cbb4499770b88e1df6f3405f98c714f189bc090293a5eb15`이며 두 실행에서 일치했다.
- 두 실행 모두 종료 코드 0, 최종 PLY와 유한한 가우시안 좌표, 손실 CSV의 반복 수와 가중합을 확인했다.
- 원본 이미지·카메라 분할·초기 점군은 공통 비교의 다른 코드 실행과 같았다. `cameras.json`과 `input.ply` 해시를 확인했다.
- 출력은 위 `run-2000`·`run-10000` 폴더에 있다. 각 폴더의 `run_info.json`, `benchmark.json`, `training.log`, `losses.csv`, `common-evaluation.json`을 근거로 삼는다.
- 시간은 모듈 로딩·데이터 로딩·학습·평가·CSV 기록·최종 PLY 저장을 포함한 프로세스 전체 경과 시간이다. 개별 CUDA 커널 시간과 구분한다.
- 각 조건은 한 번 실행했다. 반복 측정과 여러 seed에 대한 통계는 이번 범위에 포함하지 않았다.

[공통실험 비교](../공통/공통실험-비교.md) · [실행 검증](../../03-테스트/code-02-taming-3dgs/실행-검증.md)

## 동일 시점의 렌더 확인

baseline에서 2,000회 대비 PSNR이 가장 떨어진 2장과 가장 오른 1장을 골랐다. 원본·baseline 2,000회·baseline 10,000회·code-02 2,000회·code-02 10,000회를 같은 카메라 시점으로 나란히 확인했다. 지표 계산 후 원본 EXIF에 맞춰 동일한 방향 보정을 적용했다.

- `KakaoTalk_20261211_145633236_13.jpg`에서 baseline 10,000회는 검은 옷과 벽 사이에 노란 반투명 얼룩이 나타났다. code-02 10,000회에서는 이 얼룩이 작게 나타났지만 벽과 커튼의 흔들린 윤곽은 남았다.
- `KakaoTalk_20261211_145633236.jpg`에서 baseline 10,000회의 벽·천장 경계에 어두운 번짐이 두드러졌다. code-02 10,000회에서는 벽의 번짐이 줄었고 옷의 무늬가 비교적 선명했다.
- `KakaoTalk_20261211_145719236_18.jpg`에서는 baseline 10,000회가 의자·이불의 윤곽을 더 잘 보존했다. code-02 10,000회에서는 해당 영역의 흐림과 겹친 윤곽이 더 크게 남았다.

비교 PNG는 임시 확인용으로만 사용했다. 원본 사진과 렌더 이미지는 GitHub에 포함하지 않는다. 정량 결과는 각 실행의 `common-evaluation.json`과 공통 `comparison-results.json`에 남긴다.
