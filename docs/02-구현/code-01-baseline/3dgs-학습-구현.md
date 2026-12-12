# 3DGS 학습 구현

## 현재 기준

[Graphdeco의 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) 커밋 `54c035f7834b564019656c3e3fcc3646292f727d`의 Python 소스를 [training/code-01-baseline](../../../training/code-01-baseline/)에서 직접 관리한다. 논문을 적용한 학습 코드와 실험 설정은 이 저장소에서 변경 이력을 관리한다. 원본 저작권 고지와 비상업적 연구·평가용 [라이선스](../../../training/code-01-baseline/LICENSE.md)를 유지한다.

| 진입점 | 역할 |
| --- | --- |
| `convert.py` | COLMAP을 실행해 카메라 포즈, 희소 점군 및 보정 이미지를 준비한다. |
| `train.py` | COLMAP 결과로 3DGS를 학습하고 `point_cloud.ply`를 저장한다. |
| `render.py` | 저장된 학습 결과로 카메라 시점별 이미지를 렌더링한다. |
| `metrics.py` | 렌더링 결과의 PSNR, SSIM, LPIPS를 계산한다. |

## 실행 환경

- 환경 준비와 실행 순서는 [공통설치와 실행](../../04-배포-실행/공통/공통설치와-실행.md)을 따른다.
- 코드별 Windows Conda 환경의 PyTorch와 CUDA 확장 `diff_gaussian_rasterization`, `simple_knn`을 사용한다.
- `convert.py -s`에는 공백 없는 로컬 데이터 경로를 지정한다. 변환 결과는 지정한 데이터 경로에 저장된다. `train.py -m`에는 모델 출력 경로를 지정한다.

## Loss 기록

`train.py`는 결과 폴더에 `losses.csv`를 생성한다. `iteration`과 `split`으로 행을 구분하며, `train_step`은 매 반복에 선택한 사진의 값, `train`·`test`는 지정한 평가 시점의 학습 사진 표본과 평가 사진 평균이다.

- `l1`은 평균 절대 픽셀 오차, `dssim`은 `1 - SSIM`이다.
- `train_step`의 `total_loss`는 실제 역전파한 전체 Loss이며 가중 깊이 정규화 오차를 포함한다. `depth_loss`에 그 깊이 항을 따로 기록한다.
- `train`·`test`의 `total_loss`는 `(1 - lambda_dssim) × l1 + lambda_dssim × dssim`이다. 이 행의 `psnr`은 같은 사진들의 평균 PSNR이다.
- `position_lr`은 매 반복에서 위치 옵티마이저에 적용한 LR이다.
- 같은 결과 폴더에서 체크포인트로 재개하면 체크포인트 반복까지의 기록을 유지하고 이후 반복을 새 값으로 기록한다.

[학습 곡선 분석 노트북](../../../tools/analysis/training-curves-2.ipynb)은 새 CSV와 기존 텍스트 로그를 읽는다. 새 학습 기록에서 세 loss 성분과 평가 지표를 확인할 수 있다.

## 검증 상태

- 네 진입점의 도움말 실행과 주요 옵션을 확인했다. [공통단위 테스트](../../03-테스트/공통/공통단위-테스트.md)
- 공개 Lego 데이터의 학습과 웹 뷰어 표시를 확인했고, 실사 장면은 COLMAP 처리, 2,000·10,000회 학습과 SIBR 표시를 확인했다. [공통통합 테스트](../../03-테스트/공통/공통통합-테스트.md)
- 실사 장면의 조건별 PSNR·L1·모델 크기와 사진별 렌더 비교를 기록했다. [code-02 실험 0001](../../05-실험/code-02-taming-3dgs/0001-실사-장면-재구성-검증.md) · [code-02 실험 0002](../../05-실험/code-02-taming-3dgs/0002-실사-장면-사진별-psnr-비교.md)
- 로그에서 PSNR과 L1을 읽고 위치 LR 스케줄을 계산하는 [노트북](../../../tools/analysis/training-curves-2.ipynb)을 제공한다. 그래프와 표의 실행을 확인했다. [공통 구현 0003](../공통/공통작업기록/0003-학습-곡선-시각화.md)

[공통단위 테스트](../../03-테스트/공통/공통단위-테스트.md) · [학습 작업이력](3dgs-학습-작업이력.md)

## 2026-12-12 코드 버전 분리

학습 기본 경로를 `code-01-baseline`으로 고정했다. 일반 Adam과 표준 래스터라이저, PyTorch SSIM을 사용한다. 가속 래스터라이저가 설치된 환경에서 이 코드를 학습시키면 code-01 환경을 선택하도록 안내한다. 각 실행은 `run_info.json`에 코드와 환경·설정 및 Python 소스 해시를 저장한다.

[코드별 실행](../../04-배포-실행/code-01-baseline/학습과-평가.md) · [현재 코드 검증](../../03-테스트/code-01-baseline/실행-검증.md)
