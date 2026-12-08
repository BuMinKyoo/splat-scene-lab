# 3DGS 학습 구현

## 현재 기준

[Graphdeco의 3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting/tree/54c035f7834b564019656c3e3fcc3646292f727d) 커밋 `54c035f7834b564019656c3e3fcc3646292f727d`의 Python 소스를 [training/gaussian-splatting](../../training/gaussian-splatting/)에서 직접 관리한다. 논문을 적용한 학습 코드와 실험 설정은 이 저장소에서 변경 이력을 관리한다. 원본 저작권 고지와 비상업적 연구·평가용 [라이선스](../../training/gaussian-splatting/LICENSE.md)를 유지한다.

| 진입점 | 역할 |
| --- | --- |
| `convert.py` | COLMAP을 실행해 카메라 포즈, 희소 점군 및 보정 이미지를 준비한다. |
| `train.py` | COLMAP 결과로 3DGS를 학습하고 `point_cloud.ply`를 저장한다. |
| `render.py` | 저장된 학습 결과로 카메라 시점별 이미지를 렌더링한다. |
| `metrics.py` | 렌더링 결과의 PSNR, SSIM, LPIPS를 계산한다. |

## 실행 환경

- 저장소 루트에서 `conda activate gaussian_splatting`을 실행하고 `training/gaussian-splatting/`로 이동한다.
- 기존 Windows Conda 환경의 PyTorch와 CUDA 확장 `diff_gaussian_rasterization`, `simple_knn`을 사용한다.
- `convert.py -s`에는 공백 없는 로컬 데이터 경로를 지정한다. 변환 결과는 지정한 데이터 경로에 저장된다. `train.py -m`에는 모델 출력 경로를 지정한다.

## 검증 상태

네 진입점의 도움말 실행을 확인했다. 실제 사진으로 COLMAP 정합과 학습을 완료하고, 생성된 PLY를 웹 뷰어에서 여는 검증은 후속 작업이다.

[단위 테스트](../03-테스트/단위-테스트.md) · [학습 작업이력](3dgs-학습-작업이력.md)
