# 0001 COLMAP과 3DGS 환경 점검

2026-12-04

## 목표

집 사진을 촬영하기 전에 기존 Windows 환경에서 COLMAP과 3DGS 학습 도구를 실행할 수 있는지 확인한다.

## 변경

- Windows COLMAP 실행기 `C:\BMK\tools\COLMAP-3.10\COLMAP.bat`를 확인했다.
- 이 PC의 기존 환경에서 `gaussian_splatting` Conda 환경과 Graphdeco 작업본 `54c035f`를 사용했다.

## 검증

- CUDA 지원 COLMAP 3.10-dev에서 `convert.py`가 사용하는 네 하위 명령의 옵션을 확인했다.
- Python 3.11.18과 PyTorch 2.5.1+cu121에서 `convert.py --help`와 `train.py --help`가 동작했다.
- RTX 4060 Laptop GPU에서 최근접점 계산을 실행하고, 합성 가우시안 하나를 32×32로 렌더링해 역전파에서 유한한 기울기를 얻었다.

## 다음 작업

사진이 준비되면 공백 없는 로컬 경로의 `input/`에 두고 `--colmap_executable`로 확인한 실행기를 지정한다. 실제 사진의 카메라 정합과 3DGS 학습은 그때 검증한다.
