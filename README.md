# Splat Scene Lab

여러 시점의 사진과 영상 프레임으로 실제 공간을 3D Gaussian Splatting으로 재구성하고, 결과를 탐색하며 학습 방법을 비교하는 프로젝트입니다.

## 목표

- 집의 방 한 곳을 촬영하고 COLMAP과 3DGS로 재구성한다.
- 웹 뷰어에서 장면을 탐색하고 자유 이동과 카메라 경로 재생을 구현한다.
- 같은 입력과 평가 시점으로 학습 조건과 후속 논문의 방법을 비교한다.

## 현재 상태

- Graphdeco 학습 소스를 저장소에서 직접 관리하며, 공개 Lego 데이터와 실제 방 사진으로 학습 결과를 생성했습니다.
- 원본 방 사진 82장을 `house_picture/`에 포함합니다. 다른 PC에서도 같은 원본으로 시작할 수 있으며, 사진 준비와 COLMAP 실행 방법은 [공통 실행 안내](docs/04-배포-실행/공통/공통설치와-실행.md#2-colmap-설치와-사진-정합)를 참고합니다.
- 기존 실험의 보정 사진 69장과 COLMAP 카메라·초기 점군을 [room01-sift4000](data/room01-sift4000/README.md)에 포함합니다. 파일 해시, 학습 60장·평가 9장 목록과 기존 실행 6개의 옵션을 보존해 COLMAP을 다시 실행하지 않고 같은 입력으로 학습할 수 있습니다.
- 웹 뷰어의 PLY 렌더링·회전·확대·축소와 Windows SIBR에서 실사 모델 표시를 확인했습니다.
- 실사 장면의 COLMAP 설정과 학습 횟수별 결과를 비교했고, [2개 비교 노트북](tools/analysis/training-curves-2.ipynb)에서 여러 학습 결과의 PSNR·L1·D-SSIM·Loss·위치 러닝레이트를 전체 요약과 기준 대비 보고서로 비교할 수 있습니다. [3개 비교](tools/analysis/training-curves-3.ipynb) · [다중 비교](tools/analysis/training-curves-multi.ipynb)
- baseline과 Taming 가속 경로의 2,000·10,000회 실사 학습을 같은 조건으로 비교했습니다. [시간·품질·모델 크기 비교](docs/05-실험/공통/공통실험-비교.md#2026-12-12-같은-조건의-실사-장면-비교)
- code-02의 [가속 렌더러·GLM 소스](training/code-02-taming-3dgs/extensions/diff-gaussian-rasterization/LOCAL.md)와 [Fused SSIM CUDA 소스](training/code-02-taming-3dgs/extensions/fused-ssim/LOCAL.md)를 저장소에서 직접 관리합니다. 기존 환경에서 재빌드·학습·렌더링을 확인했고, 수정 후 사용하는 소스·바이너리 해시를 기록합니다.
- 기존 네 PLY의 LPIPS와 표준·가속 렌더러 속도를 비교했습니다. 세 노트북에서 평가 JSON의 표·그래프를 볼 수 있습니다. [PLY 품질·속도 결과](docs/05-실험/공통/0001-ply-lpips와-렌더링-성능-비교.md)
- code-02의 위치 학습률 감소와 증가·유지·감소를 각각 10,000회 비교했습니다. 이번 한 장면·seed 0 실행에서 새 방식은 PSNR +0.82 dB, 가우시안 수 +8.01%, 학습 시간 +9.78%였습니다. [실험 조건·사진별 차이·해석](docs/05-실험/code-02-taming-3dgs/0004-위치-학습률-스케줄-비교.md)
- 눈높이 자유 이동, 충돌과 카메라 경로 재생은 후속 구현 항목입니다.

## 문서 목차

| 문서 | 내용 |
| --- | --- |
| [01 공통설계](docs/01-설계/공통/공통설계.md) | 요구사항, 구성요소 책임과 데이터 흐름 |
| [02 공통구현](docs/02-구현/공통/공통구현.md) | 현재 구현 상태와 구현 작업기록 |
| [03 공통테스트](docs/03-테스트/공통/공통통합-테스트.md) | 구현된 기능의 테스트 방법과 실행 결과 |
| [04 공통 배포·실행](docs/04-배포-실행/공통/공통설치와-실행.md) | 환경 준비, COLMAP, 학습·평가, 뷰어와 노트북 실행 |
| [05 실험](docs/문서-안내.md#실험) | 학습 조건·방법별 결과 비교와 해석 |

[전체 문서 안내](docs/문서-안내.md) · [문서 관리 기준](docs/README.md) · [외부 코드 출처·설치 안내](docs/04-배포-실행/공통/외부-코드와-의존성.md)

## 학습 코드

| 코드 | 학습 방식 | 실행 환경 |
| --- | --- | --- |
| [code-01-baseline](training/code-01-baseline/) | 표준 래스터라이저와 일반 Adam | gaussian_splatting_baseline |
| [code-02-taming-3dgs](training/code-02-taming-3dgs/) | Taming 가속 래스터라이저와 기본 Sparse Adam | gaussian_splatting |

[code-01 실행](docs/04-배포-실행/code-01-baseline/학습과-평가.md) · [code-02 실행](docs/04-배포-실행/code-02-taming-3dgs/학습과-평가.md) · [공통실험 비교](docs/05-실험/공통/공통실험-비교.md)
