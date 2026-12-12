# 0001 Fused SSIM 소스 반입

- 작업일: 2026-12-12
- 대상 코드: `code-02-taming-3dgs`
- 상태: 소스 반입, 기존 Conda 환경 재빌드와 실제 데이터 학습 확인 완료

## 목표와 결정

Fused SSIM의 CUDA 코드를 프로젝트 안에서 직접 수정하고 실험할 수 있도록 외부 설치용 소스를 저장소에 포함한다. 기존에 사용하던 원본 커밋을 유지하고, 연산 변경 없이 소스 소유 위치와 재빌드·실행 식별 방법을 정리했다.

## 반입한 원본

- 출처: https://github.com/rahul-goel/fused-ssim
- 원본 커밋: `1272e21a282342e89537159e4bad508b19b34157`
- 라이선스: MIT, Copyright (c) 2024 Rahul Goel
- 대상 폴더: [extensions/fused-ssim](../../../../training/code-02-taming-3dgs/extensions/fused-ssim/LOCAL.md)
- 원본 Git 추적 파일 15개를 복사했다. 원본의 `.git`, 빌드 파일과 기존 환경의 바이너리는 가져오지 않았다.
- 원본 README·라이선스·테스트·예제 이미지를 보존하고 `UPSTREAM.json`에 원본 파일별 해시를 남겼다.

## 구현 내용

1. `ssim.cu`, `ssim.h`, `ext.cpp`, `fused_ssim/__init__.py`는 원본 연산 코드를 그대로 유지했다.
2. `setup.py`에 설치 패키지가 `_build_info.json`을 포함하도록 설정했다. 로컬 `.gitignore`에는 빌드 산출물과 생성되는 빌드 정보를 제외했다.
3. [rebuild-fused-ssim.py](../../../../tools/build/rebuild-fused-ssim.py)는 현재 Conda Python과 CUDA Toolkit 12.4, Visual Studio 2022로 새 wheel을 빌드·재설치한다. 한글·공백 경로를 피하기 위해 영문 임시 경로에 소스 스냅샷을 만들고 종료 시 정리한다.
4. `utils/fused_ssim_provenance.py`로 실제 빌드 소스 해시와 현재 소스를 비교한다. `train.py`는 이 검사를 통과한 후 출력 폴더를 만들며, `run_info.json`의 `fused_ssim_build`에 소스 해시와 바이너리 SHA256을 기록한다.
5. [check-fused-ssim.py](../../../../tools/checks/check-fused-ssim.py)는 CUDA 값·기울기를 PyTorch 기준 연산과 비교하고 재빌드 누락을 검사한다.
6. code-02 설계·구현·실행·테스트 문서, README와 문서 목차를 연결했다.

## 작업 중 확인한 빌드 조건

`vswhere -latest`가 설치된 Visual Studio 18 / MSVC 14.51을 선택한 첫 빌드에서 CUDA 12.4의 `cudafe++`가 종료 코드 `0xC0000409`로 실패했다. 도구가 Visual Studio 2022(17.x)를 선택하도록 수정한 뒤 MSVC 14.44에서 빌드와 설치가 성공했다.

현재 환경은 `gaussian_splatting`, Python 3.11, PyTorch `2.5.1+cu121`, PyTorch CUDA 런타임 12.1이다. CUDA 확장 빌드에는 Toolkit `12.4.99`와 `TORCH_CUDA_ARCH_LIST=8.9`, `NVCC_PREPEND_FLAGS=--allow-unsupported-compiler`를 사용했다.

## 확인 결과

- 재빌드 도구와 CUDA 검증 도구가 모두 종료 코드 0으로 끝났다.
- 이전 설치본과 비교한 입력 3개에서 SSIM 값과 입력 기울기의 최대 절대 차이가 모두 0이었다.
- PyTorch 기준과 비교한 입력 4개에서 최대 SSIM 오차는 `9.31e-8`, 최대 기울기 오차는 `4.66e-9`였다.
- 실제 방 COLMAP 결과로 3회 학습과 1·3회 평가가 정상 종료됐다. CSV 7행과 가우시안 20,051개의 유한한 PLY를 확인했다.
- 임시 소스 복사본을 변경한 경우 재빌드 누락이 감지됐으며, 학습 출력 폴더가 생성되기 전에 중단됐다.
- 새 Python 파일 문법, 도구 2개의 도움말, 상대 문서 링크 108개와 `git diff --check`를 확인했다.

상세 절차·수치·증거 경로는 [code-02 검증 0001](../../../03-테스트/code-02-taming-3dgs/검증기록/0001-fused-ssim-빌드-검증.md)에 둔다. 이번 작업은 소스 반입과 연동 검증이며, CUDA 알고리즘·성능 비교 실험은 후속 작업이다.

[현재 구현](../3dgs-학습-구현.md) · [수정과 실행 안내](../../../04-배포-실행/code-02-taming-3dgs/학습과-평가.md#fused-ssim-로컬-소스-빌드)
