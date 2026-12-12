# Fused SSIM 로컬 소스 안내

이 폴더는 `code-02-taming-3dgs`에서 사용하는 Fused SSIM의 편집 원본이다. 외부 Git 저장소나 서브모듈 없이 프로젝트와 함께 관리한다.

## 출처

- 저장소: https://github.com/rahul-goel/fused-ssim
- 원본 커밋: `1272e21a282342e89537159e4bad508b19b34157`
- 라이선스: [MIT](LICENSE), Copyright (c) 2024 Rahul Goel
- [UPSTREAM.json](UPSTREAM.json)에 원본 파일별 SHA256과 로컬 변경을 기록한다.
- [README.md](README.md)와 `images/`, `tests/`는 원본 자료다. 프로젝트용 검증은 [check-fused-ssim.py](../../../../tools/checks/check-fused-ssim.py)를 사용한다.
- CUDA·C++·autograd의 연산 코드는 원본 그대로다. `setup.py`에는 설치 패키지에 빌드 정보를 포함하는 설정을 추가했다.

## 수정할 위치

| 파일 | 역할 |
| --- | --- |
| [ssim.cu](ssim.cu) | SSIM 순전파·역전파 CUDA 커널 |
| [ssim.h](ssim.h) | C++/CUDA 함수 선언 |
| [ext.cpp](ext.cpp) | pybind11으로 Python에 함수 연결 |
| [fused_ssim/__init__.py](fused_ssim/__init__.py) | PyTorch autograd와 `fused_ssim()` 인터페이스 |
| [setup.py](setup.py) | 확장 빌드에 포함할 소스와 패키지 설정 |

입력은 CUDA float32 NCHW 텐서이며 이미지 값은 0~1 기준이다. 학습에서는 첫 이미지가 렌더 결과, 두 번째가 정답 이미지다. 이 원본 구현은 첫 이미지에 대한 기울기를 계산한다.

## 수정 후 재빌드

일반 PowerShell에서 실행한다. 기존 `gaussian_splatting` 환경을 사용한다.

```powershell
conda activate gaussian_splatting
$repo = 'C:\Users\user\OneDrive\바탕 화면\splat-scene-lab'
python -B "$repo\tools\build\rebuild-fused-ssim.py"
if ($LASTEXITCODE -ne 0) { throw 'Fused SSIM build failed' }
python -B "$repo\tools\checks\check-fused-ssim.py"
if ($LASTEXITCODE -ne 0) { throw 'Fused SSIM checks failed' }
```

도구는 현재 Python에 설치된 PyTorch를 사용하고 CUDA Toolkit 12.4와 Visual Studio x64 빌드 환경을 선택한다. 기본 `nvcc`가 13.2여도 빌드는 12.4를 사용한다. 이 PC의 MSVC 14.44 조합에 맞춰 `--allow-unsupported-compiler`를 설정하며, GPU의 compute capability로 CUDA 아키텍처를 정한다. RTX 4060 Laptop은 `8.9`다.

한글·공백이 있는 저장소 경로에서 NVCC를 직접 실행하지 않도록, 소스 스냅샷을 `%LOCALAPPDATA%\splat-scene-lab\builds\fused-ssim\repo-*`에 만들고 컴파일한다. 빌드 폴더는 종료 시 정리한다. 다른 위치가 필요하면 `--build-root C:\BMK\fused-ssim-builds`를 지정한다.

`pip`는 `--no-build-isolation --no-deps --no-index --force-reinstall --no-cache-dir`로 이 소스의 wheel을 설치한다. 설치된 Python 패키지와 `fused_ssim_cuda*.pyd`는 활성 Conda 환경의 `Lib/site-packages`에 놓인다. 저장소의 Python/CUDA 파일을 고친 뒤에는 다시 빌드해야 한다. 실행 중인 학습 프로세스나 VS Code 주피터 커널은 빌드 전에 종료하고, 빌드 후 새 프로세스/커널로 시작한다.

## 실행 기록과 재빌드 누락 확인

- 설치 패키지의 `fused_ssim/_build_info.json`에 원본 커밋, 빌드 소스 해시, 도구 버전과 옵션을 포함한다.
- 소스 해시는 `setup.py`, Python 래퍼, CUDA/C++ 소스·헤더를 포함한다. `tests/`, 예제 이미지, 문서와 빌드 산출물은 제외한다.
- code-02의 `train.py`는 설치된 빌드 정보와 현재 소스 해시를 비교한다. 소스가 달라졌거나 외부 설치본에 빌드 정보가 없으면 출력 폴더를 생성하기 전에 재빌드를 안내한다.
- `run_info.json`의 `fused_ssim_build`에는 소스 해시, 설치된 바이너리 경로와 바이너리 SHA256이 저장된다.
- Fused SSIM을 설치하지 않은 환경의 기존 PyTorch SSIM 대체 경로는 유지한다. `code-01-baseline`은 기존 방식대로 동작한다.

알고리즘을 바꿔 성능을 비교할 때는 현재 code-02를 기준으로 새 코드 폴더와 별도 환경을 만든다. 빌드·검증 도구에 `--code code-03-이름`을 지정하면 해당 코드 폴더의 소스를 사용할 수 있다. 같은 Conda 환경에 재설치하면 그 환경이 쓰는 Fused SSIM도 교체되므로, 코드별 환경과 출력 폴더를 함께 구분한다.

[code-02 실행 안내](../../../../docs/04-배포-실행/code-02-taming-3dgs/학습과-평가.md) · [구현 작업기록](../../../../docs/02-구현/code-02-taming-3dgs/작업기록/0001-fused-ssim-소스-반입.md)
