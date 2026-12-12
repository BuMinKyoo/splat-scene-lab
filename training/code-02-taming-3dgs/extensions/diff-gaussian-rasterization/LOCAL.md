# 가속 렌더러 로컬 소스 안내

이 폴더는 code-02에서 사용하는 `3dgs_accel`의 편집 원본이다. CUDA 커널과 Python 래퍼는 원본 커밋에서 가져왔고, 필요한 GLM 헤더도 실제 파일로 포함했다.

## 출처와 수정 범위

- 원본: https://github.com/graphdeco-inria/diff-gaussian-rasterization
- 브랜치: `3dgs_accel`
- 고정 커밋: `26ce026ae9d3cfa56a103279b863a9f320c3e555`
- 원본 라이선스: [LICENSE.md](LICENSE.md)
- GLM: https://github.com/g-truc/glm, `5c46b9c07008ae65cb81ab79cd677ecc1934b903`
- GLM 라이선스: [copying.txt](third_party/glm/copying.txt)
- 상세 출처·원본 파일 해시·제외 범위: [UPSTREAM.json](UPSTREAM.json), [GLM UPSTREAM.json](third_party/glm/UPSTREAM.json)

타일 기여도 검사, SH 분리, 가우시안 중심 역전파, Sparse Adam은 원본 개발자들의 구현이다. 이번 반입에서 **CUDA 알고리즘은 수정하지 않았다.** 우리가 추가한 것은 빌드 정보 패키징, 재빌드 도구, 실행 전 소스 검사와 기록 기능이다. 원본 파일 중 `setup.py`와 `.gitignore`만 패키징·산출물 관리 목적으로 변경했다.

GLM은 `glm/**` 헤더와 `copying.txt`·`readme.md`·`manual.md`를 포함했다. 테스트·문서 이미지·CI 등 빌드에 필요하지 않은 파일은 제외했다. 원본 하위 저장소를 Git 서브모듈로 등록하지 않는다.

## 직접 수정할 파일

| 파일 | 담당 내용 |
| --- | --- |
| [cuda_rasterizer/forward.cu](cuda_rasterizer/forward.cu) | 투영·SH 색상·픽셀 합성과 역전파용 중간 상태 |
| [cuda_rasterizer/backward.cu](cuda_rasterizer/backward.cu) | 가우시안 중심 역전파·기울기 누적 |
| [cuda_rasterizer/rasterizer_impl.cu](cuda_rasterizer/rasterizer_impl.cu) | 타일 후보 검사·정렬·버퍼와 커널 실행 |
| [cuda_rasterizer/adam.cu](cuda_rasterizer/adam.cu) | 가시성 마스크 기반 옵티마이저 갱신 |
| [rasterize_points.cu](rasterize_points.cu), [ext.cpp](ext.cpp) | PyTorch 텐서·C++/CUDA 연결과 Python 노출 |
| [diff_gaussian_rasterization/__init__.py](diff_gaussian_rasterization/__init__.py) | autograd·래스터라이저·Sparse Adam Python 인터페이스 |
| [setup.py](setup.py) | 컴파일할 파일·include 경로·빌드 정보 패키징 |

## 재빌드와 확인

기존 `gaussian_splatting` 환경과 CUDA Toolkit 12.4, Visual Studio 2022를 사용한다. 실행 중인 이 환경의 학습 프로세스와 노트북 커널을 종료한 뒤 일반 PowerShell에서 실행한다.

```powershell
conda activate gaussian_splatting
$repo = 'C:\Users\user\OneDrive\바탕 화면\splat-scene-lab'
python -B "$repo\tools\build\rebuild-rasterizer.py"
if ($LASTEXITCODE -ne 0) { throw '렌더러 빌드 실패' }
python -B "$repo\tools\checks\check-rasterizer.py"
if ($LASTEXITCODE -ne 0) { throw '렌더러 검증 실패' }
```

성공하면 `Rasterizer rebuilt from repository sources.`와 `Rasterizer rendering/gradient/Sparse Adam/provenance checks passed.`가 출력된다. `built_from`은 이 폴더, `cuda_home`은 CUDA 12.4를 가리킨다. `source_sha256`·`binary_sha256`과 GLM 커밋도 확인한다.

빌드 도구는 Fused SSIM 도구의 MSVC/CUDA 환경 설정을 재사용하고, GPU의 아키텍처를 읽는다. 한글·공백이 있는 저장소 경로를 피하기 위해 `%LOCALAPPDATA%\splat-scene-lab\builds\rasterizer\repo-*`에서 새 스냅샷을 컴파일한 뒤 정리한다. 별도 영문 경로는 `--build-root C:\BMK\rasterizer-builds`로 지정한다.

설치된 래퍼와 `_C*.pyd`는 현재 Conda 환경의 `Lib/site-packages/diff_gaussian_rasterization`에 놓인다. 원본 커밋의 빌드에는 `conv.cu`도 포함하므로 해당 파일을 함께 보존했다.

## 소스와 실행 빌드 확인

`train.py`, `render.py`, 공통 PLY 평가 도구의 가속 렌더러 실행은 시작 시 한 번 빌드를 검사한다. 검사 대상은 Python 래퍼, CUDA/C++ 소스와 헤더, GLM의 `.hpp`·`.inl` 등이다. 텍스트 해시는 CRLF를 LF로 정규화해 Git 체크아웃 방식에 따른 재빌드 오인식을 줄인다. `UPSTREAM.json`의 원본 해시는 원본 Git blob 바이트 기준이다.

소스만 수정하고 빌드하지 않으면 `Rasterizer or GLM sources changed since the installed build` 오류로 중단한다. 이전 외부 설치본처럼 빌드 정보가 없으면 재빌드를 요구한다. 이 검사를 매 프레임 실행하지 않는다.

학습 `run_info.json`의 `rasterizer_build`와 새 PLY 평가 JSON의 가속 환경 정보에 원본 커밋·GLM 커밋·도구 버전·소스/바이너리 해시가 남는다. 이전 실험의 JSON과 학습 결과는 당시 기록으로 보존한다.

다른 코드 버전으로 실험할 때는 별도 코드 폴더·Conda 환경·출력 경로를 사용하고 도구에 `--code code-03-이름`을 지정한다. 알고리즘을 고친 내역은 그 코드의 작업기록과 실험에 남긴다.

[외부 코드 목록](../../../../docs/04-배포-실행/공통/외부-코드와-의존성.md) · [code-02 실행](../../../../docs/04-배포-실행/code-02-taming-3dgs/학습과-평가.md) · [반입 작업기록](../../../../docs/02-구현/code-02-taming-3dgs/작업기록/0002-가속-렌더러-소스-반입.md)
