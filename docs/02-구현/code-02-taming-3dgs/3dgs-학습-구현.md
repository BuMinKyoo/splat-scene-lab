# Taming 3DGS 가속 학습 구현

## 현재 기준

[학습 소스](../../../training/code-02-taming-3dgs/)는 code-01과 독립된 Python 파일로 관리한다. Graphdeco `54c035f`에서 지원하는 Taming 3DGS 가속 래스터라이저를 사용한다. 기존 환경에 설치된 래스터라이저는 `26ce026ae9d3cfa56a103279b863a9f320c3e555`다. [출처](https://github.com/graphdeco-inria/gaussian-splatting/blob/54c035f7834b564019656c3e3fcc3646292f727d/README.md#training-speed-acceleration)

## code-01과의 차이

- `arguments/__init__.py`의 기본 `optimizer_type`은 `sparse_adam`이다. `--optimizer_type default`로 가속 래스터라이저와 일반 Adam 조합도 비교할 수 있다.
- `train.py`는 시작 시 가속 래스터라이저의 `SparseGaussianAdam` 지원을 확인한다.
- `fused_ssim` 설치 여부에 따라 SSIM 연산 경로를 고른다.
- 두 코드 모두 `losses.csv`와 `run_info.json`을 제공한다. 소스 해시와 실제 옵티마이저, 가속·SSIM 경로로 실행을 식별한다.
- 라이선스와 원본 저작권 고지를 유지한다.

[설계](../../01-설계/code-02-taming-3dgs/학습-설계.md) · [실행](../../04-배포-실행/code-02-taming-3dgs/학습과-평가.md) · [검증](../../03-테스트/code-02-taming-3dgs/실행-검증.md)

## 레포 내부 Fused SSIM

- [Fused SSIM 소스](../../../training/code-02-taming-3dgs/extensions/fused-ssim/LOCAL.md)를 코드별 `extensions/`에 직접 포함했다. 원본 커밋은 `1272e21a282342e89537159e4bad508b19b34157`이다.
- `ssim.cu`, `ssim.h`, `ext.cpp`, Python autograd 래퍼의 연산 내용은 원본 그대로다. `setup.py`에 `_build_info.json`을 wheel에 포함하는 설정을 추가했다.
- [재빌드 도구](../../../tools/build/rebuild-fused-ssim.py)는 현재 Conda Python, CUDA 12.4, Visual Studio 2022로 영문 임시 경로에서 컴파일한다. 패키지 의존성을 다시 설치하지 않는다.
- `utils/fused_ssim_provenance.py`는 빌드에 사용한 소스 해시와 현재 소스를 비교한다. 학습은 확인을 통과한 뒤 출력 폴더를 만들며, `run_info.json`에 빌드 정보와 바이너리 해시를 기록한다.
- [검증 도구](../../../tools/checks/check-fused-ssim.py)는 PyTorch 기준 SSIM과 CUDA 순전파·입력 기울기, 재빌드 누락 감지를 확인한다.

[code-02 구현 0001](작업기록/0001-fused-ssim-소스-반입.md) · [소스 빌드 검증](../../03-테스트/code-02-taming-3dgs/검증기록/0001-fused-ssim-빌드-검증.md)

## 레포 내부 가속 렌더러와 GLM

- [가속 렌더러 소스](../../../training/code-02-taming-3dgs/extensions/diff-gaussian-rasterization/LOCAL.md)에 원본 `3dgs_accel`과 필수 GLM 헤더를 직접 포함했다. 두 원본의 `UPSTREAM.json`과 라이선스를 보존한다.
- CUDA/C++·헤더·Python 래퍼의 알고리즘은 원본과 같다. 원본 파일의 로컬 변경은 `setup.py`의 빌드 정보 패키징과 `.gitignore`의 생성물 제외다.
- [재빌드 도구](../../../tools/build/rebuild-rasterizer.py)는 기존 Fused SSIM 빌드 도구의 VS 2022·CUDA 12.4 환경 설정을 재사용한다. 영문 임시 경로에서 컴파일하고 현재 Conda 환경에 설치한다.
- `utils/rasterizer_provenance.py`는 GLM `.inl`을 포함한 소스와 설치 빌드를 비교한다. 학습·렌더링·가속 PLY 평가 시작 시 한 번 확인한다. 텍스트 해시는 CRLF→LF로 정규화한다.
- 학습은 출력 폴더 생성 전에 검사를 통과해야 한다. `run_info.json`의 `rasterizer_build`에 빌드 환경과 소스·바이너리 해시를 기록한다. 새 PLY 평가 JSON에도 가속 빌드 정보를 남긴다.
- [검증 도구](../../../tools/checks/check-rasterizer.py)는 두 입력의 렌더·깊이·기울기와 Sparse Adam 마스크 갱신을 검사하고 이전 설치본 참조와 대조할 수 있다. CUDA·GLM 재빌드 누락도 확인한다.

기존 환경에서 레포 소스로 재빌드했고 이전 설치본의 두 참조 입력과 동일한 출력·기울기를 확인했다. 실제 방 데이터의 짧은 학습과 기존 PLY 렌더링도 통과했다. [code-02 구현 0002](작업기록/0002-가속-렌더러-소스-반입.md) · [code-02 검증 0002](../../03-테스트/code-02-taming-3dgs/검증기록/0002-가속-렌더러-빌드-검증.md)

## 위치 학습률 스케줄

[lr_schedules.py](../../../training/code-02-taming-3dgs/utils/lr_schedules.py)의 `get_position_lr_func`에서 기존 감소와 증가·유지·감소를 선택한다. `arguments/__init__.py`에 선택 옵션·기간·시작 비율을 추가했고 `GaussianModel.training_setup`에서 위치 스케줄을 연결한다. 기본 감소 경로는 기존 `get_expon_lr_func`를 그대로 반환한다.

선택한 옵션은 기존 `run_info.json.optimization`에 자동으로 기록된다. 학습 루프가 매 반복 반환받는 실제 위치 학습률은 기존 CSV 필드에 기록하므로 공통 분석 노트북은 CSV에서 새 곡선을 읽을 수 있다. CUDA 소스와 빌드는 변경하지 않는다.

[check-lr-schedules.py](../../../tools/checks/check-lr-schedules.py)는 기존 방식의 일치, 구간 경계·연속성·증가/감소, 잘못된 설정 거부와 실제 모델의 위치 그룹만 갱신하는 동작을 확인한다. [code-02 구현 0003](작업기록/0003-위치-학습률-스케줄.md)
