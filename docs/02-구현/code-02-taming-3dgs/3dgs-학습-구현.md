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
