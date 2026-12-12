# room01-sift4000

기존 방 장면 실험에서 사용한 COLMAP 결과를 보존한 학습 입력이다. `house_picture/`의 원본 사진 82장을 SIFT 최대 이미지 크기 4000으로 처리한 결과 중 등록된 69장의 보정 이미지와 카메라·초기 점군을 포함한다. COLMAP을 다시 실행하지 않고 같은 입력으로 code-01과 code-02를 비교하는 데 사용한다.

원본 위치는 `C:\BMK\splat-data\0007-room01-sift4000`이며 해당 폴더의 파일을 이동하거나 수정하지 않고 복사했다. 보존 날짜는 2026-12-12다.

## 파일 구성

| 경로 | 내용 |
| --- | --- |
| `images/` | 보정된 JPG 69장 |
| `sparse/0/cameras.bin` | 카메라 내부 파라미터 |
| `sparse/0/images.bin` | 등록 사진 이름·포즈·관측 |
| `sparse/0/points3D.bin` | 초기 3D 점 20,051개와 관측 관계 |
| `sparse/0/points3D.ply` | 기존 학습이 읽었던 초기 점군 캐시. 학습된 가우시안 모델과 다른 파일 |
| [manifest.json](manifest.json) | 입력 파일 73개의 경로·바이트 수·SHA-256과 목록 전체의 해시 |
| [split.json](split.json) | 학습 60장·평가 9장 목록과 분할 규칙 |
| [run-options.json](run-options.json) | 기존 실행 6개의 모델·최적화·파이프라인 설정과 코드·환경 식별값 |

입력 파일은 총 361,782,519바이트(약 345.02 MiB)다. 보정 사진 69장과 희소 모델 파일 4개의 합계이며 이 README와 JSON 메타데이터의 용량은 포함하지 않는다. 보존본의 입력을 바꾸는 실험은 새 데이터 폴더에서 진행하고 변경한 파일의 해시와 조건을 별도로 기록한다.

## 학습과 평가 분할

현재 code-01과 code-02의 데이터 로더는 `images.bin`에 등록된 파일명을 정렬하고 `--eval`을 적용했을 때 0부터 시작하는 순번이 8의 배수인 사진을 평가에 사용한다. `--train_test_exp`는 끈 조건이다. `split.json`은 이 규칙으로 생성한 목록을 명시적으로 보존한 기록이며 학습 코드가 직접 읽는 설정 파일은 아니다.

같은 데이터라도 `--eval`, 해상도, 배경, seed, 옵티마이저나 코드·CUDA 빌드가 다르면 비교 조건이 달라진다. 기존 비교에서는 `--eval -r 4 --data_device cpu --disable_viewer`, seed 0과 `lambda_dssim=0.2`를 사용했고 깊이 지도는 사용하지 않았다. seed 0은 두 코드의 `safe_state()`에서 설정하며 현재 `--seed` 명령행 옵션은 없다.

## 실행 옵션 기록

`run-options.json`은 다음 실행의 `run_info.json`에서 모델·최적화·파이프라인 값을 복사했다.

- code-01-baseline의 2,000회·10,000회 비교
- code-02-taming-3dgs의 2,000회·10,000회 비교
- code-02의 위치 LR 감소·증가/유지/감소 10,000회 비교

입력·출력의 절대 경로는 `{dataset_path}`·`{output_path}`로 치환했다. 코드와 네이티브 빌드 해시는 당시 실행을 식별한다. 평가 시점은 CSV, 실제 저장된 반복 번호는 모델 폴더에서 확인한 값이며 원래 명령행 전체를 복원한 값은 아니다. 원래 `run_info.json`의 SHA-256도 보존한다. 현재 코드나 설치 빌드가 당시 것과 다르면 기존 수치의 완전한 재현을 주장하지 않는다.

## 해시 확인

저장소 루트의 PowerShell에서 실행한다. `manifest.json`의 `files` 목록은 이 README와 JSON 메타데이터를 제외한 입력 73개만 대상으로 한다.

```powershell
$dataset = (Resolve-Path -LiteralPath '.\data\room01-sift4000').Path
$manifest = Get-Content -LiteralPath (Join-Path $dataset 'manifest.json') -Raw -Encoding UTF8 | ConvertFrom-Json
if ($manifest.files.Count -ne 73) { throw '입력 파일 목록 수가 다릅니다.' }
foreach ($file in $manifest.files) {
    $path = Join-Path $dataset $file.path
    if (-not (Test-Path -LiteralPath $path -PathType Leaf)) { throw "파일 누락: $($file.path)" }
    if ((Get-Item -LiteralPath $path).Length -ne $file.bytes) { throw "용량 불일치: $($file.path)" }
    if ((Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash -ne $file.sha256) {
        throw "SHA-256 불일치: $($file.path)"
    }
}
'COLMAP input files verified: 73'
```

**성공 확인** — `COLMAP input files verified: 73`이 출력된다. `files_sha256`은 `files` 배열을 Python의 `json.dumps(files, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')`로 직렬화한 바이트의 SHA-256이다. 이 목록 해시는 파일별 해시 검사를 대체하지 않는다.

## 학습 실행

환경 준비 뒤 [code-01 실행 안내](../../docs/04-배포-실행/code-01-baseline/학습과-평가.md#학습) 또는 [code-02 실행 안내](../../docs/04-배포-실행/code-02-taming-3dgs/학습과-평가.md#학습)를 따른다. 두 안내는 이 데이터 폴더를 입력으로, 저장소의 `output/` 아래 새 폴더를 출력으로 사용한다. `manifest.json`, `split.json`, `run-options.json`은 참고·검증용이며 `train.py`가 자동으로 실행 옵션을 적용하는 파일은 아니다.

이 입력으로 학습을 새로 시작할 수 있다. 학습 중단 지점부터 옵티마이저 상태까지 이어 학습하려면 해당 실행의 체크포인트가 별도로 필요하다. `distorted/database.db`, `stereo/`와 기존 학습 출력은 이 보존본에 포함하지 않는다.

[공통 실행 안내](../../docs/04-배포-실행/공통/공통설치와-실행.md#포함된-colmap-결과-사용) · [작업기록 0008](../../docs/02-구현/공통/공통작업기록/0008-colmap-입력-보존.md) · [검증기록 0002](../../docs/03-테스트/공통/공통검증기록/0002-colmap-입력-보존-검증.md)
