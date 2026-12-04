# Splat Scene Lab

사진과 영상으로 실제 공간을 3D Gaussian Splatting으로 재구성하고, 브라우저에서 탐색하며 후속 논문을 실험하는 프로젝트입니다.

## 로컬 실행

1. 저장소에서 `python -m http.server 8000 --bind 127.0.0.1`을 실행합니다.
2. 브라우저에서 `http://127.0.0.1:8000`을 열고 `point_cloud.ply`를 선택합니다.

뷰어는 회전과 확대를 지원하며, Three.js와 Spark를 CDN에서 불러옵니다.

## 프로젝트 문서

- [전체 문서 안내](docs/문서-안내.md)
- [문서 관리 기준](docs/README.md)
