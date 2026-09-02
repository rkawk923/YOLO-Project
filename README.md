# Forklift Safety Monitoring System

YOLO 기반으로 산업 현장의 지게차와 작업자를 탐지하고, 두 객체의 영상 내 거리를 바탕으로 위험 상태를 표시하는 데모 프로젝트입니다.

## 주요 기능

- `forklift`와 `person` 객체 탐지
- 작업자 발 위치와 지게차 바운딩 박스 하단 사이의 최단 거리 계산
- 바운딩 박스 겹침을 이용한 지게차 운전자 제외
- SAFE / WARNING / DANGER 3단계 표시
- EMA와 진입·해제 임계값을 이용한 상태 흔들림 완화
- PyQt5 GUI, 영상 FPS 기반 재생, 시작·정지·재시작 및 임계값 조절

> 거리는 실제 미터 단위가 아닌 영상 픽셀 기반 휴리스틱입니다. 실제 산업 안전 장치로 사용하려면 카메라 보정, 현장별 검증, 장애 대응 설계가 추가로 필요합니다.

## 권장 실행 파일

현재 PC 원본에서 가장 최근에 수정되고 기능이 가장 완성된 실행 파일은 `gui_scroll.py`입니다. 기본적으로 `ai_best.pt` 모델과 `Worker_and_forklift_passing_202606081037 (1).mp4` 영상을 기대합니다.

모델은 Git 저장소가 아니라 GitHub Release asset으로 배포합니다. Release에서 `ai_best.pt`를 내려받아 프로젝트 루트에 배치하세요. 원본 영상은 배포하지 않으므로, 실행할 영상을 직접 준비하고 `gui_scroll.py`의 `VideoWorker` 생성 인자에서 경로를 지정해야 합니다.

```powershell
python gui_scroll.py
```

## 설치

Python 3.10 계열에서 개발된 로컬 환경 흔적이 확인되었습니다. 새 가상환경을 만든 뒤 의존성을 설치하세요.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

PyTorch/CUDA 조합은 GPU와 드라이버에 따라 달라지므로 GPU 사용 시 [PyTorch 공식 설치 안내](https://pytorch.org/get-started/locally/)에서 환경에 맞는 명령을 확인하세요.

## 파일 안내

- `gui_scroll.py`: 최신 GUI 실행 후보
- `gui_example*.py`: GUI 발전 과정
- `danger_distance*.py`: 위험 거리 로직 실험 버전
- `video_test.py`: 기본 영상 추론 테스트
- `forklift_model*.py`: 학습 스크립트
- `main.py`: PyTorch/CUDA 상태 확인
- `docs/results/forklift_ai_extend/`: 최신 학습 실행의 대표 지표와 그래프

## 위험 판단 개요

최신 GUI 후보는 작업자의 발 중심점에서 지게차 박스 하단 선분까지 유클리드 거리를 계산합니다. 겹침 비율과 작업자 중심/발 위치로 운전자를 제외하고, EMA로 거리를 완화한 뒤 서로 다른 진입·해제 임계값을 적용해 히스테리시스를 구현합니다. 기본 진입 임계값은 DANGER 120px, WARNING 220px이며 GUI에서 조절할 수 있습니다.

## 데이터셋과 학습 결과

로컬 원본에는 Roboflow의 `forklift` 데이터셋 v2/v3가 있으며 메타데이터상 CC BY 4.0으로 표시됩니다. 전체 데이터셋은 용량과 원본 보존 정책 때문에 GitHub에 포함하지 않습니다. 학습 스크립트는 로컬의 `forklift.v3i.yolov8/data.yaml`을 기대합니다.

전체 `runs/`와 체크포인트도 제외하고, 최신 실행의 대표 CSV·그래프만 `docs/results/`에 보존합니다.

## 모델 배포 정책

최종 배포 모델은 `ai_best.pt`입니다. 이 파일은 최신 GUI에서 참조되며 최신 `forklift_ai_extend` 학습 실행의 `weights/best.pt`와 SHA-256이 같습니다. 모델은 일반 Git 이력에 넣지 않고 GitHub Release asset으로만 배포합니다. 파일명을 유지해 프로젝트 루트에 배치하거나 코드의 모델 경로를 변경해야 합니다.

모델의 정확한 크기와 체크섬은 [`docs/MODEL_RELEASE.md`](docs/MODEL_RELEASE.md)에서 확인할 수 있습니다.

## 알려진 한계

- 거리 값은 픽셀 기반이며 실제 물리 거리로 보정되지 않았습니다.
- 운전자 판별은 2D 바운딩 박스 기반 휴리스틱입니다.
- 소스에는 실험·과거 버전이 함께 보존되어 있습니다.
- Release 모델과 사용자 입력 영상이 없으면 GUI 전체 추론을 재현할 수 없습니다.
- 데이터셋 YAML 경로는 데이터셋 디렉터리 내부 배치를 전제로 합니다.

## 데이터 출처와 라이선스

로컬 데이터셋 메타데이터에 기록된 원본은 [Roboflow Universe forklift dataset](https://universe.roboflow.com/rbgud3333-gmail-com/forklift-srgyb-5rhvw)입니다. 저장소 자체의 소프트웨어 라이선스는 아직 정해지지 않았으므로 공개 배포 전에 명시해야 합니다.
