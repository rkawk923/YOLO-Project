# Model Release Guide

## Release asset

- 파일명: `ai_best.pt`
- 원본 위치: PC 최종 개발 원본의 프로젝트 루트
- 크기: 52,040,331 bytes (49.63 MiB)
- SHA-256: `9BAEE4531B4EBDB66FB936F40DFEE4473C7F9472EE9503E69ED38F88AF6CF76E`
- 권장 배치 위치: 저장소를 clone한 뒤 프로젝트 루트의 `ai_best.pt`

이 파일은 `runs/detect/runs/detect/forklift_ai_extend/weights/best.pt`와 SHA-256이 동일합니다. 모델은 일반 Git commit에 포함하지 않고 GitHub Release asset으로만 업로드합니다.

## Recommended release

- Tag: `v1.0.0`
- Name: `Forklift Safety Monitoring v1.0.0`
- Asset: `ai_best.pt`

Release를 만들기 전 로컬 원본의 체크섬을 다시 계산하고 위 값과 일치하는지 확인해야 합니다. Release는 소스 통합 commit이 `origin/main`에 정상적으로 반영된 뒤 그 commit을 대상으로 생성합니다.

## Verification

PowerShell에서 다운로드한 모델을 검증할 수 있습니다.

```powershell
Get-FileHash .\ai_best.pt -Algorithm SHA256
```

출력 해시는 위 SHA-256 값과 정확히 일치해야 합니다.
