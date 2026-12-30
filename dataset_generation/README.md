
# 🏭 Dataset Generation

**Isaac Sim 기반 산업 환경 내 작업자–로봇 공간 추론 데이터셋 구축**

산업 환경에서 작업자와 로봇 사이의 공간적 관계 및 위험도를 추론하는 Vision-Language Model(VLM) 연구를 위한 데이터셋 생성 모듈입니다.

NVIDIA Isaac Sim을 활용하여 다양한 산업 공정과 작업자 배치, 로봇 동작을 시뮬레이션하고, RGB 이미지와 공간적 거리 정보, 위험도 라벨, Segmentation Mask를 생성합니다.

---

## 📌 1. 데이터셋 구축 현황

| 공정 | 목표 수량 | 구축 수량 | 진행 상태 |
|---|---:|---:|---|
| Pick & Place | 1,000 | 1,000 | ✅ 생성 완료 |
| Machine Tending | 500 | 500 | ✅ 생성 완료 |
| Palletizing | 500 | - | 🔄 개발 중 |
| **Total** | **2,000** | **1,500** | **75%** |

- **Pick & Place**: 물체 파지 및 이동 작업
- **Machine Tending**: CNC 기계 대상 물체 투입 및 회수 작업
- **Palletizing**: 물체 운반 및 팔레트 적재 작업

Palletizing은 초기 Smoke Test를 진행했으며, 전체 공정 단계 및 위험도 조합에 대한 검증을 진행할 예정입니다.

---

## ⚙️ 2. 데이터셋 생성 파이프라인

```text
Industrial Scene Configuration
              ↓
Robot & Human Simulation
              ↓
RGB Image / Segmentation Capture
              ↓
Spatial Distance Calculation
              ↓
Ground Truth & Risk Label Generation
              ↓
Quality Control (QC)
              ↓
Dataset Post-processing & Split
```

### 주요 기능

- **산업 공정 시뮬레이션**: 공정별 로봇 동작 및 작업 환경 구성
- **환경 다양화**: 작업자 모델, 위치, 애니메이션 및 주변 환경 변화
- **공간적 거리 계산**: 작업자와 로봇 사이의 최소 표면 거리 산출
- **위험도 라벨링**: 거리 기반 Danger, Caution, Safe 분류
- **데이터 품질 검증**: 이미지, 거리 정보 및 메타데이터의 일관성 검사
- **데이터셋 분할**: 학습 및 평가를 위한 Train / Validation / Test 구성

---

## 📂 3. 디렉터리 구조

```text
dataset_generation/
├── run_v19_dataset.py
├── run_machine_tending_dataset.py
├── run_palletizing_dataset.py
│
├── config/           # 공정 및 작업자 모델 설정
├── configs/          # 데이터 스키마 설정
├── data_tools/       # 샘플링, 거리 계산, 복구 및 병합
├── dataset_schema/   # GT 및 메타데이터 구조
├── utils/            # 거리 계산 유틸리티
├── tests/            # 시뮬레이션 실행 및 검증
│   └── nvidia_examples/
├── tools/            # 데이터셋 후처리 및 분할
├── environment/      # 실행 환경 및 의존성
├── docs/             # 연구 및 기술 문서
├── history/          # 기존 연구 코드 이력
├── licenses/         # 제3자 코드 라이선스
└── README.md
```

### 핵심 실행 코드

| 파일 | 설명 |
|---|---|
| `run_v19_dataset.py` | 공통 데이터셋 생성 Runner 및 Pick & Place 실행 |
| `run_machine_tending_dataset.py` | Machine Tending 공정 실행 |
| `run_palletizing_dataset.py` | Palletizing 공정 실행 |
| `tutorial_18_pick_place_integrated_qc.py` | 공통 Isaac Sim 시뮬레이션 및 데이터 생성 Worker |
| `tutorial_19_machine_tending_integrated_qc.py` | Machine Tending Worker 진입점 |
| `tutorial_20_palletizing_integrated_qc.py` | Palletizing Worker 진입점 |

### 주요 처리 코드

| 파일 | 설명 |
|---|---|
| `capsule_distance.py` | Capsule 기반 근사 거리 계산 |
| `machine_tending_v4.py` | 공정 단계 및 위험도 기반 샘플링 |
| `recover_machine_tending_supplement.py` | 누락된 데이터셋 샘플 복구 |
| `merge_machine_tending_completed.py` | 생성된 데이터셋 통합 |
| `build_training_manifests.py` | 모델 학습용 Manifest 생성 |
| `apply_v63_split_candidate.py` | 데이터셋 Split 적용 |
| `create_v62_crop_experiment.py` | Original / Cropped 이미지 비교 실험 구성 |

---

## 📊 4. 데이터셋 구성

| 데이터 | 설명 |
|---|---|
| RGB Image | 산업 공정 시뮬레이션 이미지 |
| Ground Truth | 작업자–로봇 거리 및 공간 정보 |
| Risk Label | 거리 기반 위험도 분류 |
| Segmentation Mask | 작업자, 로봇 및 주변 객체 영역 |
| Metadata | 공정 단계, 작업자 모델, Seed 등 생성 정보 |

### 위험도 분류 기준

| 위험도 | 거리 기준 |
|---|---|
| 🔴 Danger | d < 0.5 m |
| 🟡 Caution | 0.5 m ≤ d < 1.0 m |
| 🟢 Safe | d ≥ 1.0 m |

※ 해당 기준은 본 연구의 데이터셋 라벨링을 위한 기준이며, 실제 산업 안전 인증 기준을 의미하지 않습니다.

---

## 🛠️ 5. 실행 환경

| 항목 | 기술 |
|---|---|
| Simulator | NVIDIA Isaac Sim |
| Language | Python |
| Deep Learning Framework | PyTorch |
| Numerical Computing | NumPy, SciPy |
| Geometry & Collision | python-fcl |
| Human Asset | Mixamo / USD |
| GPU | NVIDIA GPU |

세부 패키지 버전 및 환경 설정은 다음 문서를 참고해 주세요.

- [실행 환경 안내](environment/README.md)
- [설치 패키지 목록](environment/installed-packages.txt)
- [후처리 의존성](environment/requirements-postprocess.txt)
- [Asset 설정 안내](docs/ASSET_SETUP.md)

---

## 🧪 6. 기능 테스트

호환되는 실행 환경 및 의존성 설치 후, 다음 명령어를 통해 주요 CPU 기반 기능을 테스트할 수 있습니다.

```bash
PYTHONPATH=data_tools python -B -m unittest discover -s tests -p test_distances.py
```

```bash
PYTHONPATH=data_tools python -B -m unittest discover -s tests -p test_mesh_geometry.py
```

```bash
PYTHONPATH=data_tools python -B -m unittest discover -s tests -p test_machine_tending_v4.py
```

모든 명령어는 `dataset_generation/` 디렉터리를 기준으로 실행합니다.

일부 Runner 및 Worker는 Import 시 Isaac Sim을 실행하거나 파일을 생성할 수 있으므로 전체 테스트에 대한 일괄 실행은 권장하지 않습니다.

---

## 📝 7. 데이터셋 생성 이력

### Pick & Place

- 최종 생성 버전: v63
- 생성 완료 수량: 1,000장
- 생성 시도 Seed: 70000–73552

### Machine Tending

- 기본 데이터셋: 479장
- 복구 데이터셋: 10장
- 추가 생성 데이터셋: 11장
- 최종 생성 수량: 500장
- 생성 시도 Seed: 69000–71437, 72000–72038, 80000–80029
- Seed 72039는 실행이 시작되었으나 완료 기록 없음

### Palletizing

- 초기 시뮬레이션 및 Smoke Test 진행
- 목표 수량: 500장
- 전체 공정 단계 및 위험도 조합 검증 예정

※ Seed 범위에는 QC에서 제외된 생성 시도도 포함됩니다.

---

## 📚 8. 관련 문서

| 문서 | 내용 |
|---|---|
| [Asset Setup](docs/ASSET_SETUP.md) | 시뮬레이션 Asset 구성 |
| [Dataset Schema](docs/DATASET_SCHEMA.md) | GT 및 메타데이터 구조 |
| [QC Criteria](docs/QC_CRITERIA.md) | 데이터 품질 검증 기준 |
| [Generation Provenance](docs/GENERATION_PROVENANCE.md) | 데이터셋 생성 및 연구 이력 |
| [Known Issues](docs/KNOWN_ISSUES.md) | 기존 코드의 제한 사항 |
| [Third-party Notices](docs/THIRD_PARTY_NOTICES.md) | 제3자 코드 및 라이선스 |
| [Source Manifest](../docs/SOURCE_MANIFEST.csv) | 원본 코드 목록 및 SHA-256 |

---

## 📎 9. 참고 사항

본 디렉터리는 연구 과정에서 사용 및 개발한 코드와 설정 파일 32개를 원본 그대로 보존한 연구 기록입니다.

- 업로드를 위한 별도의 기능 수정이나 리팩토링은 수행하지 않았습니다.
- `history/`에는 복구 및 병합 코드의 원본 이력 사본이 포함되어 있습니다.
- 일부 과거 실험의 정확한 코드, 설정 및 Asset 버전이 기록되지 않아 동일 Seed만으로 완전히 동일한 결과를 보장하지 않습니다.
- 복구 및 병합 코드 실행 전 알려진 제한 사항을 확인해야 합니다.
- 실제 데이터셋 이미지, GT JSON, Mask, Overlay, 외부 Asset 및 가상환경은 포함하지 않습니다.

본 프로젝트에서 활용한 NVIDIA 유래 코드의 저작권 및 라이선스 고지는 유지됩니다.
