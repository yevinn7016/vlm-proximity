
# 🤖 VLM-Proximity

**Vision-Language Model 기반 협동로봇 작업 환경의 공간 추론 및 위험도 판단 연구**

---

## 📌 1. Project Overview

본 프로젝트는 산업 환경에서 작업자와 로봇 사이의 공간적 관계를 이해하고, 위험도를 판단할 수 있는 Vision-Language Model(VLM)을 연구하는 프로젝트입니다.

NVIDIA Isaac Sim을 활용하여 다양한 산업 공정의 시뮬레이션 데이터셋을 구축하고, 이를 기반으로 VLM의 공간 추론 능력과 위험도 판단 성능을 분석합니다.

### 연구 목표

- 산업 공정 기반 작업자–로봇 시뮬레이션 데이터셋 구축
- 작업자와 로봇 사이의 공간적 거리 및 위험도 추론
- 기존 VLM의 공간 추론 성능 분석
- Fine-tuning을 통한 공간 추론 및 위험도 판단 성능 개선

---

## 🔄 2. Research Pipeline

```text
Industrial Scene Simulation (Isaac Sim)
                  ↓
          Dataset Generation
                  ↓
          Data Preprocessing
                  ↓
          VLM Baseline Evaluation
                  ↓
            VLM Fine-tuning
                  ↓
          Performance Evaluation
```

---

## 🛠️ 3. Tech Stack

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![NVIDIA](https://img.shields.io/badge/NVIDIA_Isaac_Sim-76B900?style=flat-square&logo=nvidia&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white)
![GitHub](https://img.shields.io/badge/GitHub-181717?style=flat-square&logo=github&logoColor=white)

| 분야 | 기술 |
|---|---|
| Simulation | NVIDIA Isaac Sim |
| Programming | Python |
| Deep Learning | PyTorch |
| Geometry & Collision | python-fcl |
| Numerical Computing | NumPy, SciPy |
| Human Asset | Mixamo, USD |
| Collaboration | GitHub |

---

## 🏭 4. Dataset Generation

NVIDIA Isaac Sim 기반의 산업 공정 시뮬레이션 환경을 구성하고, 작업자와 로봇 사이의 공간적 관계 및 위험도 정보를 포함하는 데이터셋을 구축합니다.

### 4.1 Industrial Processes

| 공정 | 설명 | 목표 수량 | 구축 수량 |
|---|---|---:|---:|
| Pick & Place | 물체 파지 및 이동 | 1,000 | 1,000 |
| Machine Tending | CNC 기계 대상 물체 투입 및 회수 | 500 | 500 |
| Palletizing | 물체 운반 및 팔레트 적재 | 500 | 개발 중 |
| **Total** | | **2,000** | **1,500** |

**Dataset Progress**

![Progress](https://img.shields.io/badge/Progress-75%25-2EA44F?style=flat-square)

### 4.2 Dataset Components

| 데이터 | 설명 |
|---|---|
| RGB Image | 산업 공정 시뮬레이션 이미지 |
| Ground Truth | 작업자–로봇 최소 표면 거리 및 공간 정보 |
| Risk Label | 거리 기반 위험도 분류 |
| Segmentation Mask | 작업자, 로봇 및 주변 객체 영역 |
| Metadata | 공정 단계, 작업자 모델, Seed 등 생성 정보 |

### 4.3 Risk Classification

| Risk Level | Distance |
|---|---|
| 🔴 Danger | d < 0.5 m |
| 🟡 Caution | 0.5 m ≤ d < 1.0 m |
| 🟢 Safe | d ≥ 1.0 m |

※ 위험도 분류 기준은 본 연구의 데이터셋 구축을 위한 기준이며, 실제 산업 안전 인증 기준과는 구분됩니다.

### 4.4 Key Features

- **Industrial Scene Simulation** — 산업 공정별 로봇 동작 및 작업 환경 구성
- **Scene Randomization** — 작업자 모델, 위치, 애니메이션 및 주변 환경 다양화
- **Spatial Distance Calculation** — 작업자와 로봇 사이의 최소 표면 거리 계산
- **Risk-balanced Sampling** — 공정 단계 및 위험도 기반 데이터 샘플링
- **Quality Control** — RGB, GT, Segmentation Mask 및 메타데이터 검증
- **Dataset Splitting** — 데이터 누수를 고려한 그룹 기반 Train / Validation / Test 분할

### 4.5 Dataset Split

| 공정 | Train | Validation | Test | Total |
|---|---:|---:|---:|---:|
| Pick & Place | 800 | 100 | 100 | 1,000 |
| Machine Tending | 400 | 50 | 50 | 500 |
| **Total** | **1,200** | **150** | **150** | **1,500** |

Palletizing은 초기 Smoke Test 단계이며, Machine Tending의 일부 복구 샘플은 추가 QC 확인이 필요합니다.

### 4.6 Dataset Samples

<!-- 추후 공정별 대표 데이터셋 이미지 추가 -->

| Pick & Place | Machine Tending | Palletizing |
|:---:|:---:|:---:|
| 이미지 추가 예정 | 이미지 추가 예정 | 이미지 추가 예정 |

📂 [데이터셋 생성 코드 및 상세 문서](./dataset_generation/)

---

## 🔧 5. Data Preprocessing

> 데이터 전처리 및 학습 데이터 구성

<!-- 담당 팀원 작성 예정 -->

---

## 🧠 6. VLM Baseline & Fine-tuning

> VLM 모델 선정, Baseline 실험 및 Fine-tuning

<!-- 담당 팀원 작성 예정 -->

---

## 📈 7. Evaluation & Results

> 공간 추론 및 위험도 판단 성능 평가

<!-- 평가 지표, 실험 결과 및 비교 그래프 추가 예정 -->

---

## 📂 8. Repository Structure

```text
vlm-proximity/
├── dataset_generation/    # 데이터셋 생성 및 검증
├── dataset_info/          # 데이터셋 통계 및 구성
├── preprocessing/         # 데이터 전처리
├── training/              # VLM Fine-tuning
├── inference/             # VLM 추론
├── evaluation/            # 성능 평가
├── experiments/           # 실험 설정 및 기록
├── samples/               # 대표 데이터셋 이미지
├── results/               # 실험 결과
├── docs/                  # 프로젝트 문서
├── .gitignore
└── README.md
```

※ 전체 프로젝트의 목표 디렉터리 구조이며, 연구 진행에 따라 순차적으로 추가됩니다.

---

## 👥 9. Team Members

| 담당자 | 역할 | 주요 업무 |
|---|---|---|
| [김예빈](https://github.com/yevinn7016) | Dataset Generation | Isaac Sim 환경 구축, 데이터셋 생성, GT 산출, QC 및 데이터셋 관리 |
| Team Member | 작성 예정 | 작성 예정 |
| Team Member | 작성 예정 | 작성 예정 |

---

## 📋 10. Project Status

- [x] Isaac Sim 기반 시뮬레이션 환경 구축
- [x] Pick & Place 데이터셋 1,000장 생성
- [x] Machine Tending 데이터셋 500장 구성
- [ ] Palletizing 데이터셋 500장 생성
- [ ] 전체 데이터셋 최종 검증
- [ ] 데이터 전처리 및 학습 데이터 구성
- [ ] VLM Baseline 실험
- [ ] VLM Fine-tuning
- [ ] 성능 평가 및 결과 분석

---

## 📎 11. Notes

본 Repository는 연구 프로젝트의 개발 과정 및 연구 결과를 기록하기 위한 공간입니다.

실제 전체 데이터셋, 외부 Asset, 가상환경 및 모델 가중치는 Repository에 포함하지 않습니다.

NVIDIA 유래 코드의 저작권 및 라이선스 고지는 [관련 문서](./dataset_generation/docs/THIRD_PARTY_NOTICES.md)를 참고해 주세요.
