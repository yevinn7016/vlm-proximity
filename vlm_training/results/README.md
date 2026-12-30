# P1 결과 (Qwen3-VL LoRA)

- `predictions/<실행 이름>/<모델 태그>/`: Test·Val 예측(`preds_v46_B1_{ko,en}.jsonl`)과 `summary.jsonl`. `*_base`는 학습하지 않은 기준선
- `checkpoints/<실험 이름>/`: `train_summary.json`, `final/adapter_config.json` (가중치는 제외)
- `scores/`: 간이 채점 출력
- `stats/`: 학습 데이터 통계
- `MODELS_v46_qa5.md`, `MODELS_v63_mt_qa5.md`: 모델 태그별 학습 데이터·시드·설정

| 실행 이름 | 내용 |
|---|---|
| `v46val22_B1_prompt_v2` | v46 Val 22장, 5유형 |
| `v62_eval30_B1_prompt_v2_P1_5type` | v62 30장, 5유형 P1 |
| `v62_eval30_B1_prompt_v2_original_vs_crop_full` | v62 30장, 학습 전 기준선 (원본·Crop) |
| `v63test_qa2_B1v2`, `mt4test_qa2_B1v2` | v63 Test·MT Test, 2유형 |
| `v63test_qa5_B1v2`, `mt4test_qa5_B1v2` | v63 Test 100장·MT Test 50장, 5유형 |

스크립트의 경로(`/workspace/vlm-proximity`, `/nfs/team/vlm-proximity`)는 학과 GPU 서버 기준이다.
