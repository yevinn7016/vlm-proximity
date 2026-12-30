# v46 5유형 P1 — 결과 폴더와 모델 대응

| 결과 폴더(tag) | 기본 모델 | 학습 | Seed | 설정 |
|---|---|---|---|---|
| qwen3vl8b_base | Qwen3-VL-8B-Instruct | 없음 (B1 기준선) | - | - |
| qwen3vl4b_base | Qwen3-VL-4B-Instruct | 없음 (B1 기준선) | - | - |
| p1qa5_q3vl8b_r16_lr1e-4_e3 | Qwen3-VL-8B-Instruct | v46 train 105장 5유형 1,050 QA | 0 | LoRA r16, lr 1e-4, 3 epoch, bs4×grad_accum4 |
| p1qa5_q3vl8b_r16_lr1e-4_e3_s1 | Qwen3-VL-8B-Instruct | 동일 | 1 | 동일 |
| p1qa5_q3vl8b_r16_lr1e-4_e3_s2 | Qwen3-VL-8B-Instruct | 동일 | 2 | 동일 |
| p1qa5_q3vl4b_r16_lr1e-4_e3 | Qwen3-VL-4B-Instruct | 동일 | 0 | LoRA r16, lr 1e-4, 3 epoch (배치는 configs/의 train_summary.json) |

- 학습 입력: prompt_builder.build_prompt(qa, "B1", metadata) = B1 v2 프롬프트 그대로 / 타깃: {"answer": "<QA answer>"}
- 정답 누출 검사 0건 (configs/train_stats.json)
- 평가: C_week03/eval/zeroshot_bench_v3.py, B1, JPEG·max_side 1280, temperature 0, max_tokens 256, thinking off
- predictions/v46val22_B1_prompt_v2/: v46 val 22장 (기준선 2개 + P1 4개)
- predictions/v62_eval30_B1_prompt_v2_P1_5type/: v62 원본 30장 (P1 4개)
- v62 B1 기준선은 11/27 결과(v62_eval30_B1_prompt_v2_original_vs_crop_full의 *_original) 사용
