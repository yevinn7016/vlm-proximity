# v63·MT 5유형 P1 — 결과 폴더와 모델 대응

| 결과 폴더(tag) | 학습 데이터 | Seed | Epoch | Step | 학습 시간 | train loss | 체크포인트 |
|---|---|---|---|---|---|---|---|
| qwen3vl8b_base / qwen3vl4b_base | 학습 없음 (B1 기준선) | - | - | - | - | - | Qwen/Qwen3-VL-8B·4B-Instruct |
| p1qa5n_v63_q3vl8b_e2 | v63 Train 800장 (8,000 QA) | 0 | 2 | 1000 | 114분 | 0.2452 | /nfs/team/vlm-proximity/checkpoints/p1qa5n_v63_q3vl8b_e2/final (LoRA), /merged (병합) |
| p1qa5n_mt4_q3vl8b_e2 | MT Train 400장 (4,000 QA) | 0 | 2 | 500 | 57분 | 0.2965 | /nfs/team/vlm-proximity/checkpoints/p1qa5n_mt4_q3vl8b_e2/final (LoRA), /merged (병합) |
| p1qa5n_all_q3vl8b_e2 | v63+MT Train 1,200장 (12,000 QA) | 0 | 2 | 1500 | 172분 | 0.2412 | /nfs/team/vlm-proximity/checkpoints/p1qa5n_all_q3vl8b_e2/final (LoRA), /merged (병합) |
| p1qa5n_v63_q3vl8b_e2_s1 | v63 Train 800장 (8,000 QA) | 1 | 2 | 1000 | 114분 | 0.2446 | /nfs/team/vlm-proximity/checkpoints/p1qa5n_v63_q3vl8b_e2_s1/final (LoRA), /merged (병합) |
| p1qa5n_all_q3vl8b_e2_s1 | v63+MT Train 1,200장 (12,000 QA) | 1 | 2 | 1500 | 172분 | 0.2420 | /nfs/team/vlm-proximity/checkpoints/p1qa5n_all_q3vl8b_e2_s1/final (LoRA), /merged (병합) |

- 모든 P1은 Qwen/Qwen3-VL-8B-Instruct 기본 모델에서 새로 학습 (v46 체크포인트 사용 안 함)
- Step = ceil(학습 QA 수 / (bs 4 × grad_accum 4)) × 2 epoch
- LoRA r16, lr 1e-4, 2 epoch, bs4 × grad_accum4
- 학습 입력: prompt_builder.build_prompt(qa, "B1", metadata) = B1 v2 / 타깃 {"answer": "<QA answer>"} / 정답 누출 0건
- 추론: C_week03/eval/zeroshot_bench_v3.py, B1, 공정별 원본 RGB, max_side 1280, temperature 0, max_tokens 256, thinking off
- Val은 학습·모델 선택에 쓰지 않았음 / Test만 추론
- predictions/v63test_qa5_B1v2/ = v63 Test 100장, predictions/mt4test_qa5_B1v2/ = MT Test 50장
- score_qa5_v63mt.txt = B 간이 채점 (공식 채점은 C)
