#!/usr/bin/env bash
# 추가 실험: (A) 일반 공간 능력 유지 확인 (B) Val 추론 (C) v63 + MT 소량 섞기 학습
set -u
cd /workspace/vlm-proximity
source env.sh
export HF_HUB_OFFLINE=1
WHO=chaewon
BOARD=ops/gpu_board.log
CK=/nfs/team/vlm-proximity/checkpoints
PRED=/nfs/team/vlm-proximity/predictions
B4=Qwen/Qwen3-VL-4B-Instruct
B8=Qwen/Qwen3-VL-8B-Instruct
PP=/workspace/vlm-proximity/scratch/yebin/sim_dev/outputs/nvidia_pick_place/v63_stage_balanced_1000
MT=/workspace/vlm-proximity/scratch/yebin/sim_dev/outputs/nvidia_machine_tending/v4_stage_risk_dataset_500_completed
R=/workspace/vlm-proximity/scratch/chaewon/qa5_v63mt/v63_MT_v4_QA5_BECA084EB8BAC_ECB59CECA285_20261221
QT_PP=$R/v63_pickplace/qa/v63_pickplace_1000_test_qa5_ko_en.jsonl
QT_MT=$R/mt_v4_machine_tending/qa/mt_v4_machine_tending_500_test_qa5_ko_en.jsonl
QV_PP=$R/v63_pickplace/qa/v63_pickplace_1000_val_qa5_ko_en.jsonl
QV_MT=$R/mt_v4_machine_tending/qa/mt_v4_machine_tending_500_val_qa5_ko_en.jsonl
Q5N=/nfs/team/vlm-proximity/processed/qa5n
EV="python eval/zeroshot_bench_v3.py --trust_remote_code"
O8="--rank 16 --lr 1e-4 --epochs 2 --bs 4 --grad_accum 4"
log() { echo "$(date '+%m/%d %H:%M') $WHO $*" >> $BOARD; }

wait_gpu() {
  local U=0
  for i in $(seq 1 60); do
    U=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [ "${U:-0}" -lt 4000 ] && return 0
    sleep 30
  done
  log "WARN  GPU 메모리 ${U}MiB 사용 중, 30분 대기 후 진행"
}
job() {
  local NAME=$1; shift
  if grep -q "END   $NAME (.*rc=0" $BOARD; then log "SKIP  $NAME (이미 완료)"; return 0; fi
  for TRY in 1 2; do
    wait_gpu
    local S=$SECONDS
    log "START $NAME (시도 $TRY)"
    "$@" 2>&1 | tee -a "logs/${NAME}.log"
    local RC=${PIPESTATUS[0]}
    local E=$((SECONDS - S))
    log "END   $NAME ($((E/60))분 $((E%60))초) rc=$RC"
    [ "$RC" -eq 0 ] && return 0
    sleep 60
  done
  log "FAIL  $NAME"
  return 1
}
have() { [ -e "$1" ] && return 0; log "MISS  $1 → 건너뜀"; return 1; }

c_eval() {  # c_eval <모델> <태그> <run_name> <데이터셋> <QA jsonl> <split>  — 서영 평가 코드, B1 v2
  source .venv-infer/bin/activate
  job "c_${3}_${2}" python C_week03/eval/zeroshot_bench_v3.py --model "$1" \
    --benches v46 --v46_dataset "$4" --v46_qa "$5" --v46_split "$6" --v46_baseline B1 \
    --v46_languages ko en --v46_max_images 0 --no_think --max_side 1280 --max_tokens 256 \
    --run_name "$3" --tag "$2" --out_root $PRED
  deactivate
}
ev_test() { c_eval "$1" "$2" v63test_qa5_B1v2 $PP $QT_PP test; c_eval "$1" "$2" mt4test_qa5_B1v2 $MT $QT_MT test; }
ev_val()  { c_eval "$1" "$2" v63val_qa5_B1v2  $PP $QV_PP val;  c_eval "$1" "$2" mt4val_qa5_B1v2  $MT $QV_MT val; }
gen_eval() {  # 일반 공간 능력: SpatialRGPT(영어) + CV-Bench 3D(영어), 예전 SAT 실험과 같은 평가 코드
  source .venv-infer/bin/activate
  job "gen_srgpt_$2" $EV --model "$1" --tag "$2" --benches srgpt     --run_name gen_v3_srgpt
  job "gen_cv_$2"    $EV --model "$1" --tag "$2" --benches cvbench3d --run_name gen_v3_cv
  deactivate
}
lora5() {  # lora5 <실험이름> <기본모델> <학습데이터> <옵션...>
  local EXP=$1 BASE=$2 DATA=$3; shift 3
  have "$DATA" || return 0
  source .venv-train/bin/activate
  job "${EXP}_train" python train/train_lora.py --model "$BASE" --data "$DATA" "$@" --out "$CK/$EXP"
  have "$CK/$EXP/final" && \
    job "${EXP}_merge" python train/merge_lora.py --base "$BASE" --adapter "$CK/$EXP/final" --out "$CK/$EXP/merged"
  deactivate
  have "$CK/$EXP/merged" && ev_test "$CK/$EXP/merged" "$EXP"
}

grep -qx 'version: b1_pilot_2026-11-25_v2' C_week03/baseline/b1_prompt.yaml || { log "FAIL  B1 프롬프트가 v2 아님"; exit 2; }
log "START run_p1_extra"

# (A) 일반 공간 능력: 기본 8B와 P1 세 종류 (약 1시간 40분)
gen_eval $B8 qwen3vl8b_base
for E in p1qa5n_all_q3vl8b_e2 p1qa5n_v63_q3vl8b_e2 p1qa5n_mt4_q3vl8b_e2; do
  have "$CK/$E/merged" && gen_eval "$CK/$E/merged" "$E"
done

# (B) Val 추론: 기준선 2개 + P1 5개 (약 20분)
ev_val $B8 qwen3vl8b_base
ev_val $B4 qwen3vl4b_base
for E in p1qa5n_v63_q3vl8b_e2 p1qa5n_mt4_q3vl8b_e2 p1qa5n_all_q3vl8b_e2 p1qa5n_v63_q3vl8b_e2_s1 p1qa5n_all_q3vl8b_e2_s1; do
  have "$CK/$E/merged" && ev_val "$CK/$E/merged" "$E"
done

# (C) v63 + MT 소량 섞기 (약 4시간 반) + 비교용 MT 100장만
lora5 p1qa5n_mt4n100_q3vl8b_e2 $B8 $Q5N/mt4_train_n100  $O8
lora5 p1qa5n_mix50_q3vl8b_e2   $B8 $Q5N/mix_v63_mt50    $O8
lora5 p1qa5n_mix100_q3vl8b_e2  $B8 $Q5N/mix_v63_mt100   $O8

log "DONE  run_p1_extra"
