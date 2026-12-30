#!/usr/bin/env bash
# P1 5유형: 2유형 모델 v62 평가 → 기준선(v46 val) → 5유형 LoRA 8B×3시드 + 4B×1 (학습→병합→v46 val→v62)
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
V46=/workspace/vlm-proximity/scratch/yebin/sim_dev/outputs/nvidia_pick_place/v46_dataset_150
QA5=/workspace/vlm-proximity/scratch/chaewon/v46_qa5/B_P1_v46_train_val_5types_20261202
PK=/workspace/vlm-proximity/scratch/chaewon/v62_B/B_GPU_v62_B1_v2_original_crop_20261127
TR5=/nfs/team/vlm-proximity/processed/isaac_v46_qa5/train
O8="--rank 16 --lr 1e-4 --epochs 3 --bs 4 --grad_accum 4"
O4="--rank 16 --lr 1e-4 --epochs 3"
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

c_eval() {  # c_eval <모델> <태그> <run_name> <데이터셋 폴더> <QA jsonl> <split>  — C 평가 코드, B1 v2
  source .venv-infer/bin/activate
  job "c_${3}_${2}" python C_week03/eval/zeroshot_bench_v3.py --model "$1" \
    --benches v46 --v46_dataset "$4" --v46_qa "$5" --v46_split "$6" --v46_baseline B1 \
    --v46_languages ko en --v46_max_images 0 --no_think --max_side 1280 --max_tokens 256 \
    --run_name "$3" --tag "$2" --out_root $PRED
  deactivate
}
v62()    { c_eval "$1" "$2" "$3" $PK/original_test30 $PK/qa/v62_eval30_qa_enko_v1.jsonl test; }
v46val() { c_eval "$1" "$2" v46val22_B1_prompt_v2 $V46 $QA5/v46_val_5types_ko_en.jsonl val; }

qa5_lora() {  # qa5_lora <실험이름> <기본모델> <옵션...>
  local EXP=$1 BASE=$2; shift 2
  have "$TR5" || return 0
  source .venv-train/bin/activate
  job "${EXP}_train" python train/train_lora.py --model "$BASE" --data "$TR5" "$@" --out "$CK/$EXP"
  have "$CK/$EXP/final" && \
    job "${EXP}_merge" python train/merge_lora.py --base "$BASE" --adapter "$CK/$EXP/final" --out "$CK/$EXP/merged"
  deactivate
  have "$CK/$EXP/merged" || return 0
  v46val "$CK/$EXP/merged" "$EXP"
  v62    "$CK/$EXP/merged" "$EXP" v62_eval30_B1_prompt_v2_P1_5type
}

grep -qx 'version: b1_pilot_2026-11-25_v2' C_week03/baseline/b1_prompt.yaml || { log "FAIL  B1 프롬프트가 v2 아님"; exit 2; }
log "START run_p1qa5"

# 1) 기준선: 기본 모델 → v46 val 22장
v46val $B8 qwen3vl8b_base
v46val $B4 qwen3vl4b_base

# 2) 5유형 P1 8B, 시드 3개
qa5_lora p1qa5_q3vl8b_r16_lr1e-4_e3    $B8 $O8
qa5_lora p1qa5_q3vl8b_r16_lr1e-4_e3_s1 $B8 $O8 --seed 1
qa5_lora p1qa5_q3vl8b_r16_lr1e-4_e3_s2 $B8 $O8 --seed 2

# 3) 5유형 P1 4B (모델 크기 비교)
qa5_lora p1qa5_q3vl4b_r16_lr1e-4_e3    $B4 $O4

log "DONE  run_p1qa5"
