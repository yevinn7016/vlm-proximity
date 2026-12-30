#!/usr/bin/env bash
# P1: Qwen3-VL-8B Isaac(v46 pick&place) LoRA — 규모별 + 105장 시드 3개 + SAT 섞기→Isaac
set -u
cd /workspace/vlm-proximity
source env.sh
export HF_HUB_OFFLINE=1
WHO=chaewon
BOARD=ops/gpu_board.log
P=/nfs/team/vlm-proximity/processed
I=$P/isaac_v46
CK=/nfs/team/vlm-proximity/checkpoints
B8=Qwen/Qwen3-VL-8B-Instruct
SATM=$CK/lora_satmixfull_q3vl8b_r16_lr1e-4/merged
EVI="python eval/isaac_eval.py --trust_remote_code"
O8="--rank 16 --lr 1e-4 --epochs 5 --bs 4 --grad_accum 4"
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

isaac_lora() {  # isaac_lora <실험이름> <기본모델> <데이터> <옵션...>
  local EXP=$1 BASE=$2 DATA=$3; shift 3
  have "$DATA" || return 0
  source .venv-train/bin/activate
  job "${EXP}_train" python train/train_lora.py --model "$BASE" --data "$DATA" "$@" --out "$CK/$EXP"
  have "$CK/$EXP/final" && \
    job "${EXP}_merge" python train/merge_lora.py --base "$BASE" --adapter "$CK/$EXP/final" --out "$CK/$EXP/merged"
  deactivate
  if have "$CK/$EXP/merged"; then
    source .venv-infer/bin/activate
    job "isaac_$EXP" $EVI --model "$CK/$EXP/merged" --tag "$EXP" --run_name isaac_v1
    deactivate
  fi
}

log "START run_p1_8b"

# 0) 기준선: 기본 8B 제로샷
source .venv-infer/bin/activate
job "isaac_Qwen3-VL-8B-Instruct" $EVI --model $B8 --tag Qwen3-VL-8B-Instruct --run_name isaac_v1
deactivate

# A) 기본 8B → Isaac: 105장(핵심) → 시드 반복 → 규모별
isaac_lora isaac_n105_q3vl8b_r16_lr1e-4    $B8 $I/train_n105 $O8
isaac_lora isaac_n105_q3vl8b_r16_lr1e-4_s1 $B8 $I/train_n105 $O8 --seed 1
isaac_lora isaac_n105_q3vl8b_r16_lr1e-4_s2 $B8 $I/train_n105 $O8 --seed 2
isaac_lora isaac_n50_q3vl8b_r16_lr1e-4     $B8 $I/train_n50  $O8
isaac_lora isaac_n25_q3vl8b_r16_lr1e-4     $B8 $I/train_n25  $O8

# B) SAT 형식 섞기 8B → Isaac 이어 학습 (시드 2개)
if have $SATM; then
  isaac_lora isaac_n105_from_satmix8b    $SATM $I/train_n105 $O8
  isaac_lora isaac_n105_from_satmix8b_s1 $SATM $I/train_n105 $O8 --seed 1
fi

log "DONE  run_p1_8b"
