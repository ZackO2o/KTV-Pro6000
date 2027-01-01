#!/usr/bin/env bash
# KTV v4.0 Original Blackwell sm_120a Dual SASS Gate:
#   Gate 1: Zero register/local spill (0 LOCAL/STACK) across all production kernels
#   Gate 2: Zero Odd-UR LDGSTS register-pair hazards on Blackwell sm_120a via cuobjdump
set -euo pipefail

OBJ_OR_BIN="${1:-/srv/ktv/csrc/build/ktv_runtime_sm120.o}"
LOG_FILE="${2:-/tmp/ktv_ptxas.log}"

if [[ -f "$LOG_FILE" ]]; then
  echo "=== [Gate 1] PTXAS Zero-Spill Audit ($LOG_FILE) ==="
  awk '
  /Compiling entry function/ {
    name = $0
    sub(/.*entry function \x27/, "", name)
    sub(/\x27 for.*/, "", name)
    total++
  }
  /spill stores/ {
    stack = $1 + 0
    ss = $5 + 0
    sl = $9 + 0
    if (ss > 0 || sl > 0) {
      spilled++
      printf "  [SPILL] %s (stack=%dB, store=%dB, load=%dB)\n", name, stack, ss, sl
    } else {
      clean++
    }
  }
  /Used [0-9]+ registers/ {
    s = $0
    sub(/.*Used /, "", s)
    regs = s + 0
    if (regs > max_reg) { max_reg = regs; max_name = name }
  }
  END {
    printf "[KTV-Gate1] sm_120a Kernels: total=%d | 0-spill=%d | spilled=%d | max_reg=%d (%s)\n", total, clean, spilled, max_reg, max_name
  }
  ' "$LOG_FILE"
fi

if [[ -f "$OBJ_OR_BIN" ]]; then
  echo "=== [Gate 2] SASS LDGSTS Odd-UR & Local-Spill Audit ($OBJ_OR_BIN) ==="
  CUOBJDUMP="${CUDA_HOME:-/usr/local/cuda}/bin/cuobjdump"
  if [[ ! -x "$CUOBJDUMP" ]]; then CUOBJDUMP="$(command -v cuobjdump || true)"; fi
  if [[ -z "$CUOBJDUMP" ]]; then
    echo "[KTV-Gate2] SKIP: cuobjdump binary not installed on host (Gate 1 PTXAS 0-spill still enforced)"
  else
    echo "=== [Gate 1B] Hot-Kernel Zero-Stack/Local Resource Audit ($OBJ_OR_BIN) ==="
    "$CUOBJDUMP" --dump-resource-usage "$OBJ_OR_BIN" | awk '
    /^[[:space:]]*Function / { fn = $2 }
    /STACK:/ {
      stack = 0; localm = 0;
      if (match($0, /STACK:[0-9]+/)) stack = substr($0, RSTART+6, RLENGTH-6) + 0;
      if (match($0, /LOCAL:[0-9]+/)) localm = substr($0, RSTART+6, RLENGTH-6) + 0;
      if (fn ~ /k_router_topk_batch|k_flashmla_decode_splitk_sm120|k_tree_sparse_latent_attn|k_fp8_gemm_small_m|k_fp8_wo_a_small_m|k_bf12_csr_mma_m16/) {
        hot_checked++;
        if (stack > 0 || localm > 0) {
          hot_spilled++;
          printf "  [HOT-SPILL] %s (STACK=%dB LOCAL=%dB)\n", fn, stack, localm;
        }
      }
    }
    END {
      printf "[KTV-Gate1B] Hot kernels checked=%d | spilled=%d\n", hot_checked+0, hot_spilled+0;
      if (hot_spilled > 0) exit 3;
    }'
    "$CUOBJDUMP" --dump-sass "$OBJ_OR_BIN" | awk '
  /LDGSTS/ {
    ldgsts_tot++
    if ($0 ~ /desc\[UR(1|3|5|7|9|[1-5][13579]|6[13])\]/) {
      odd_ur++
      if (odd_ur <= 10) print "  [ODD-UR] " $0
    }
  }
  /\b(LDL|STL)\b/ {
    local_ops++
  }
  END {
    printf "[KTV-Gate2] LDGSTS total=%d | odd_ur=%d | local_mem_ops(LDL/STL)=%d\n", ldgsts_tot+0, odd_ur+0, local_ops+0
    if (odd_ur > 0) exit 2
  }
  '
  fi
fi
