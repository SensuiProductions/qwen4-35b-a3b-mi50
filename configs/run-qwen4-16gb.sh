#!/usr/bin/env bash
# Example Strata engine launch command for Qwen4-35B-A3B (UD-Q4_K_M) on a single 16GB AMD MI50 (gfx906, 120W PPT cap).
# Replace STRATA_BIN and MODEL_DIR with your own paths.
# For the HTTP server (/v1, /metrics) and 0-VRAM CPU strata-vision sidecar, launch via Strata's
# `python -m serve.server --config ...` with `vision.gpu = false` and `--vision` appended to args.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STRATA_BIN="${STRATA_BIN:-./strata}"
MODEL_DIR="${MODEL_DIR:-/path/to/qwen4-35b-a3b-ud-q4_k_m}"
KV_TYPE="${KV_TYPE:-k8v4}"          # Use "int8" for strictly lossless KV
KV_RESIDENT="${KV_RESIDENT:-40960}"
PREFILL_CHUNK="${PREFILL_CHUNK:-4096}"  # Use 1024 to cap per-chunk decode stall under 2-slot mixed prefill/decode; 4096-8192 for max cold prefill
MTP_DIR="${MTP_DIR:-$MODEL_DIR/mtp-rt-nofold}"
TUNING_FILE="${STRATA_ROCBLAS_TUNING:-$SCRIPT_DIR/gfx906-rocblas-5.5.0.cd957402309.txt}"

TRUNK_GGUF="$MODEL_DIR/qwen4-35b-a3b-ud-q4_k_m-trunk40.gguf"
PLE_GGUF="$MODEL_DIR/Qwen4-35B-A3B-UD-Q4_K_M-00002-of-00002.gguf"
PACK_DIR="$MODEL_DIR/pack-trunk40"
EXPERT_PROFILE="$MODEL_DIR/expert-profile-40x256.bin"

for req in "$STRATA_BIN" "$TRUNK_GGUF" "$PLE_GGUF" "$EXPERT_PROFILE"; do
  if [[ ! -e "$req" ]]; then
    echo "ERROR: missing required file: $req" >&2
    exit 1
  fi
done
if [[ ! -d "$PACK_DIR" ]]; then
  echo "ERROR: missing pack directory: $PACK_DIR" >&2
  exit 1
fi

export STRATA_ROUTE_TAIL_SKIP="${STRATA_ROUTE_TAIL_SKIP:-0}"

# gfx906 prefill & Wave64 attention switches (ignored on stock builds without the full gfx906 patch)
export STRATA_HIP_PROMPT_F16="${STRATA_HIP_PROMPT_F16:-1}"
export STRATA_HIP_SMALL_N_GEMM="${STRATA_HIP_SMALL_N_GEMM:-1}"
export STRATA_I8B_KQUANT="${STRATA_I8B_KQUANT:-1}"
export STRATA_GFX906_ATTN_K8V4_V3="${STRATA_GFX906_ATTN_K8V4_V3:-1}"
export STRATA_GFX906_ATTN_K8V4_DOT2="${STRATA_GFX906_ATTN_K8V4_DOT2:-2}"
export STRATA_ATTN_MERGE_V2="${STRATA_ATTN_MERGE_V2:-1}"
export STRATA_GDN_HEAD="${STRATA_GDN_HEAD:-1}"
export STRATA_GDN_PP="${STRATA_GDN_PP:-2}"
export STRATA_GDN_NOY="${STRATA_GDN_NOY:-1}"
export STRATA_GDN_CONVL2="${STRATA_GDN_CONVL2:-2}"
export STRATA_HC_MIX_H16="${STRATA_HC_MIX_H16:-1}"
export STRATA_GDN_Z_H16="${STRATA_GDN_Z_H16:-1}"
export STRATA_PF_QKV_H16="${STRATA_PF_QKV_H16:-1}"
export STRATA_PF_BO_H16="${STRATA_PF_BO_H16:-1}"
export STRATA_PF_SHEXP_H16="${STRATA_PF_SHEXP_H16:-1}"
export STRATA_PF_LO_H16="${STRATA_PF_LO_H16:-1}"
export STRATA_QSA_PF_DOT2_GFX906="${STRATA_QSA_PF_DOT2_GFX906:-1}"
if [[ -f "$TUNING_FILE" ]]; then
  export STRATA_ROCBLAS_TUNING="$TUNING_FILE"
fi

SPEC_STEPS=4
EXTRA_ARGS=()
if [[ -d "$MTP_DIR" ]]; then
  EXTRA_ARGS+=(--mtp "$MTP_DIR")
else
  echo "WARN: $MTP_DIR not found; MTP disabled, falling back to --spec 2 lookup drafting." >&2
  SPEC_STEPS=2
fi

# Both --native and --native-dense-gguf point to the 40-layer trunk GGUF (split from shard 1)
# so routed experts and dense projections load directly from it; --ple-gguf points to shard 2
# which holds the 10.73 GiB Engram per-layer embedding table.
exec "$STRATA_BIN" \
  --pack "$PACK_DIR" \
  --native "$TRUNK_GGUF" \
  --native-dense-gguf "$TRUNK_GGUF" \
  --ple-gguf "$PLE_GGUF" \
  --expert-profile "$EXPERT_PROFILE" \
  --expert-cache auto \
  --max-context 262144 \
  --batch 2 \
  --prefill "$PREFILL_CHUNK" \
  --kv "$KV_TYPE" \
  --kv-resident "$KV_RESIDENT" \
  --ple-io direct \
  --vram-reserve-mib 512 \
  --conversation-cache-mib 3072 \
  --conversation-cache-min-tokens 1024 \
  --pool-affinity all \
  --pool-workers 0 \
  --pool-tasks 128 \
  --pcie-frac 0.2 \
  --spec "$SPEC_STEPS" \
  --spec-min-p 0.5 \
  --stop-eos \
  --serve \
  "${EXTRA_ARGS[@]}"
