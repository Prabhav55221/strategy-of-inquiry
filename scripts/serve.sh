#!/bin/bash
# Start vLLM for a base model and/or LoRA adapters and wait until it is ready.
#   scripts/serve.sh --model qwen3-8b                          # base model under its registry name
#   scripts/serve.sh --model qwen3-8b --adapter soi=PATH       # base model plus a LoRA adapter
#   scripts/serve.sh --adapter soi=PATH --adapter sft=PATH     # adapters only; base read from adapter_config.json
#   scripts/serve.sh --repo ORG/NAME --name NAME               # any Hugging Face model under a chosen served name
# Can also be sourced: `source scripts/serve.sh; start_server --model qwen3-8b` sets VLLM_PID, PORT, BASE_URL, FAMILY
# and kills the server when the calling script exits.
# Env: PORT, VLLM_BIN (default vllm), ROPE_SCALING=yarn131k (base models), STRUCTURED_OUTPUTS=0|1 (default 1 with adapters),
#      WAIT_SECONDS (default 1200).

SERVE_REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REGISTRY="$SERVE_REPO_ROOT/agents/model_registry.py"

start_server() {
    local model="" adapters=() spec repo="" name_override=""
    while (( $# )); do
        case "$1" in
            --model) model="$2"; shift 2 ;;
            --adapter) adapters+=("$2"); shift 2 ;;
            --repo) repo="$2"; shift 2 ;;
            --name) name_override="$2"; shift 2 ;;
            *) echo "ERROR: unknown argument $1" >&2; return 1 ;;
        esac
    done
    [[ -n "$model" || -n "$repo" || ${#adapters[@]} -gt 0 ]] || { echo "ERROR: give --model, --repo or --adapter." >&2; return 1; }

    local vllm_bin="${VLLM_BIN:-vllm}"
    command -v "$vllm_bin" > /dev/null || { echo "ERROR: $vllm_bin not found." >&2; return 1; }

    local hf_repo="" lora_args=() lora_rank=0 name path config rank base
    local HF_REPO PORT_REGISTRY TP_SIZE TRUST_REMOTE_CODE
    if [[ -n "$model" ]]; then
        eval "$(python3 "$REGISTRY" "$model" | sed 's/^PORT=/PORT_REGISTRY=/')"
        hf_repo="$HF_REPO"
        PORT="${PORT:-$PORT_REGISTRY}"
    fi
    if [[ -n "$repo" ]]; then
        hf_repo="$repo"
    fi
    if (( ${#adapters[@]} )); then
        local modules=()
        for spec in "${adapters[@]}"; do
            name="${spec%%=*}"; path="${spec#*=}"
            [[ "$name" =~ ^[A-Za-z0-9._-]+$ && "$spec" == *=* ]] || { echo "ERROR: --adapter needs NAME=PATH (name: letters, digits, . _ -)." >&2; return 1; }
            config="$path/adapter_config.json"
            [[ -f "$config" ]] || { echo "ERROR: missing $config" >&2; return 1; }
            read -r base rank < <(python3 -c "import json,sys; c=json.load(open(sys.argv[1])); print(c['base_model_name_or_path'], c['r'])" "$config")
            [[ -z "$hf_repo" ]] && hf_repo="$base"
            [[ "$base" == "$hf_repo" ]] || { echo "ERROR: adapter $name is for $base, not $hf_repo." >&2; return 1; }
            (( rank > lora_rank )) && lora_rank="$rank"
            modules+=("$name=$path")
        done
        lora_args=(--enable-lora --max-lora-rank "$lora_rank" --lora-modules "${modules[@]}")
    fi
    PORT="${PORT:-8000}"

    local info
    if info="$(python3 "$REGISTRY" --repo "$hf_repo" 2> /dev/null)"; then
        eval "$info"
    else
        FAMILY=qwen3; SERVE_ARGS=()
    fi
    local family_args=(${SERVE_ARGS[@]+"${SERVE_ARGS[@]}"})
    local extra=()
    if [[ ${#adapters[@]} -eq 0 ]]; then
        [[ "$FAMILY" == "qwen3" && "${ROPE_SCALING:-}" != "yarn131k" ]] && family_args=()
    fi
    if [[ -n "$model" && ${#adapters[@]} -eq 0 ]]; then
        [[ "$TRUST_REMOTE_CODE" == "1" && " ${family_args[*]-} " != *" --trust-remote-code "* ]] && extra+=(--trust-remote-code)
        extra+=(--tensor-parallel-size "$TP_SIZE")
    fi
    [[ -n "$model" ]] && extra+=(--served-model-name "$model")
    [[ -n "$name_override" ]] && extra+=(--served-model-name "$name_override")
    if [[ ${#adapters[@]} -gt 0 && "${STRUCTURED_OUTPUTS:-1}" == "1" ]]; then
        extra+=(--structured-outputs-config.backend=xgrammar)
    fi
    BASE_URL="http://localhost:$PORT/v1"
    export FAMILY PORT BASE_URL

    echo "serving $hf_repo (family $FAMILY) on port $PORT; adapters: ${adapters[*]:-none}"
    "$vllm_bin" serve "$hf_repo" --port "$PORT" --generation-config vllm \
        ${lora_args[@]+"${lora_args[@]}"} ${extra[@]+"${extra[@]}"} ${family_args[@]+"${family_args[@]}"} &
    VLLM_PID=$!
    trap 'kill "$VLLM_PID" 2>/dev/null || true' EXIT

    local waited=0
    until curl -fsS "$BASE_URL/models" > /dev/null 2>&1; do
        if ! kill -0 "$VLLM_PID" 2>/dev/null; then
            echo "ERROR: vLLM exited during startup." >&2
            wait "$VLLM_PID" || true
            return 1
        fi
        sleep 5
        waited=$((waited + 5))
        if (( waited >= ${WAIT_SECONDS:-1200} )); then
            echo "ERROR: vLLM not ready after ${WAIT_SECONDS:-1200}s." >&2
            return 1
        fi
    done
    echo "vLLM ready after ${waited}s at $BASE_URL (pid $VLLM_PID)"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    set -euo pipefail
    start_server "$@"
    wait "$VLLM_PID"
fi
