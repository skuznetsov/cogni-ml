#!/bin/bash
# Offline check. The reference receives the tokenized prompt only.
set -euo pipefail
reference_flash=0
if [[ $# == 3 && $3 == --reference-flash ]]; then
  reference_flash=1
elif [[ $# != 2 ]]; then
  echo "Usage: $0 MODEL.gguf PATH_TO_DORY2_REFERENCE [--reference-flash]" >&2
  exit 2
fi
root="$(cd "$(dirname "$0")/../.." && pwd)"
model="$1"
ref="$2"
safe="$root/scripts/run_safe.sh"
work="$(mktemp -d "${TMPDIR:-/tmp}/dory2-chat.XXXXXXXX")"
trap 'rm -f "$work"/{native,reference,chat.json} && rmdir "$work"' EXIT
export RUN_SAFE_PASSTHROUGH_STDIO=1

check_chat() {
  local name="$1" line prompt actual expected i
  local -a a b
  shift
  "$safe" "$root/build/dory2" 120 16384 --model "$model" --loops 2 --ctx 4096 \
    --greedy --no-thinking --tokens 32 --print-ids "$@" > "$work/native" 2>&1 || {
      tail -10 "$work/native" >&2
      return 1
    }
  line="$(grep '^prompt_ids=' "$work/native")"
  prompt="${line%% *}"
  actual="${line##* generated_ids=}"
  [[ "$prompt" =~ ^prompt_ids=[0-9]+(,[0-9]+)*$ && "$actual" =~ ^[0-9]+(,[0-9]+)*$ ]] || return 1
  "$safe" "$ref" 120 16384 --model "$model" --loops 2 --ids "${prompt#prompt_ids=}" \
    --flash "$reference_flash" --greedy 32 > "$work/reference" 2>&1 || {
      tail -10 "$work/reference" >&2
      return 1
    }
  if [[ "$reference_flash" == 1 ]] && ! LC_ALL=C grep -Eq '^llama_context: flash_attn[[:space:]]+=[[:space:]]+enabled$' "$work/reference"; then
    echo "The reference did not confirm Flash Attention" >&2
    return 1
  fi
  expected="$(LC_ALL=C sed -n 's/^generated_ids=//p' "$work/reference")"
  [[ "$expected" =~ ^[0-9]+(,[0-9]+)*$ ]] || return 1
  IFS=, read -r -a a <<< "$actual"
  IFS=, read -r -a b <<< "$expected"
  for ((i=0; i<${#a[@]} || i<${#b[@]}; ++i)); do
    if [[ "${a[i]:-end}" != "${b[i]:-end}" ]]; then
      echo "$name first_difference=$i native=${a[i]:-end} reference=${b[i]:-end}" >&2
      return 1
    fi
  done
  local -a input_ids
  IFS=, read -r -a input_ids <<< "${prompt#prompt_ids=}"
  echo "$name matched=${#a[@]} generated_ids=$actual prompt_tokens=${#input_ids[@]}"
}

cat > "$work/chat.json" <<'JSON'
[{"role":"user","content":"Remember the number 17."},{"role":"assistant","content":"I will remember 17."},{"role":"user","content":"Which number did I ask you to remember? Reply with the digits only."}]
JSON
check_chat english --chat --prompt 'What is the capital of France? Answer in one word.'
check_chat russian --chat --prompt 'Сколько будет 2 + 2? Ответь одной цифрой.'
check_chat code --chat --prompt 'What does Python print for print(6 * 7)? Reply with only the output.'
check_chat unicode --chat --prompt 'Repeat only this text exactly: café 😊 中文'
check_chat multi --messages "$work/chat.json"
check_chat explanation --chat --prompt 'Write one sentence about why the sky looks blue. Use at most 20 words.'

# Retrieve a value from the middle of a prompt spanning multiple GPU commands.
records=""
for ((i=0; i<72; ++i)); do
  printf -v row 'Record %02d has value %03d.\n' "$i" "$(((137 * i + 91) % 997))"
  records+="$row"
done
check_chat lookup --chat --prompt "${records}What is the value of record 37? Reply with the digits only."
