#!/usr/bin/env bash
set -euo pipefail
if [ "$#" -ne 3 ]; then
  echo "usage: bash lookup.sh BIN_DIR GGUF OUTPUT_DIR" >&2
  exit 2
fi
bin="$(realpath "$1")"
model="$(realpath "$2")"
mkdir -p "$3"
cd "$3"
cat > repeat.txt <<'TXT'
Continue the repeated labels verbatim with no explanation.
Label pattern: temperature pressure voltage current temperature pressure voltage current temperature pressure voltage current temperature pressure voltage current temperature pressure voltage current
Next labels: temperature pressure voltage current temperature pressure
TXT
cat > plain.txt <<'TXT'
Explain why a bounded queue is useful when a process reads a file faster than it can parse the records. Give a concise answer with a practical example.
TXT
for run in 1 2 3; do
  drafts=(0 8)
  if [ "$run" -eq 2 ]; then drafts=(8 0); fi
  for prompt in repeat plain; do
    for n in "${drafts[@]}"; do
      LLAMA_LOOKUP_TOKEN_IDS="$prompt-$run-$n.ids" "$bin/llama-lookup" -m "$model" -f "$prompt.txt" -c 512 -t 3 -ngl 0 \
        -n 48 --temp 0 --seed 42 -fa off --spec-draft-n-max "$n" \
        >"$prompt-$run-$n.txt" 2>"$prompt-$run-$n.log"
    done
  done
done

