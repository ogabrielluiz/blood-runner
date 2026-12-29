#!/bin/bash
# Optional small GGUF checkpoint. Leave an existing file untouched.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p models
file=Qwen3-0.6B-Q4_K_M.gguf
digest=ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a
revision=50968a4468ef4233ed78cd7c3de230dd1d61a56b
if [[ ! -e "models/$file" ]]; then
    tmp="$(mktemp models/download.XXXXXXXX)"
    trap 'rm -f -- "$tmp"' EXIT
    curl --proto '=https' --fail --show-error --location --retry 3 \
        "https://huggingface.co/unsloth/Qwen3-0.6B-GGUF/resolve/$revision/$file?download=true" -o "$tmp"
    printf '%s  %s\n' "$digest" "$tmp" | shasum -a 256 -c -
    mv -n "$tmp" "models/$file"
fi
if ! printf '%s  %s\n' "$digest" "models/$file" | shasum -a 256 -c -; then
    echo "models/$file is damaged. Delete it and run this again." >&2
    exit 1
fi
