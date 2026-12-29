#!/bin/bash
# Download the Qwen4 35B checkpoint (32 GB) to where the qwen4 preset looks for it.
# Run it again to go on after an interruption, or to check the files.
set -euo pipefail
revision=b068eeccbecff93347583944ec4d42bca763b8ce
name=Qwen4-35B-A3B-UD-IQ4_XS
folder="$HOME/Models/$name"
mkdir -p "$folder"
# Two downloads would write to the same file. macOS frees the lock when this ends.
exec 9< "$folder"
if ! lockf -s -t 0 9; then
    echo "Another download to $folder is still running." >&2
    exit 1
fi
while read -r part size digest; do
    file="$folder/$name-$part.gguf"
    from="$file"
    if [[ ! -e "$file" ]]; then
        from="$file.part"
        touch "$from"
        if (($(wc -c < "$from") < size)); then
            curl --proto '=https' --fail --show-error --location --retry 5 --continue-at - \
                "https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/resolve/$revision/UD-IQ4_XS/$name-$part.gguf" \
                -o "$from"
        fi
    fi
    echo "Checking $from"
    if [[ "$(openssl dgst -sha256 -r "$from" | cut -d ' ' -f 1)" != "$digest" ]]; then
        echo "This file is damaged or another version. Delete it and run this again." >&2
        exit 1
    fi
    if [[ "$from" != "$file" ]]; then mv -n "$from" "$file"; fi
done <<'EOL'
00001-of-00002 20516282464 9ac1d6d207656af457571f7acd06896f0af1a71c40cd14ea1c99d2c1d2bd1832
00002-of-00002 11520258240 419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4
EOL
echo "Ready in $folder"
