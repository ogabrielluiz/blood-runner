#!/bin/bash
# Get the compiler into this folder, test and build. Its cache goes to ~/.cache/blood.
set -euo pipefail
cd "$(dirname "$0")"

version=0.0.25
digest=d480f13c805a11a829297fd5dcc9cb0cef71fbcbbacae87725dd3edaabdbe566
if [[ "$(uname -s)-$(uname -m)" != Darwin-arm64 ]]; then
    echo "This build uses Apple Accelerate and CoreFoundation on macOS arm64." >&2
    exit 1
fi
blood="$PWD/.tools/blood/blood"
if [[ ! -x "$blood" ]]; then
    mkdir -p .tools
    stage="$(mktemp -d .tools/install.XXXXXXXX)"
    trap 'rm -rf -- "$stage"' EXIT
    archive="blood-$version-macos-arm64.tar.gz"
    curl --proto '=https' --fail --show-error --location --retry 3 \
        "https://github.com/anomalyco/blood/releases/download/v$version/$archive" -o "$stage/$archive"
    printf '%s  %s\n' "$digest" "$stage/$archive" | shasum -a 256 -c -
    mkdir "$stage/toolchain"
    tar -xzf "$stage/$archive" -C "$stage/toolchain"
    if [[ -e .tools/blood ]]; then
        echo "Incomplete compiler installation at .tools/blood" >&2
        exit 1
    fi
    mv "$stage/toolchain" .tools/blood
fi
"$blood" --version
"$blood" pkg fetch
"$blood" check --frozen
"$blood" lint --frozen
# The small Qwen4 of the tests takes more than 1 GB, so only three tests run at once, or one on a
# Mac with 8 GB, unless BLOOD_JOBS says otherwise. The slowest ones take 20 seconds on a fast Mac.
jobs=3
if (( $(sysctl -n hw.memsize) <= 8 << 30 )); then jobs=1; fi
jobs="${BLOOD_JOBS:-$jobs}"
if ! BLOOD_JOBS="$jobs" "$blood" test --frozen --release --timeout 600; then
    echo "Some tests failed. The larger ones need a few GB of the GPU's memory." >&2
    echo "If another program keeps a model there, quit it and run this again." >&2
    if (( jobs > 1 )); then
        echo "BLOOD_JOBS=1 ./build.sh runs one test at a time and needs less memory." >&2
    fi
    exit 1
fi
"$blood" build --frozen --release -o blood-runner
