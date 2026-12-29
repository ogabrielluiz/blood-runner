"""Exercise Qwen4 GGUF validation without touching the original shards."""

import argparse
import json
import struct
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FIRST = "-00001-of-00002.gguf"
SECOND = "-00002-of-00002.gguf"


def inspect(exe, first, error=None):
    proc = subprocess.run(
        [exe, "--model", first, "--inspect", "--json"],
        text=True,
        capture_output=True,
        timeout=30,
        check=False,
    )
    if error is None:
        proc.check_returncode()
        return json.loads(proc.stdout)
    assert proc.returncode == 1 and error in proc.stderr, (proc.returncode, proc.stderr)
    return None


def fixture(src, dest, length):
    # Keep the descriptor prefix and the logical file size. All remaining
    # payload bytes are holes. These files are for --inspect only.
    with src.open("rb") as original, dest.open("xb") as out:
        out.write(original.read(length))
        out.truncate(src.stat().st_size)


def rejected(exe, first, target, key, offset, fmt, original, invalid, error):
    field = struct.pack("<Q", len(key)) + key.encode("ascii")
    with target.open("r+b") as table:
        pos = table.read(16 << 20).index(field) + len(field) + offset
        table.seek(pos)
        assert table.read(struct.calcsize(fmt)) == struct.pack(fmt, original)
        table.seek(pos)
        table.write(struct.pack(fmt, invalid))
        table.flush()
        try:
            inspect(exe, first, error)
        finally:
            table.seek(pos)
            table.write(struct.pack(fmt, original))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("first", type=Path, help="UD-IQ4_XS first shard")
    parser.add_argument("--bin", type=Path, default=ROOT / "blood-runner")
    args = parser.parse_args()
    exe, source = args.bin.resolve(), args.first.resolve()
    if not source.name.endswith(FIRST):
        parser.error(f"expected a file ending in {FIRST}")
    mate = source.with_name(source.name.removesuffix(FIRST) + SECOND)
    with tempfile.TemporaryDirectory() as work:
        first, second = (Path(work) / f"test{k}" for k in (FIRST, SECOND))
        fixture(source, first, 16 << 20)
        inspect(exe, first, "blood-runner:")
        fixture(mate, second, 4096)
        inspect(exe, second, "first shard")
        info = inspect(exe, first)
        assert info["architecture"] == "qwen4exp"
        assert info["parameters"] == 35037607040
        assert info["moe"]["experts_per_token"] == 8
        assert info["moe"]["stored_parameters"] == 56376690560
        assert info["moe"]["bytes_on_disk"] == 32036540704
        rejected(
            exe,
            first,
            first,
            "qwen4exp.expert_used_count",
            4,
            "<I",
            8,
            7,
            "expert_used_count",
        )
        rejected(
            exe,
            first,
            first,
            "qwen4exp.ple.head_offsets",
            16,
            "<Q",
            0,
            1,
            "PLE vocabulary",
        )
        rejected(
            exe,
            first,
            first,
            "blk.1.ffn_up_exps.weight",
            20,
            "<Q",
            256,
            255,
            "blood-runner:",
        )
        rejected(
            exe,
            first,
            first,
            "blk.40.nextn.eh_proj.weight",
            4,
            "16s",
            struct.pack("<2Q", 4096, 2048),
            struct.pack("<2Q", 2048, 4096),
            "wrong shape for blk.40.nextn.eh_proj.weight",
        )
        rejected(exe, first, second, "split.no", 4, "<H", 1, 0, "matching pair")
        rejected(
            exe,
            first,
            second,
            "per_layer_token_embd.weight",
            4,
            "<Q",
            128,
            96,
            "blood-runner:",
        )
        assert inspect(exe, first) == info
        with second.open("r+b") as f:
            f.truncate(4096)
        inspect(exe, first, "not complete")
    print(
        "Verified paired headers, missing and truncated shards, expert and PLE limits."
    )


if __name__ == "__main__":
    main()
