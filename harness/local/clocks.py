"""Run on an explicitly chosen dedicated GPU, restoring the supplied previous clock policy."""
import argparse
import os
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uuid", required=True)
    parser.add_argument("--mhz", type=int, required=True)
    parser.add_argument("--restore", required=True, help="unlocked or previous min,max MHz")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    cmd = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not cmd or not args.uuid.startswith("GPU-") or args.mhz <= 0:
        parser.error("provide GPU UUID, positive frequency and a command")
    restore = ["-rgc"]
    if args.restore != "unlocked":
        values = args.restore.split(",")
        if len(values) != 2 or not all(x.isdigit() for x in values) or not 0 < int(values[0]) <= int(values[1]):
            parser.error("--restore expects unlocked or a positive min,max range")
        restore = ["-lgc", args.restore]
    base = ["nvidia-smi", "-i", args.uuid]
    subprocess.run(base + ["-lgc", f"{args.mhz},{args.mhz}"], check=True)
    try:
        return subprocess.run(cmd, env={**os.environ, "CUDA_VISIBLE_DEVICES": args.uuid,
                                        "HARNESS_VERIFY_SM_MHZ": str(args.mhz)}).returncode
    finally:
        subprocess.run(base + restore, check=True)


if __name__ == "__main__":
    sys.exit(main())
