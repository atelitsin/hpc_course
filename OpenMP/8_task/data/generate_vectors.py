"""Generate reproducible input files for task8."""
import argparse
import random
from pathlib import Path

# Each sweep changes one parameter and keeps the other fixed.
PAIR_COUNTS = (1_000, 10_000, 50_000, 100_000)
VECTOR_LENGTHS = (8, 32, 128, 512, 2048, 4096, 8192)
FIXED_LENGTH = 32
FIXED_PAIRS = 10_000
DATA_DIR = Path(__file__).resolve().parent


def sweeps():
    for count in PAIR_COUNTS:
        yield "pair_count", count, FIXED_LENGTH
    for length in VECTOR_LENGTHS:
        yield "vector_length", FIXED_PAIRS, length


def input_path(count, length):
    return DATA_DIR / f"pairs_{count}_length_{length}.txt"


def generate(count, length, seed):
    rng = random.Random(seed)
    values = tuple(map(str, range(-100, 101)))
    path = input_path(count, length)
    with path.open("w", encoding="ascii") as stream:
        for _ in range(count):
            first = " ".join(rng.choices(values, k=length))
            second = " ".join(rng.choices(values, k=length))
            stream.write(f"{length}\n{first}\n{second}\n")
    print(f"{path.name}: {path.stat().st_size:,} bytes")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=8)
    args = parser.parse_args()
    for count, length in sorted({(count, length) for _, count, length in sweeps()}):
        generate(count, length, args.seed)


if __name__ == "__main__":
    main()
