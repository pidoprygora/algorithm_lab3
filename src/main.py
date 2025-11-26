from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
import io
from typing import Dict, Tuple

from .bloom import BloomFilter, CountingBloomFilter


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Bloom filter CLI")
    p.add_argument("--input", help="Path to input file with operations")
    p.add_argument("--n", type=int, default=1_000_000, help="Expected max number of elements (default: 1e6)")
    p.add_argument("--p", type=float, default=0.01, help="Target false positive rate (default: 0.01)")
    p.add_argument("--counting", choices=["auto", "on", "off"], default="auto", help="Counting Bloom filter mode")
    p.add_argument("--output", help="Optional file to write Y/N results for '?' operations")
    p.add_argument("--quiet", action="store_true", help="Do not print Y/N to stdout (still writes to --output if set)")
    p.add_argument("--interactive", action="store_true", help="Interactive mode: type operations; lines are appended to file")
    p.add_argument("--words-file", action="store_true", help="Interactive mode stores only words (no '+/-/?').")
    return p.parse_args()


def file_has_remove(path: Path) -> bool:
    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "#":
                break
            op = line[0]
            if op == "-":
                return True
    return False


def process_file(path: Path, bf, out_stream) -> Dict[str, Tuple[int, int]]:
    # returns op -> (count, total_ns)
    stats: Dict[str, Tuple[int, int]] = {"+": (0, 0), "?": (0, 0), "-": (0, 0)}

    with path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            if line == "#":
                break
            op = line[0]
            try:
                _, word = line.split(maxsplit=1)
            except ValueError:
                # If word is missing, skip
                continue

            start = time.perf_counter_ns()
            if op == "+":
                bf.add(word)
            elif op == "?":
                res = bf.contains(word)
            elif op == "-":
                # BloomFilter (non-counting) will raise if remove is not supported
                try:
                    bf.remove(word)
                except NotImplementedError:
                    # Ignore remove for non-counting filter
                    pass
            else:
                # Unknown op — ignore
                continue
            end = time.perf_counter_ns()

            count, total = stats[op]
            total += (end - start)
            count += 1
            stats[op] = (count, total)

            if op == "?":
                if res:
                    if out_stream is not None:
                        print("Y", file=out_stream)
                    else:
                        print("Y")
                else:
                    if out_stream is not None:
                        print("N", file=out_stream)
                    else:
                        print("N")

    return stats


def _load_words(path: Path) -> set:
    words = set()
    if path.exists():
        with path.open("r", encoding="utf-8") as f:
            for raw in f:
                w = raw.strip()
                if w:
                    words.add(w)
    return words


def _save_words(path: Path, words: set) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for w in sorted(words):
            f.write(w + "\n")


def interactive_loop_words(path: Path, bf) -> Dict[str, Tuple[int, int]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    current = _load_words(path)
    # preload into filter
    for w in current:
        bf.add(w)

    stats: Dict[str, Tuple[int, int]] = {"+": (0, 0), "?": (0, 0), "-": (0, 0)}

    print("Interactive words-only mode. Type:")
    print("  word      -> add word and save to file")
    print("  + word    -> add word")
    print("  - word    -> remove word and update file")
    print("  ? word    -> membership check")
    print("  # | exit  -> finish")

    while True:
        try:
            line = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not line:
            continue
        if line in {"#", "exit", "quit"}:
            break

        if line[0] in "+?-":
            op = line[0]
            try:
                word = line.split(maxsplit=1)[1]
            except IndexError:
                print("Please provide a word after the operation symbol.")
                continue
        else:
            op, word = "+", line

        start = time.perf_counter_ns()
        if op == "+":
            if word not in current:
                current.add(word)
                bf.add(word)
                _save_words(path, current)
            res_out = None
        elif op == "?":
            res_out = bf.contains(word)
        elif op == "-":
            if word in current:
                current.remove(word)
                _save_words(path, current)
            try:
                bf.remove(word)
            except NotImplementedError:
                # no-op for non-counting
                pass
            res_out = None
        else:
            continue
        end = time.perf_counter_ns()

        count, total = stats[op]
        stats[op] = (count + 1, total + (end - start))

        if op == "?":
            print("Y" if res_out else "N")
        elif op == "+":
            print("added")
        elif op == "-":
            print("removed")

    return stats


def interactive_loop(path: Path, bf) -> Dict[str, Tuple[int, int]]:
    path.parent.mkdir(parents=True, exist_ok=True)
    stats: Dict[str, Tuple[int, int]] = {"+": (0, 0), "?": (0, 0), "-": (0, 0)}

    print("Interactive mode. Type words or operations. Examples:")
    print("  apple        -> add 'apple'")
    print("  ? apple      -> membership check")
    print("  - apple      -> remove (only in counting filter)")
    print("  # | exit     -> finish")

    with path.open("a", encoding="utf-8") as f:
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not line:
                continue
            if line in {"#", "exit", "quit"}:
                break

            if line[0] in "+?-":
                op = line[0]
                try:
                    word = line.split(maxsplit=1)[1]
                except IndexError:
                    print("Please provide a word after the operation symbol.")
                    continue
            else:
                op, word = "+", line

            # append to file
            f.write(f"{op} {word}\n")
            f.flush()

            start = time.perf_counter_ns()
            if op == "+":
                bf.add(word)
                res_out = None
            elif op == "?":
                res_out = bf.contains(word)
            elif op == "-":
                try:
                    bf.remove(word)
                    res_out = None
                except NotImplementedError:
                    print("Removal not supported without counting filter.")
                    res_out = None
            else:
                continue
            end = time.perf_counter_ns()

            count, total = stats[op]
            stats[op] = (count + 1, total + (end - start))

            if op == "?":
                print("Y" if res_out else "N")
            elif op == "+":
                print("added")
            elif op == "-":
                print("removed")

    return stats


def main() -> None:
    args = parse_args()
    # Validate input path depending on mode
    if args.interactive:
        default_name = "interactive_words.txt" if args.words_file else "interactive_ops.txt"
        input_path = Path(args.input) if args.input else Path(f"data/{default_name}")
    else:
        if not args.input:
            print("--input is required in non-interactive mode", file=sys.stderr)
            sys.exit(2)
        input_path = Path(args.input)
        if not input_path.exists():
            print(f"Input file not found: {input_path}", file=sys.stderr)
            sys.exit(2)

    # Determine whether to use counting filter
    use_counting = False
    if args.counting == "on":
        use_counting = True
    elif args.counting == "auto":
        use_counting = (file_has_remove(input_path) if not args.interactive else True)

    if use_counting:
        bf = CountingBloomFilter(args.n, args.p)
    else:
        bf = BloomFilter(args.n, args.p)

    if args.interactive:
        stats = interactive_loop_words(input_path, bf) if args.words_file else interactive_loop(input_path, bf)
        out_stream = None
    else:
        out_stream = open(args.output, "w", encoding="utf-8") if args.output else None
        # If quiet and no output, send to a sink to suppress stdout
        stream_for_results = out_stream if out_stream is not None else (io.StringIO() if args.quiet else None)
        stats = process_file(input_path, bf, stream_for_results)
        if out_stream is not None:
            out_stream.close()

    # Print timing summary
    def avg_ns_to_us(count: int, total_ns: int) -> float:
        return 0.0 if count == 0 else (total_ns / count) / 1000.0

    total_ops = sum(c for c, _ in stats.values())
    total_ns = sum(t for _, t in stats.values())

    print("\n=== Timing (avg microseconds) ===")
    for op in ["+", "?", "-"]:
        c, t = stats[op]
        print(f"op '{op}': count={c}, avg={avg_ns_to_us(c, t):.3f} µs")
    print(f"total: count={total_ops}, avg={avg_ns_to_us(total_ops, total_ns):.3f} µs")
    print(f"filter: {'CountingBloomFilter' if use_counting else 'BloomFilter'}, m≈bits={getattr(bf, 'm', '?')}, k={getattr(bf, 'k', '?')}, memory≈{getattr(bf, 'memory_bytes', 0)} bytes")


if __name__ == "__main__":
    main()


