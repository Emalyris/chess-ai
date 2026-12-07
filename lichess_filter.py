# ─────────────────────────────────────────────────────────────────
# WHAT THIS FILE DOES:
# Lichess publishes every rated game, one huge file per month (tens of
# GB). We do NOT want all of it — only games between STRONG players, at
# a slow enough time control to be real chess, that ended in a WIN.
#
# This script reads games from a stream (stdin), keeps only those, and
# stops as soon as it has enough. Used with a download pipe it never
# saves the giant file at all:
#
#   wget -qO- https://database.lichess.org/standard/lichess_db_standard_rated_2024-01.pgn.zst \
#     | zstd -dc | python lichess_filter.py --min-elo 2200 --keep 100000 --out data/pgn/lichess_elite.pgn
#
# It only looks at the text headers (fast) — it does not replay moves.
# ─────────────────────────────────────────────────────────────────

import argparse
import re
import sys

HEADER = re.compile(r'^\[(\w+) "(.*)"\]')


def read_games(stream):
    """Yields each game as (headers dict, full text) by splitting on the '[Event' line."""
    lines, headers = [], {}
    for line in stream:
        if line.startswith("[Event ") and lines:
            yield headers, "".join(lines)
            lines, headers = [], {}
        match = HEADER.match(line)
        if match:
            headers[match.group(1)] = match.group(2)
        lines.append(line)
    if lines:
        yield headers, "".join(lines)


def is_wanted(headers, min_elo, min_seconds, decisive_only):
    """True if both players are strong, the clock was slow enough, and (optionally) someone won."""
    try:
        weaker = min(int(headers.get("WhiteElo", "0")), int(headers.get("BlackElo", "0")))
        base_seconds = int(headers.get("TimeControl", "0+0").split("+")[0])
    except ValueError:
        return False
    if weaker < min_elo or base_seconds < min_seconds:
        return False
    if decisive_only and headers.get("Result") not in ("1-0", "0-1"):
        return False
    return headers.get("Termination", "Normal") == "Normal"  # skip games lost on time or abandoned


def main():
    parser = argparse.ArgumentParser(description="Keep only strong, decisive Lichess games from a PGN stream.")
    parser.add_argument("--min-elo", type=int, default=2200, help="Both players must be rated at least this.")
    parser.add_argument("--min-seconds", type=int, default=180, help="Starting clock (3 min = blitz and slower).")
    parser.add_argument("--keep", type=int, default=100_000, help="Stop after this many games.")
    parser.add_argument("--include-draws", action="store_true", help="Keep draws too (default: wins only).")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    kept = seen = 0
    with open(args.out, "w", encoding="utf-8") as out:
        for headers, text in read_games(sys.stdin):
            seen += 1
            if is_wanted(headers, args.min_elo, args.min_seconds, not args.include_draws):
                out.write(text)
                kept += 1
                if kept % 10_000 == 0:
                    print(f"kept {kept:,} of {seen:,} scanned", flush=True)
                if kept >= args.keep:
                    break
    print(f"Done: kept {kept:,} games out of {seen:,} scanned -> {args.out}")


if __name__ == "__main__":
    main()
