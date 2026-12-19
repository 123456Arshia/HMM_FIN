"""Independently score the two-state experiment and audit the archived CSV files."""

import argparse
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from pathlib import Path

ARCHIVE = Path(__file__).resolve().parents[1] / "results"
SUMMARY = "source,assumed,horizon,sequences,origins,brier,baseline,gain,mcse"
TRANSITIONS = {"persistent": (0.09, 0.88), "fast": (0.39, 0.48)}
HORIZONS = (1, 5, 20)
LENGTH, REPLICATES = 256, 256
ORIGINS = LENGTH - max(HORIZONS)
BASELINE = 3 / 7
TOLERANCE = 1e-12
EXAMPLE = "000100011011110010000111"
# Include even the trailing symbols never used for forecasting. Normalise CRLF on read.
SEQUENCES_SHA256 = "1b7fef0b529c6056578cf2b00936ab58a78bea9da8937a6d8a60e8372df6fdb3"


def rows(path, header, count):
    with path.open(encoding="ascii", newline="") as f:
        reader = csv.reader(f, strict=True)
        fields = header.split(",")
        if next(reader, []) != fields:
            raise ValueError(f"{path} has an unexpected header")
        data = list(reader)
    if len(data) != count or any(len(row) != len(fields) for row in data):
        raise ValueError(f"{path} requires {count} rows of {len(fields)} fields")
    return data


def verify(location, row, expected):
    for field, (raw, target) in enumerate(zip(row, expected, strict=True), 1):
        if isinstance(target, float):
            value = float(raw)
            if math.isfinite(value) and abs(value - target) <= TOLERANCE:
                continue
        elif raw == str(target):
            continue
        raise ValueError(f"{location}, field {field} got {raw!r}, expected {target}")


def filtered(symbols, assumed):
    """Scalar Bayes updates for P(state=1 | symbols to date)."""
    a, b = TRANSITIONS[assumed]
    prior = 0.4
    for symbol in symbols:
        e0, e1 = (23, 73) if symbol == "1" else (77, 27)
        posterior = e1 * prior / (e1 * prior + e0 * (1 - prior))
        yield posterior
        prior = a * (1 - posterior) + b * posterior


def brier(probabilities, outcomes):
    return math.fsum((p - int(y)) ** 2 for p, y in zip(probabilities, outcomes, strict=True)) / ORIGINS


def score_sequences(folder):
    path = folder / "sequences.csv"
    sequences = rows(path, "source,seed,states,symbols", 2 * REPLICATES)
    if hashlib.sha256(path.read_text(encoding="ascii").encode("ascii")).hexdigest() != SEQUENCES_SHA256:
        raise ValueError(f"{path} differs from the reference draws")
    scores = rows(folder / "scores.csv", "source,assumed,seed,horizon,brier,baseline",
                  3 * REPLICATES * len(HORIZONS))
    groups = defaultdict(list)
    index = 0
    for source, seed, states, symbols in sequences:
        for assumed in ("persistent", "fast") if source == "fast" else ("persistent",):
            posterior = list(filtered(symbols[:ORIGINS], assumed))
            a, b = TRANSITIONS[assumed]
            for horizon in HORIZONS:
                # The transition has fixed point 3/7 and second eigenvalue b - a.
                decay = (b - a) ** horizon
                forecasts = (BASELINE + (p - BASELINE) * decay for p in posterior)
                outcomes = states[horizon:horizon + ORIGINS]
                score = brier(forecasts, outcomes)
                baseline = brier([BASELINE] * ORIGINS, outcomes)
                verify(f"scores.csv row {index + 2}", scores[index],
                       (source, assumed, seed, horizon, score, baseline))
                index += 1
                groups[source, assumed, horizon].append((score, baseline))
    return groups


def verify_path(symbols, path):
    """Integer products in percent units preserve ties among optimal paths."""
    best = (60, 40)
    actual = best[path[0]]
    transitions = ((91, 9), (12, 88))
    for t, (symbol, state) in enumerate(zip(symbols, path, strict=True)):
        if t:
            best = tuple(max(best[i] * transitions[i][j] for i in (0, 1)) for j in (0, 1))
            actual *= transitions[path[t - 1]][state]
        emission = (23, 73) if symbol == "1" else (77, 27)
        best = (best[0] * emission[0], best[1] * emission[1])
        actual *= emission[state]
    if actual != max(best):
        raise ValueError(f"trace.csv suboptimal Viterbi path at prefix {len(path)}")


def check_trace(folder):
    n = len(EXAMPLE)
    trace = rows(folder / "trace.csv", "prefix,time,symbol,filter,smooth,viterbi,next", n * (n + 1) // 2)
    a, b = TRANSITIONS["persistent"]
    index = 0
    for length in range(1, n + 1):
        prefix = EXAMPLE[:length]
        forward = list(filtered(prefix, "persistent"))
        prediction = [a * (1 - p) + b * p for p in forward]
        smooth = forward.copy()
        # Condition on each possible next state, then mix using its smoothed probability.
        for i in reversed(range(length - 1)):
            q, r = smooth[i + 1], prediction[i]
            smooth[i] *= b * q / r + (1 - b) * (1 - q) / (1 - r)
        path = []
        for i, symbol in enumerate(prefix):
            row = trace[index]
            if row[5] not in ("0", "1"):
                raise ValueError(f"trace.csv row {index + 2} has an invalid state")
            path.append(int(row[5]))
            verify(f"trace.csv row {index + 2}", row,
                   (length, i + 1, symbol, forward[i], smooth[i], path[-1], prediction[i]))
            index += 1
        verify_path(prefix, path)


def summarise(groups):
    for key, pairs in groups.items():
        scores, baselines = zip(*pairs)
        gains = [baseline - score for score, baseline in pairs]
        # The sampling unit is a complete sequence. Forecast origins can overlap.
        mcse = statistics.stdev(gains) / math.sqrt(len(gains))
        yield (*key, len(pairs), ORIGINS, statistics.fmean(scores), statistics.fmean(baselines),
               statistics.fmean(gains), mcse)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="verify the archived summary without writing")
    parser.add_argument("--input", type=Path, help="also verify a regenerated experiment directory")
    args = parser.parse_args()
    if args.input and not args.check:
        parser.error("--input requires --check")
    summary = ARCHIVE / "summary.csv"
    for folder in [ARCHIVE] + ([args.input] if args.input else []):
        check_trace(folder)
        estimates = list(summarise(score_sequences(folder)))
        if args.check:
            archived = rows(summary, SUMMARY, len(estimates))
            for i, expected in enumerate(estimates):
                verify(f"summary.csv row {i + 2}", archived[i], expected)
        else:
            with summary.open("w", encoding="ascii", newline="") as f:
                writer = csv.writer(f, lineterminator="\n")
                writer.writerow(SUMMARY.split(","))
                writer.writerows(estimates)
        print(f"Verified {folder} (512 sequences, 2304 scores, 300 trace rows).")
    print(f"{'Verified' if args.check else 'Wrote'} {summary}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, csv.Error, ValueError) as error:
        raise SystemExit(f"Audit failed: {error}") from error
