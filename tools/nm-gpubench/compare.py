#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compare nm-gpubench runs from two (or more) GPU stacks.

Each argument is LABEL=DIR, where DIR holds round_<k>.json files from remote_gpubench_runner.sh.
For each timed scenario it prints, per label, the median over rounds of the per-round p50/p95 for
GPU time and commit-to-completion wall time, the spread of the per-round p50 (min..max), and the
correctness results of every round. Standard library only.

    python3 tools/nm-gpubench/compare.py nm=out/runs/nm m2v=out/runs/m2v [--markdown]
"""
import argparse
import json
import statistics
import sys
from pathlib import Path


def load(directory):
    rounds = []
    for path in sorted(Path(directory).glob('round_*.json'), key=lambda p: int(p.stem.split('_')[1])):
        try:
            rounds.append(json.loads(path.read_text()))
        except (OSError, json.JSONDecodeError) as error:
            print(f'warning: skipping {path}: {error}', file=sys.stderr)
    if not rounds:
        sys.exit(f'no round_*.json in {directory}')
    return rounds


def metric(rounds, scenario, field, key):
    values = []
    for run in rounds:
        for entry in run.get('scenarios', []):
            if entry.get('name') == scenario and entry.get('timed') and isinstance(entry.get(field), dict):
                value = entry[field].get(key)
                if isinstance(value, (int, float)):
                    values.append(float(value))
    return values


def fmt(values):
    if not values:
        return 'n/a'
    median = statistics.median(values)
    return f'{median:.3f}' if len(values) == 1 else f'{median:.3f} ({min(values):.3f}..{max(values):.3f})'


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('runs', nargs='+', help='LABEL=DIR')
    parser.add_argument('--markdown', action='store_true', help='print Markdown tables')
    args = parser.parse_args()
    data = {}
    for item in args.runs:
        label, _, directory = item.partition('=')
        if not directory:
            sys.exit(f'expected LABEL=DIR, got {item}')
        data[label] = load(directory)

    first = next(iter(data.values()))[0]
    timed = [s['name'] for s in first['scenarios'] if s.get('timed')]
    names = [s['name'] for s in first['scenarios']]
    sep = ' | ' if args.markdown else '  '

    for label, rounds in data.items():
        device = rounds[0].get('device', {}).get('name', '?')
        env = rounds[0].get('env', {})
        print(f'{label}: {len(rounds)} rounds, device={device}, NM_GPU_TIMESTAMPS={env.get("NM_GPU_TIMESTAMPS")}, '
              f'iters={rounds[0].get("config", {}).get("iters")}')
    print()

    header = ['scenario', 'stack', 'gpu p50 ms (min..max of rounds)', 'gpu p95 ms', 'wall p50 ms', 'wall p95 ms',
              'gpu>0']
    rows = []
    for name in timed:
        for label, rounds in data.items():
            positive = [e.get('gpu_ms_positive_fraction') for r in rounds for e in r.get('scenarios', [])
                        if e.get('name') == name]
            positive = [p for p in positive if isinstance(p, (int, float))]
            rows.append([name, label, fmt(metric(rounds, name, 'gpu_ms', 'p50')),
                         fmt(metric(rounds, name, 'gpu_ms', 'p95')), fmt(metric(rounds, name, 'wall_ms', 'p50')),
                         fmt(metric(rounds, name, 'wall_ms', 'p95')),
                         f'{min(positive):.2f}' if positive else 'n/a'])
    print_table(header, rows, args.markdown, sep)
    print()

    header = ['scenario', 'stack', 'pass rounds', 'worst wrong px', 'detail (worst round)']
    rows = []
    for name in names:
        for label, rounds in data.items():
            entries = [e for r in rounds for e in r.get('scenarios', []) if e.get('name') == name]
            passed = sum(1 for e in entries if e.get('pass'))
            worst = max(entries, key=lambda e: (not e.get('pass'), wrong(e)), default=None)
            detail = (worst.get('error') or '') if worst else ''
            correctness = (worst or {}).get('correctness') or {}
            if not detail and 'canary_corrupted' in correctness:
                detail = f'canary {correctness["canary_corrupted"]}/{correctness.get("canary_total")} corrupted'
            rows.append([name, label, f'{passed}/{len(entries)}', str(wrong(worst)) if worst else 'n/a',
                         detail[:80]])
    print_table(header, rows, args.markdown, sep)


def wrong(entry):
    if not entry:
        return 0
    correctness = entry.get('correctness') or {}
    for key in ('wrong_pixels', 'worst_wrong_pixels', 'wrong_pixels_total'):
        if isinstance(correctness.get(key), int):
            return correctness[key]
    return 0


def print_table(header, rows, markdown, sep):
    if markdown:
        print('| ' + ' | '.join(header) + ' |')
        print('|' + '---|' * len(header))
        for row in rows:
            print('| ' + ' | '.join(row) + ' |')
        return
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    for row in [header] + rows:
        print(sep.join(str(x).ljust(w) for x, w in zip(row, widths)).rstrip())


if __name__ == '__main__':
    main()
