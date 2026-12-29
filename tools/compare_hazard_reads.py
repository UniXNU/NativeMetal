#!/usr/bin/env python3
# SPDX-License-Identifier: BSD-2-Clause-Patent
"""Compare two release builds of the metal-plan bench_hazard_reads example."""
from argparse import ArgumentParser
from pathlib import Path
from statistics import median
from subprocess import check_output


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    args = parser.parse_args()
    builds = [args.baseline.resolve(), args.candidate.resolve()]
    observations = [{}, {}]
    reference = None
    for pair in range(7):
        for index in (pair % 2, 1 - pair % 2):
            counts = {}
            for row in check_output([builds[index]], text=True).splitlines():
                name, time, barriers = row.split()
                counts[name] = int(barriers.removeprefix("barriers="))
                observations[index].setdefault(name, []).append(int(time.removeprefix("median_ns=")))
            if reference is None:
                reference = counts
            if not counts or counts != reference:
                raise SystemExit(f"Barrier counts changed in {builds[index]}: {counts} vs {reference}")
    print("workload baseline_ns candidate_ns change_percent barriers")
    for name, count in reference.items():
        before, after = (median(obs[name]) for obs in observations)
        print(name, before, after, f"{100*(after/before-1):+.1f}", count)


if __name__ == "__main__":
    main()
