#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Tablet-side nm-gpubench runner, started detached (nohup) so a dropped SSH session cannot kill it.
# Expects the signed nm-gpubench binary next to it in <workdir>. Runs <rounds> rounds of
# `nm-gpubench --iters <iters>` with a process snapshot before each round (to spot background CPU
# hogs), writes round_<k>.json / round_<k>.txt, and finally done.txt.
# Usage: sh remote_gpubench_runner.sh <workdir> [rounds=5] [iters=60] [gap_s=5]
# NM_GPU_TIMESTAMPS is passed through from the caller's environment (set it to 1 on NativeMetal).
W=$1; ROUNDS=${2:-5}; ITERS=${3:-60}; GAP=${4:-5}
cd "$W" || exit 1
/usr/sbin/sysctl -n kern.bootsessionuuid > bootsessionuuid.txt 2>/dev/null
/usr/sbin/sysctl -n kern.bootargs > bootargs.txt 2>/dev/null
echo "NM_GPU_TIMESTAMPS=${NM_GPU_TIMESTAMPS:-}" > env.txt
k=1
while [ "$k" -le "$ROUNDS" ]; do
  /bin/ps -axo pid,pcpu,rss,time,comm > "ps_before_$k.txt"
  ./nm-gpubench --iters "$ITERS" --json "round_$k.json" > "round_$k.txt" 2>&1
  echo "exit=$?" >> "round_$k.txt"
  /bin/sleep "$GAP"
  k=$((k + 1))
done
/usr/bin/vm_stat > vm_stat_end.txt
date '+%s' > done.txt
