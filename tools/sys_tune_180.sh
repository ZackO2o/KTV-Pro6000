#!/usr/bin/env bash
set -euo pipefail

echo "[KTV] Applying Dual RTX PRO 6000 Blackwell + Zen 5 performance tuning..."
nvidia-smi -pm 1
nvidia-smi -pl 325

for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
  [ -w "$g" ] && echo performance > "$g" || true
done

for f in /sys/devices/system/cpu/cpu*/cpuidle/state3/disable; do
  [ -w "$f" ] && echo 1 > "$f" || true
done

sysctl -qw kernel.sched_autogroup_enabled=0 || true
echo "[KTV] Tuning applied."
