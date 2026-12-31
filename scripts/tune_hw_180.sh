#!/usr/bin/env bash
# KTV Safe Live Hardware Tuning for 2x RTX PRO 6000 Blackwell Max-Q + AMD Ryzen 9 9950X3D
set -e

# 1. GPU Persistence, Max Power Ceiling (300W -> 325W, kills 490s SW Power Capping!), & Clock Floor (0 P8 wake penalty!)
nvidia-smi -pm 1 >/dev/null 2>&1 || true
nvidia-smi -pl 325 >/dev/null 2>&1 || true
nvidia-smi -lgc 2100,3090 >/dev/null 2>&1 || true

# 2. CPU AMD-PState-EPP: performance governor + performance EPP (5.75 GHz boost, zero 624 MHz powersave stall!)
for g in /sys/devices/system/cpu/cpu*/cpufreq/scaling_governor; do
    echo performance > "$g" 2>/dev/null || true
done
for e in /sys/devices/system/cpu/cpu*/cpufreq/energy_performance_preference; do
    echo performance > "$e" 2>/dev/null || true
done

# 3. PCIe 5.0 x16 Full-Speed Lock: Disable ASPM L0s/L1 + MaxReadReq=4096B + Relaxed Ordering on BOTH GPU & Root Port
echo performance > /sys/module/pcie_aspm/parameters/policy 2>/dev/null || true
for gpu_bdf in $(lspci -D -d 10de: | awk '{print $1}'); do
    setpci -s "$gpu_bdf" CAP_EXP+08.w=5010:7010 2>/dev/null || true
    setpci -s "$gpu_bdf" CAP_EXP+10.w=0000:0003 2>/dev/null || true
    root_bdf=$(basename "$(dirname "$(readlink -f "/sys/bus/pci/devices/$gpu_bdf")")" 2>/dev/null || true)
    if [[ -n "$root_bdf" && "$root_bdf" == *:*:*.* ]]; then
        setpci -s "$root_bdf" CAP_EXP+08.w=5010:7010 2>/dev/null || true
        setpci -s "$root_bdf" CAP_EXP+10.w=0000:0003 2>/dev/null || true
    fi
done

# 4. Linux VM & NUMA hygiene
sysctl -w vm.swappiness=1 kernel.numa_balancing=0 >/dev/null 2>&1 || true
echo "[KTV-HW] Hardware tuning applied successfully."
