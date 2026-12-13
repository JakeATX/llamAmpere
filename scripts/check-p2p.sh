#!/usr/bin/env bash
# Read-only PCIe / NVLink P2P readiness checker for llamAmpere 2-GPU systems.
# Credits: TinyGrad (tinygrad/open-gpu-kernel-modules) & Aikitoria (aikitoria/open-gpu-kernel-modules)
# for open-source consumer NVIDIA BAR1 P2P kernel patches (MIT/GPLv2).
set -u

while [ "$#" -gt 0 ]; do
    case "$1" in
        --bin|--build-dir)
            if [ "$#" -lt 2 ] || [ -z "${2:-}" ]; then
                echo "Usage: $0 [--bin <dir>]" >&2
                exit 2
            fi
            BIN_DIR="$2"
            shift 2
            ;;
        *)
            echo "Usage: $0 [--bin <dir>]" >&2
            exit 2
            ;;
    esac
done

echo "=== llamAmpere Multi-GPU P2P Readiness Check ==="
echo "Host: $(hostname) | Kernel: $(uname -r)"

if [ -r /sys/module/nvidia/version ]; then
    drv_ver=$(cat /sys/module/nvidia/version)
    mod_lic=$(modinfo -F license nvidia 2>/dev/null || echo "unknown")
    echo "NVIDIA Driver: $drv_ver (license: $mod_lic)"
    case "$mod_lic" in
        *MIT*) ;;
        *) echo "  WARN: Proprietary closed driver detected; P2P unlock requires NVIDIA open-gpu-kernel-modules." ;;
    esac
else
    echo "FAIL: NVIDIA kernel module not loaded."
    exit 1
fi

echo ""
echo "=== GPU PCIe Topology & Resizable BAR1 Check ==="
rebar_fail=0
declare -A vram_mib_by_bdf=()
while IFS= read -r line; do
    bus_raw=${line%%,*}
    mem_raw=${line##*,}
    bus_lc=$(printf '%s' "$bus_raw" | tr -d ' ' | tr 'A-Z' 'a-z')
    mem_num=$(printf '%s' "$mem_raw" | tr -d ' ')
    # nvidia-smi emits 00000000:01:00.0; sysfs BDF is 0000:01:00.0
    bus_short=${bus_lc#0000}
    if [[ "$mem_num" =~ ^[0-9]+$ ]]; then
        vram_mib_by_bdf["$bus_lc"]="$mem_num"
        vram_mib_by_bdf["$bus_short"]="$mem_num"
    fi
done < <(nvidia-smi --query-gpu=pci.bus_id,memory.total --format=csv,noheader,nounits 2>/dev/null || true)

while IFS= read -r bdf; do
    [ -z "$bdf" ] && continue
    bdf_lc=$(printf '%s' "$bdf" | tr 'A-Z' 'a-z')
    devdir="/sys/bus/pci/devices/$bdf"
    desc=$(lspci -s "$bdf" 2>/dev/null | sed 's/^[0-9a-f:.]* //')
    res1_bytes=0
    if [ -r "$devdir/resource" ]; then
        res1_hex=$(awk 'NR==2 {print $1, $2}' "$devdir/resource")
        start_hex=${res1_hex%% *}
        end_hex=${res1_hex##* }
        if [ -n "$start_hex" ] && [ -n "$end_hex" ] && [ "$end_hex" != "0x0000000000000000" ]; then
            res1_bytes=$(( end_hex - start_hex + 1 ))
        fi
    fi
    res1_mib=$(( res1_bytes / 1048576 ))
    vram_mib="${vram_mib_by_bdf[$bdf_lc]:-0}"
    res_caps=$(cat "$devdir/resource1_resize" 2>/dev/null || echo "unknown")
    iommu_grp=$(basename "$(readlink -f "$devdir/iommu_group" 2>/dev/null)" 2>/dev/null || echo "none")
    iommu_type=$(cat "/sys/kernel/iommu_groups/$iommu_grp/type" 2>/dev/null || echo "none")
    printf "  %s | BAR1: %6d MiB (VRAM: %s MiB, resize_mask=%s) | IOMMU grp %s (%s)\n" \
        "$bdf" "$res1_mib" "${vram_mib:-unknown}" "$res_caps" "$iommu_grp" "$iommu_type"
    echo "    $desc"
    if [ "$res1_mib" -lt 4096 ] || { [ "$vram_mib" -gt 0 ] && [ "$res1_mib" -lt "$vram_mib" ]; }; then
        echo "    WARN: BAR1 (${res1_mib} MiB) is smaller than full VRAM (${vram_mib} MiB). Static BAR1 P2P requires full-VRAM ReBAR (Above 4G Decoding + ReBAR in BIOS + ReBAR VBIOS on FE cards)."
        rebar_fail=1
    fi
    if [ "$iommu_type" != "none" ] && [ "$iommu_type" != "identity" ]; then
        echo "    WARN: IOMMU group type is '$iommu_type' (translating). PCIe BAR1 P2P needs 'identity' (add iommu=pt to kernel cmdline)."
    fi
done < <(lspci -Dn -d 10de::0300 2>/dev/null | awk '{print $1}'; lspci -Dn -d 10de::0302 2>/dev/null | awk '{print $1}')

echo ""
echo "=== Kernel Boot Parameters ==="
cmdline=$(cat /proc/cmdline)
echo "  $cmdline"
if echo "$cmdline" | grep -qw 'iommu=pt\|iommu=off'; then
    echo "  OK: IOMMU passthrough/off flag present."
else
    echo "  WARN: Neither iommu=pt nor iommu=off found in /proc/cmdline."
fi

echo ""
echo "=== nvidia-smi Topology & P2P Read Matrix ==="
nvidia-smi topo -m 2>/dev/null || true
nvidia-smi topo -p2p r 2>/dev/null || true

targ=""
if [ -n "${BIN_DIR:-}" ]; then
    if [ -x "${BIN_DIR}/test-allreduce-graph" ]; then
        targ="${BIN_DIR}/test-allreduce-graph"
    else
        echo "ERROR: '${BIN_DIR}/test-allreduce-graph' not found or not executable." >&2
        exit 2
    fi
elif command -v test-allreduce-graph >/dev/null 2>&1; then
    targ=$(command -v test-allreduce-graph)
fi

if [ -n "$targ" ]; then
    echo ""
    echo "=== Running llamAmpere Live P2P Canary Check ==="
    if env CUDA_VISIBLE_DEVICES=0,1 LD_LIBRARY_PATH="${BIN_DIR:-${targ%/*}}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
            "$targ" --p2p --replays 100 --iters 3; then
        echo "PASS: llamAmpere live P2P canary & parity verified."
    else
        echo "FAIL: llamAmpere live P2P verification failed (re-run with GGML_CUDA_AR_P2P=0 for host-staged fallback)."
        exit 1
    fi
fi

echo ""
echo "Summary: For full Linux PCIe P2P unlock instructions, see docs/p2p-unlock.md"
if [ "$rebar_fail" -ne 0 ]; then
    echo "Action needed: Ensure Resizable BAR (>= VRAM) is active on all participating GPUs."
fi
