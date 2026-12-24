#!/bin/bash
# Prints whether the GPU(s) a speed number comes from were gpu-unlocked (FP16/BF16 full-rate tensor cores) this boot.
# usage: unlock-state.sh [nvidia-smi index list, e.g. 0 or 0,1; default: every card]
# Output (first line is the label every speed row carries):
#   unlock=on|off|mixed|unknown
#   unlock_detail=<pci bus id>:<on|off|unknown>,...  source=<what was read>
# on      = the kernel logged "<pci>: gpu_unlock: unlocked" for that card in this boot
# off     = no gpu_unlock module, module loaded with no targets, or the kernel log is readable and has no unlocked line
# unknown = the module is loaded with targets but the kernel log cannot be read (e.g. inside a container): check by hand
# Read-only: reads /sys/module, the kernel log (journalctl -k -b, else dmesg) and nvidia-smi.
set -uo pipefail
idx=${1:-}
mod=${UNLOCK_SYSMOD:-/sys/module/gpu_unlock}  # override only for testing
targets=
if [[ -r $mod/parameters/targets ]]; then targets=$(cat "$mod/parameters/targets" 2>/dev/null || true); fi

q=(--query-gpu=pci.bus_id --format=csv,noheader)
if [[ -n $idx ]]; then buses=$(nvidia-smi -i "$idx" "${q[@]}" 2>/dev/null); else buses=$(nvidia-smi "${q[@]}" 2>/dev/null); fi
# nvidia-smi prints 00000000:01:00.0; the kernel log uses 0000:01:00.0
mapfile -t bus < <(sed -E 's/^0000([0-9A-Fa-f]{4}:)/\1/' <<<"$buses" | tr 'A-F' 'a-f' | grep -E '^[0-9a-f]{4}:' || true)

# a log counts as readable only if it shows any kernel line from this boot (a container's journal can be empty but rc 0)
klog=; src=none
if [[ -n $(journalctl -k -b -q --no-pager -n 1 2>/dev/null) ]]; then
  src=journal; klog=$(journalctl -k -b -q --no-pager 2>/dev/null | grep 'gpu_unlock')
elif [[ -n $(dmesg 2>/dev/null | head -n 1) ]]; then
  src=dmesg; klog=$(dmesg 2>/dev/null | grep 'gpu_unlock')
fi
if [[ ! -d $mod ]]; then
  base=off; why=no-module
elif [[ -z $targets || $targets = "(null)" ]]; then
  base=off; why="module-loaded-no-targets"
elif [[ $src = none ]]; then
  base=unknown; why="targets=$targets,kernel-log-unreadable"
else
  base=log; why="targets=$targets,$src"
fi

states=(); detail=()
if ((${#bus[@]} == 0)); then states=(unknown); detail=("no-card:unknown")
else
  for b in "${bus[@]}"; do
    s=$base
    if [[ $base = log ]]; then
      if grep -qiF "$b: gpu_unlock: unlocked" <<<"$klog"; then s=on; else s=off; fi
    fi
    states+=("$s"); detail+=("$b:$s")
  done
fi
label=$(printf '%s\n' "${states[@]}" | sort -u)
if [[ $(wc -l <<<"$label") -gt 1 ]]; then
  if grep -qx unknown <<<"$label"; then label=unknown; else label=mixed; fi
fi
echo "unlock=$label"
echo "unlock_detail=$(IFS=,; echo "${detail[*]}") source=$why"
