# Linux PCIe P2P Unlock Guide for 2× RTX 3090 (and Ampere GeForce)

`llamAmpere` can detect and enable single-process GPU-to-GPU Peer-to-Peer AllReduce (**`TSPLIT-P2P-1STAGE`**) automatically by default (`GGML_CUDA_AR_P2P=1` auto-verify; set `GGML_CUDA_AR_P2P=0` or `GGML_CUDA_P2P=0` to disable) whenever your driver, motherboard, and confirmation checks allow verified peer memory access across two GPUs:

- **With P2P enabled** (NVLink or Linux P2P-unlocked PCIe): `llamAmpere` runs an active bidirectional BAR1 peer-write canary check at startup, then uses direct posted peer-push kernels (`0` PCIe reads during synchronization, `0` host `cudaEventSynchronize` waits) and direct `cudaMemcpyPeerAsync` for large tensors.
- **Without P2P** (Windows GeForce drivers or stock Linux drivers): `llamAmpere` automatically falls back to host-staged PCIe AllReduce (`P2P_AR=OFF`).

## Before you turn it on

P2P is a niche feature for a few platforms. On a platform that only looks P2P-capable, peer writes can land in host RAM and silently corrupt it (we saw page-cache corruption on a 2× RTX 3090 board before its firmware settings were fixed: ACS redirect on and BAR1 not yet full-size). `llamAmpere` therefore never tries P2P unless all of these hold:

1. P2P auto-verify is active: `GGML_CUDA_AR_P2P` unset or `1` (**default**, auto-verify) or `3` (sized: P2P only for large prefill reductions, `GGML_CUDA_AR_P2P_MIN_BYTES`, default 1 MiB); both fall back cleanly to host-staged when any check below fails (`GGML_CUDA_AR_P2P=0` or `GGML_CUDA_P2P=0` disables P2P unconditionally). `2` (require) is a test mode: it stops startup with the failing check named instead of falling back.
2. You confirm the platform: `GGML_CUDA_P2P_CONFIRMED=1` (also `yes`/`true`/`on`) or an empty file `$XDG_CONFIG_HOME/llama/p2p-confirmed` (default `~/.config/llama/p2p-confirmed`). `GGML_CUDA_P2P_CONFIRMED=0` (or `no`/`false`/`off`) overrides the file and keeps P2P off. Do this only after you have verified, on this exact machine and boot configuration:
   - `nvidia-smi -q -d MEMORY`: **BAR1 Memory Usage, Total is at least the card's VRAM on every GPU** (e.g. 32768 MiB for a 24 GB card);
   - IOMMU in passthrough (`iommu=pt`) or off, and ACS not redirecting peer traffic between the two GPUs (see the checks below and `scripts/check-p2p.sh`);
   - a P2P data check passes: `test-allreduce-graph --p2p-graph` (with the confirm flag set) prints `P2P_GRAPH PASS` with 0 bad words, and your system stays stable afterwards.
3. `cudaDeviceCanAccessPeer` reports yes both ways, and the BAR1 of each card (read from Linux sysfs) is at least its VRAM. Only the BAR1 and peer-access checks are automatic; IOMMU and ACS cannot be checked by `llamAmpere`, which is why the confirm step exists.

Only then does `llamAmpere` run its startup data canaries. If a canary fails, all P2P (AllReduce, peer copies and peer memory mappings) is switched off for the rest of the process, an error line is logged, and inference continues on the host-staged path. The startup log always says why P2P is on or off (`P2P_AR=ON` / `P2P_AR=OFF (...)`). The same gates apply to `GGML_CUDA_P2P=1` (global peer mapping for copies between cards): a pair that fails them is logged and its copies go through host memory. The data check cannot be skipped: with `GGML_CUDA_P2P_PROBE=0`, `GGML_CUDA_P2P` peer mapping stays off for the process.

Note: builds with NCCL (`-DGGML_CUDA_NCCL=ON`, not used by `llamAmpere` releases) still run NCCL's own peer-copy check at startup, outside these gates; on an unconfirmed platform set `NCCL_P2P_DISABLE=1`.

## Open-Source Credit & License

Consumer GeForce PCIe BAR1 Peer-to-Peer support on Linux builds on the open-source NVIDIA kernel module patches pioneered and released by:

- **TinyGrad** — [`tinygrad/open-gpu-kernel-modules`](https://github.com/tinygrad/open-gpu-kernel-modules) (George Hotz & contributors), who originally bypassed NVIDIA's consumer BAR1 P2P HAL locks.
- **Aikitoria & Contributors** — [`aikitoria/open-gpu-kernel-modules`](https://github.com/aikitoria/open-gpu-kernel-modules) (`aikitoria`, `nimlgen`, `valdemardi`), who maintain rebased P2P branches across newer NVIDIA driver releases (`575` through `595` and `610+`).

Both repositories and NVIDIA's upstream [`NVIDIA/open-gpu-kernel-modules`](https://github.com/NVIDIA/open-gpu-kernel-modules) are dual-licensed under **MIT / GPLv2**. `llamAmpere` does **not** bundle or modify host kernel drivers; this guide documents an optional, user-installed configuration.

---

## Supported GPUs & Hardware Requirements

### Ampere GeForce Support (`sm_86`)
Because NVIDIA's Open GPU Kernel Modules support all desktop Ampere GPUs and route non-Hopper/Blackwell BAR1 P2P through the shared Turing/Ampere Bus HAL, the TinyGrad/Aikitoria P2P patch supports the entire Ampere GeForce lineup:
- **GA102:** RTX 3090 Ti, RTX 3090, RTX 3080 Ti, RTX 3080 (10 GB & 12 GB)
- **GA104:** RTX 3070 Ti, RTX 3070, RTX 3060 Ti
- **GA106 / GA107:** RTX 3060, RTX 3050

It also supports Ada (RTX 40-series) and Blackwell (RTX 50-series). Mixed pairs within the same PCIe root complex work over BAR1 P2P when both cards expose full Resizable BAR.

### 3 Mandatory System Checks (Run `./scripts/check-p2p.sh` First)

1. **Full-VRAM Resizable BAR (ReBAR) on *BOTH* GPUs:**
   NVIDIA's BAR1 P2P path (`kbusIsStaticBar1Supported_TU102`) maps each GPU's full VRAM aperture into PCIe BAR1. Both cards must expose a full-VRAM BAR1 (`32 GiB` for a 24 GB RTX 3090, `16 GiB` for 10/12 GB cards), **not** `256 MiB`:
   - Enable **Above 4G Decoding** and **Resizable BAR Support** in motherboard UEFI/BIOS.
   - **RTX 3090 Founders Edition caveat:** Early FE cards ship with launch VBIOS `94.02.32.00.02`, whose hardware BAR1 capability caps at `256 MiB` (`resource1_resize = 0x1c0`). You must flash NVIDIA's official RTX 3090 Founders Edition Resizable BAR firmware update before BAR1 P2P can initialize on that card.
2. **IOMMU in Passthrough Mode (`iommu=pt`):**
   Translating IOMMU (`DMA-FQ` / strict DMA isolation) blocks direct GPU-to-GPU PCIe BAR1 DMA writes. On Linux, configure passthrough (`identity` domain):
   - **AMD:** `amd_iommu=on iommu=pt`
   - **Intel:** `intel_iommu=on iommu=pt`
   > **Security Warning:** `iommu=pt` disables hardware IOMMU DMA isolation for PCIe devices. Only enable it on trusted single-user workstations.
3. **Motherboard PCIe Routing / ACS:**
   On dual-GPU consumer boards with CPU-attached x8/x8 slots (or HEDT/server boards with ACS disabled on switches), peer writes traverse the root complex/switch without ACS blocking. Always verify active peer writes with `scripts/check-p2p.sh` or `GGML_CUDA_AR_P2P=2`.

---

## Step-by-Step Opt-In Setup (Ubuntu / Linux Open Modules)

### 1. Audit your current setup
```bash
./scripts/check-p2p.sh
```
Confirm:
- Current userspace/kernel driver version: `cat /sys/module/nvidia/version` (must match your built `.ko` modules **exactly**).
- Both GPUs show full BAR1 (`32G` / `34359738368` bytes per RTX 3090), **not** `256M`.

### 2. Enable `iommu=pt` in GRUB (if `check-p2p.sh` shows `DMA-FQ`)
Edit `/etc/default/grub` and append `amd_iommu=on iommu=pt` (AMD) or `intel_iommu=on iommu=pt` (Intel) to `GRUB_CMDLINE_LINUX_DEFAULT`, keeping existing flags (e.g. `gpu_unlock.targets=all pcie_aspm=off`), then update GRUB:
```bash
sudo update-grub
```

### 3. Build and install patched open kernel modules matching your exact driver

Install patched modules into `/lib/modules/${KVER}/updates/nvidia-p2p/` with an explicit `depmod` override (`/etc/depmod.d/nvidia-p2p.conf`). This keeps your distribution's stock `/lib/modules/${KVER}/kernel/nvidia-*-open/` modules completely untouched for instant rollback:

```bash
DRV=$(cat /sys/module/nvidia/version 2>/dev/null || \
  dpkg-query -W -f='${Status}\t${Version}\n' 'libnvidia-compute-*' 2>/dev/null | \
    awk -F'\t' '$1=="install ok installed"{sub(/-.*/, "", $2); print $2; exit}')
KVER=$(uname -r)

# Verify matching driver version and running kernel headers exist
[ -n "${DRV:-}" ] && [ -d "/lib/modules/${KVER}/build" ] || {
    echo "ABORT: missing driver version ('$DRV') or kernel headers (/lib/modules/${KVER}/build)." >&2
    exit 1
}

# Clone NVIDIA's exact matching upstream tag and apply the TinyGrad/Aikitoria P2P patch
git clone --depth=1 --branch "${DRV}" https://github.com/NVIDIA/open-gpu-kernel-modules.git ~/nv-open-p2p && \
  cd ~/nv-open-p2p && \
  curl -fsSL https://github.com/aikitoria/open-gpu-kernel-modules/commit/97fdda09db.patch -o p2p.patch && \
  git apply p2p.patch && \
  make SYSSRC="/lib/modules/${KVER}/build" modules -j"$(nproc)"
```

Verify built module versions match `${DRV}`, confirm Secure Boot is off (or modules are signed), record current stock module paths, and install into `updates/nvidia-p2p`:
```bash
DRV=$(cat /sys/module/nvidia/version 2>/dev/null || \
  dpkg-query -W -f='${Status}\t${Version}\n' 'libnvidia-compute-*' 2>/dev/null | \
    awk -F'\t' '$1=="install ok installed"{sub(/-.*/, "", $2); print $2; exit}')
KVER=$(uname -r)
cd ~/nv-open-p2p

# Verify UEFI Secure Boot is disabled before installing unsigned kernel modules
sb_var="/sys/firmware/efi/efivars/SecureBoot-8be4df61-93ca-11d2-aa0d-00e098032b8c"
sb_ok=0
if [ ! -d /sys/firmware/efi ]; then
    sb_ok=1
elif command -v mokutil >/dev/null 2>&1 && mokutil --sb-state 2>/dev/null | grep -qi 'SecureBoot disabled'; then
    sb_ok=1
elif [ -r "$sb_var" ] && [ "$(od -An -tx1 -j4 -N1 "$sb_var" 2>/dev/null | tr -d ' \n')" = "00" ]; then
    sb_ok=1
fi
[ "$sb_ok" -eq 1 ] || {
    echo "ABORT: Secure Boot state is enabled or indeterminate; disable Secure Boot or MOK-sign *.ko before installing." >&2
    exit 1
}

# Check built .ko versions and kernel vermagic BEFORE installing
for mod in nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem; do
    ko="kernel-open/${mod}.ko"
    [ -f "$ko" ] || { echo "ABORT: missing $ko" >&2; exit 1; }
    [ "$(modinfo -F version "$ko" 2>/dev/null || true)" = "$DRV" ] || { echo "ABORT: version mismatch in $ko" >&2; exit 1; }
    case "$(modinfo -F vermagic "$ko" 2>/dev/null || true)" in
        "${KVER} "*) ;;
        *) echo "ABORT: vermagic mismatch in $ko (expected ${KVER})" >&2; exit 1 ;;
    esac
done

# Record and validate complete stock module manifest BEFORE installing
mkdir -p ~/.config
MANIFEST="$HOME/.config/nvidia-p2p-stock-${KVER}.manifest"
if [ ! -f "$MANIFEST" ]; then
    : > "${MANIFEST}.tmp"
    for mod in nvidia nvidia-uvm nvidia-modeset nvidia-drm; do
        sp=$(modinfo -k "${KVER}" -n "$mod" 2>/dev/null || true)
        case "$sp" in
            */updates/nvidia-p2p/*|"") rm -f "${MANIFEST}.tmp"; echo "ABORT: could not capture stock path for $mod ('$sp')." >&2; exit 1 ;;
            *) printf '%s=%s\n' "$mod" "$sp" >> "${MANIFEST}.tmp" ;;
        esac
    done
    mv "${MANIFEST}.tmp" "$MANIFEST"
fi
for mod in nvidia nvidia-uvm nvidia-modeset nvidia-drm; do
    rec=$(awk -F= -v m="$mod" '$1==m{print $2; exit}' "$MANIFEST")
    mod_us=$(printf '%s' "$mod" | tr - _)
    [ -n "$rec" ] && [ -f "$rec" ] || { echo "ABORT: incomplete stock manifest in $MANIFEST for '$mod' ('$rec')." >&2; exit 1; }
    case "$rec" in */updates/nvidia-p2p*) echo "ABORT: invalid P2P path in manifest $MANIFEST ('$rec')." >&2; exit 1 ;; esac
    case "$(basename "$rec" | tr - _)" in "${mod_us}.ko"*) ;; *) echo "ABORT: manifest entry '$rec' does not match module '$mod'." >&2; exit 1 ;; esac
    [ "$(modinfo -F version "$rec" 2>/dev/null || true)" = "$DRV" ] || { echo "ABORT: manifest version mismatch for '$mod' ('$rec')." >&2; exit 1; }
    case "$(modinfo -F vermagic "$rec" 2>/dev/null || true)" in "${KVER} "*) ;; *) echo "ABORT: manifest vermagic mismatch for '$mod' ('$rec')." >&2; exit 1 ;; esac
done

sudo make SYSSRC="/lib/modules/${KVER}/build" INSTALL_MOD_DIR=updates/nvidia-p2p modules_install && \
  printf 'override %s * updates/nvidia-p2p\n' nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem | \
    sudo tee /etc/depmod.d/nvidia-p2p.conf >/dev/null && \
  sudo depmod -a "${KVER}" && \
  for mod in nvidia nvidia-uvm nvidia-modeset nvidia-drm nvidia-peermem; do
      p=$(modinfo -k "${KVER}" -n "$mod" 2>/dev/null || true)
      case "$p" in
          */updates/nvidia-p2p/"${mod}".ko*) ;;
          *) echo "ABORT: $mod resolved to '$p' instead of updates/nvidia-p2p" >&2; exit 1 ;;
      esac
  done && \
  sudo update-initramfs -u -k "${KVER}" && \
  sudo poweroff   # cold power-cycle (or sudo reboot) ensures PCIe BAR1 + pre-driver hooks re-initialize cleanly
```

*(Note: NVIDIA's `595.x` open kernel modules also co-exist cleanly with `gpu-unlock-dkms` for BF16/TF32 unlock, since `gpu-unlock` runs pre-driver PCI FLR before `nvidia.ko` binds.)*

### 4. Verify P2P & `llamAmpere` Auto-Detection
After rebooting:
```bash
nvidia-smi topo -p2p r      # Expect OK between GPU0 and GPU1
./scripts/check-p2p.sh
```
When launching `llamAmpere` with `-sm tensor`, check the startup log for:
```
ggml_cuda_ar_pipeline_init: P2P_AR=ON (devices 0<->1 verified (...); GGML_CUDA_AR_P2P=0 disables)
```

---

## Runtime Environment Controls

| Variable | Values | Behavior |
|---|---|---|
| `GGML_CUDA_AR_P2P` | unset or `1` (**default**, auto-verify) | Auto-detect peer access + run active 64 KiB bidirectional SM+CE BAR1 canary; use 1-stage P2P + `cudaMemcpyPeerAsync` (up to `32 MiB` slices) if platform-confirmed and verified, else safe host-staged fallback (zero peer calls on unconfirmed hosts) |
| `GGML_CUDA_AR_P2P` | `0` | Force host-staged fallback (`GGML_CUDA_P2P=0` also disables) |
| `GGML_CUDA_AR_P2P` | `2` | Require P2P and abort startup with exact diagnostics if canary/peer check fails (selects internal AR pipeline even on Linux NCCL builds) |
| `GGML_CUDA_AR_P2P` | `3` | Sized P2P (direct P2P only for reductions `>= GGML_CUDA_AR_P2P_MIN_BYTES`, default `1048576` B; host-staged below) |
| `GGML_CUDA_ALLREDUCE` | unset / `internal` | On builds with NCCL enabled (`-DGGML_CUDA_NCCL=ON`), set `GGML_CUDA_ALLREDUCE=internal` to force `TSPLIT-P2P-1STAGE` & `TSPLIT-WIRE-Q8` when `GGML_CUDA_AR_P2P` is `1` |
| `GGML_CUDA_AR_Q8` | `1` (opt-in) / unset or `0` (**default**, exact wire) | Compress large Copy-Engine AllReduce tensors (`>= GGML_CUDA_AR_Q8_THRESHOLD`, default `1048576` B wire) via 32-element `Q8_0` SoA wire (`1.88×` fewer bytes than BF16); `0` disables |
| `GGML_CUDA_AR_Q8_ROT` | `1` (opt-in, with `GGML_CUDA_AR_Q8=1`) / unset or `0` (**default**) | Rotate every 32-element Q8 block with a fixed orthonormal sign-flipped Walsh-Hadamard before int8 + scale and rotate the sum back (spreads block outliers, lowers the int8 error); both cards stay bit-identical. A NaN/Inf zeroes its whole block |
| `GGML_CUDA_TS_AR_POOL` | unset or `0` (**default**, 2-slot ring) / `8` (opt-in; measured only on 1-slot qwen4exp `-sm tensor`) | Non-blocking event-ring slot count (`cudaStreamWaitEvent`, zero host wait); `0` restores legacy 2-slot host-sync ring |

---

## Instant Rollback

Because patched modules were installed only under `/lib/modules/<kver>/updates/nvidia-p2p/`, your stock distribution modules were never touched. This cleans **every** kernel containing `updates/nvidia-p2p` (even if you booted from a fallback kernel), rebuilds `depmod` and `initramfs`, and verifies all four core modules resolve back to their stock paths before rebooting:

```bash
DRV=$(cat /sys/module/nvidia/version 2>/dev/null || \
  dpkg-query -W -f='${Status}\t${Version}\n' 'libnvidia-compute-*' 2>/dev/null | \
    awk -F'\t' '$1=="install ok installed"{sub(/-.*/, "", $2); print $2; exit}')
[ -n "${DRV:-}" ] || { echo "ABORT: cannot determine installed NVIDIA driver version." >&2; exit 1; }
sudo rm -f /etc/depmod.d/nvidia-p2p.conf || exit 1

kvers=""
for kdir in /lib/modules/*; do
    [ -d "$kdir" ] || continue
    k=$(basename "$kdir")
    pdir="${kdir}/updates/nvidia-p2p"
    MANIFEST="$HOME/.config/nvidia-p2p-stock-${k}.manifest"
    if [ -d "$pdir" ] || [ -f "$MANIFEST" ]; then
        [ -f "$MANIFEST" ] || { echo "ABORT: missing stock manifest '$MANIFEST' for $k; refusing to modify modules blindly." >&2; exit 1; }
        [ -d "$pdir" ] && { sudo rm -rf "$pdir" || exit 1; }
        sudo depmod -a "$k" && sudo update-initramfs -u -k "$k" || exit 1
        kvers="${kvers} ${k}"
    fi
done
[ -n "$kvers" ] || { echo "ABORT: no P2P override or stock manifest found to roll back." >&2; exit 1; }

for k in $kvers; do
    MANIFEST="$HOME/.config/nvidia-p2p-stock-${k}.manifest"
    [ -f "$MANIFEST" ] || { echo "ABORT: missing stock manifest '$MANIFEST' for $k; NOT rebooting." >&2; exit 1; }
    for mod in nvidia nvidia-uvm nvidia-modeset nvidia-drm; do
        p=$(modinfo -k "$k" -n "$mod" 2>/dev/null || true)
        [ -n "$p" ] && [ -f "$p" ] || { echo "ABORT: missing stock module '$mod' for $k (got '$p'); NOT rebooting." >&2; exit 1; }
        case "$p" in
            */updates/nvidia-p2p*) echo "ABORT: '$mod' for $k still resolves to '$p'; NOT rebooting." >&2; exit 1 ;;
        esac
        [ "$(modinfo -F version "$p" 2>/dev/null || true)" = "$DRV" ] || { echo "ABORT: '$mod' version mismatch on $k; NOT rebooting." >&2; exit 1; }
        case "$(modinfo -F vermagic "$p" 2>/dev/null || true)" in
            "${k} "*) ;;
            *) echo "ABORT: '$mod' vermagic mismatch on $k; NOT rebooting." >&2; exit 1 ;;
        esac
        expected=$(awk -F= -v m="$mod" '$1==m{print $2; exit}' "$MANIFEST")
        [ -n "$expected" ] && [ "$p" = "$expected" ] || {
            echo "ABORT: '$mod' for $k resolved to '$p' (expected recorded stock '$expected'); NOT rebooting." >&2
            exit 1
        }
    done
    rm -f "$MANIFEST"
done

sudo reboot
```
*(Optionally remove `iommu=pt` from `/etc/default/grub`, run `sudo update-grub`, and reboot.)*
