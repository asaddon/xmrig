# Automated Linux Headless Server Deployment Guide

An enterprise-ready, automated guide and Bash script for deploying, tuning, managing, and uninstalling headless workers across Linux servers (Ubuntu, Debian, CentOS, AlmaLinux, Rocky, Fedora, RHEL, Amazon Linux, and Arch).

This setup runs as a native **`systemd` service**, auto-scales **Huge Pages** to your server's RAM, enables **MSR kernel tweaks**, persists **`algo-perf` benchmarks** in `/opt/xmrig/config.json`, supports **interactive runtime prompts** (even over `curl | sudo bash`), keeps the **HTTP API / Web UI off by default** (toggleable with `--webui`), and includes a clean **1-line `--uninstall`** mode.

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [Key Features](#key-features)
- [1-Line Fast Deployment](#1-line-fast-deployment)
- [CLI Options Reference](#cli-options-reference)
- [The Complete Deployment Script (`deploy-linux.sh`)](#the-complete-deployment-script-deploy-linuxsh)
- [Multi-Server Fleet Deployment (SSH Loop)](#multi-server-fleet-deployment-ssh-loop)
- [Systemd Fleet Management & Controls](#systemd-fleet-management--controls)
- [Hardware Performance Tuning](#hardware-performance-tuning)
- [Troubleshooting & Verification](#troubleshooting--verification)

---

## Architecture Overview

```
                      [ Management Workstation / Controller ]
                                       |
                   +-------------------+-------------------+
                   | (SSH root@server / curl | sudo bash)  |
                   v                                       v
         [ Linux Server A ]                      [ Linux Server B ]
         - /opt/xmrig/                           - /opt/xmrig/
           ├── xmrig (lin latest / compat)         ├── xmrig (lin latest / compat)
           └── config.json (saved algo-perf)       └── config.json (saved algo-perf)
         - Systemd Service: xmrig.service        - Systemd Service: xmrig.service
           (Starts at boot as background daemon)   (Starts at boot as background daemon)
         - RAM-Scaled Huge Pages Allocated       - RAM-Scaled Huge Pages Allocated
         - MSR Kernel Module Enabled             - MSR Kernel Module Enabled
         - Optional HTTP API (Off by default)    - Optional HTTP API (Off by default)
```

---

## Key Features

* **Native Systemd Service & OOM Protection:** Automatically starts on system boot, runs at `CPUSchedulingPolicy=idle` and `OOMScoreAdjust=1000` so it always yields CPU and memory to host applications first.
* **Available-RAM & NUMA-Scaled Huge Pages + 1 GB Pages:** Measures actual **available RAM** (`MemAvailable` + existing 2 MB/1 GB Huge Pages) and NUMA node count. On multi-socket servers it scales 2 MB Huge Pages per NUMA node + thread count, and on hosts with `pdpe1gb` and ≥ 6 GB free per NUMA node it auto-enables **`--randomx-1gb-pages`** and **`--huge-pages-jit`**. On busy app servers or 1–3 GB VMs (< 3.4 GB free) it automatically switches to **`--randomx-mode=light`** and caps Huge Pages (`64`–`128`) to prevent OOM kills.
* **Smart Yield & L3 Cache QoS:** Automatically enables **`--cpu-no-yield`** at 100% hint (avoiding per-hash `sched_yield()` overhead while `CPUSchedulingPolicy=idle` still yields to host workloads), and enables **`--randomx-cache-qos`** when `--hint < 100` on Intel CPUs supporting `cat_l3`.
* **MSR Hardware Tweaks:** Loads the `msr` kernel module with `allow_writes=on` and persists it across reboots in `/etc/modules-load.d/msr.conf` (adds ~10–15% hashrate on Ryzen and Intel, while safely skipping on VMs without MSR access).
* **Memory Lock Permissions:** Automatically configures unlimited memory locking (`memlock unlimited`) in `/etc/security/limits.d/99-xmrig.conf`.
* **Auto-Latest Release (`x86_64` & `ARM64`):** Queries GitHub's latest release API. On `x86_64`, tries the modern GCC 13 + hwloc 2.x `lin` binary first (verified via `xmrig --version`) and seamlessly falls back to `lin-compat` (glibc 2.12 static deps) on older distros. On `aarch64`/`arm64` (Oracle Ampere, AWS Graviton, Hetzner CAX, Raspberry Pi), downloads the self-contained static `lin-arm64` binary.
* **Persistent Benchmark Calibration & Memory Pool:** Auto-seeds `/opt/xmrig/config.json` with `{"cpu":{"memory-pool":true}}` and passes `-c /opt/xmrig/config.json` first, so `algo-perf` calibration is saved once and persistent huge-page scratchpad pooling stays active across MoneroOcean algo switches.
* **Interactive Runtime Prompts (`curl | bash` Safe):** Prompts via `/dev/tty` for **Wallet Address**, **Rig Name** (defaults to `$(hostname)`), **CPU Hint** (1–100%), and **Web UI** toggle — or skips prompts automatically when flags or `--non-interactive` are passed.
* **Optional HTTP API & Firewall (Off by Default):** Disabled by default for security on cloud/public servers. Pass `--webui` (or answer `y` at the prompt) to bind `0.0.0.0:18080` and automatically open the port on **UFW** or **Firewalld** for [workers.xmrig.info](https://workers.xmrig.info/).
* **1-Command Clean Uninstall:** Pass `--uninstall` to stop/remove the service, delete `/opt/xmrig`, reset Huge Pages (`vm.nr_hugepages=0`), clean up sysctl/MSR/memlock configs, and close the firewall port.

---

## 1-Line Fast Deployment

### Interactive Install (Prompts for Wallet, Rig Name, CPU Hint & Web UI)
```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash
```

### Non-Interactive / Headless Install
```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- \
  --wallet "YOUR_WALLET_ADDRESS" \
  --pool "gulf.moneroocean.stream:20004" \
  --rig-id "my-server-01" \
  --hint "100" \
  --no-webui
```

*(Set `--hint 80` on shared cloud VMs to keep 1–2 cores free, or pass `--webui` to enable the HTTP monitoring API on port `18080`).*

### 1-Line Uninstall
```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- --uninstall
```

---

## CLI Options Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--wallet <ADDR>` | Built-in default wallet | Monero payout address (prompted interactively if omitted). |
| `--pool <HOST:PORT>` | Auto (`gulf.moneroocean.stream:20001..20064`) | Stratum pool URL (TLS enabled; port auto-selected from active thread count when omitted; pass `:443` on restricted networks). |
| `--rig-id <NAME>` | `$(hostname)` | Worker name shown on the pool dashboard (prompted if omitted). |
| `--hint <1-100>` | `100` | `--cpu-max-threads-hint` percentage (`100` bare metal, `75-80` shared VMs). |
| `--priority <0-5>` | `0` | Process CPU priority (`0` = idle background). |
| `--donate-level <0-100>` | `1` | Dev donation percentage (`0–100`). |
| `--randomx-mode <MODE>` | Auto-detected | Force `auto`, `fast`, or `light` (`light` is selected automatically when available RAM < 3.4 GB). |
| `--1gb-pages` / `--no-1gb-pages` | Auto-detected | Enable/disable `--randomx-1gb-pages` (auto-enabled on `pdpe1gb` CPUs with ≥ 6 GB free per NUMA node). |
| `--huge-pages-jit` / `--no-huge-pages-jit` | Auto-detected | Enable/disable `--huge-pages-jit` (auto-enabled in fast/auto mode when Huge Pages are allocated). |
| `--no-yield` / `--yield` | Auto (`--no-yield` at 100%) | Disable/enable per-hash `sched_yield()` (systemd `CPUSchedulingPolicy=idle` still yields to host workloads). |
| `--cache-qos` / `--no-cache-qos` | Auto (`< 100%` + Intel `cat_l3`) | Enable/disable `--randomx-cache-qos` on Intel CPUs supporting L3 Cache Allocation Technology. |
| `--webui` / `--enable-webui` | Disabled | Enable HTTP API (`0.0.0.0:18080`) and open the firewall port. |
| `--no-webui` / `--disable-webui` | Disabled | Explicitly keep HTTP API disabled without prompting. |
| `--http-port <PORT>` | `18080` | Custom HTTP API port (automatically enables Web UI). |
| `--log-file` / `--no-log-file` | Disabled | Write miner output to `/opt/xmrig/xmrig.log` (off by default to avoid extra disk writes; `journalctl -u xmrig -f` always works). |
| `--version <TAG>` | `latest` | Pin a specific release tag (e.g. `v6.27.3`) instead of auto-detecting latest. |
| `--rebench` | Off | Clear cached `algo-perf` scores during install/upgrade to force a fresh benchmark calibration. |
| `--randomx-prefetch-mode <0-3>` | XMRig default (`1`) | RandomX scratchpad prefetch mode (`0=off`, `1=prefetcht0`, `2=prefetchnta`, `3=mov`). |
| `-y` / `--non-interactive` | Off | Skip all runtime prompts and use defaults/CLI flags (ideal for SSH loops). |
| `--uninstall` | Off | Completely remove XMRig, systemd service, sysctl/MSR configs, and free Huge Pages. |

---

## The Complete Deployment Script (`deploy-linux.sh`)

Save this script on your Linux servers or management node as **`/opt/deploy-linux.sh`**:

```bash
#!/usr/bin/env bash
# =====================================================================
# Script: deploy-linux.sh
# Description: Automated, Self-Healing Linux Fleet Deployment for XMRig
# Supports: Ubuntu, Debian, CentOS, RHEL, AlmaLinux, Rocky, Fedora, Arch
# =====================================================================

set -e

# --- Default Configuration ---
DEFAULT_WALLET="4Arsu3rcec1Tnu3gFaNTY19FgzkAVyvasKHHi8myw2LaVGckXXpEe5h52s2JHGyMJXHUtB4Vkrw7PC2YabnmhbYwUtCc5e9"
WALLET="$DEFAULT_WALLET"
POOL="gulf.moneroocean.stream:20004"
RIG_ID="$(hostname)"
CPU_HINT="100"      # 100 for dedicated bare metal; 75-80 for shared cloud VMs
PRIORITY="0"        # 0 = OS idle background priority
DONATE_LEVEL=""     # empty = default (1%)
ENABLE_WEBUI="0"    # 0 = disabled (default), 1 = enabled
HTTP_PORT="18080"
ENABLE_LOG_FILE="0" # 0 = disabled (default; use journalctl -u xmrig -f), 1 = write xmrig.log
RANDOMX_MODE=""          # empty = auto-select based on available RAM (auto vs light)
ENABLE_1GB_PAGES="auto"  # auto = enable on pdpe1gb CPUs with >= 6 GB/NUMA node free
ENABLE_HUGEPAGES_JIT="auto" # auto = enable when huge pages are available in fast/auto mode
CPU_YIELD="auto"         # auto = --cpu-no-yield at 100% hint (systemd idle already yields)
CACHE_QOS="auto"         # auto = enable when CPU_HINT < 100 on Intel cat_l3 CPUs
INSTALL_DIR="/opt/xmrig"
XMRIG_VERSION="latest"

WALLET_SET=0
POOL_SET=0
RIG_ID_SET=0
CPU_HINT_SET=0
WEBUI_SET=0
NON_INTERACTIVE=0
UNINSTALL=0

# --- Parse Command-Line Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wallet)             WALLET="$2"; WALLET_SET=1; shift 2 ;;
    --pool)               POOL="$2"; POOL_SET=1; shift 2 ;;
    --rig-id)             RIG_ID="$2"; RIG_ID_SET=1; shift 2 ;;
    --hint)               CPU_HINT="$2"; CPU_HINT_SET=1; shift 2 ;;
    --priority)           PRIORITY="$2"; shift 2 ;;
    --donate-level)       DONATE_LEVEL="$2"; shift 2 ;;
    --randomx-mode)       RANDOMX_MODE="$2"; shift 2 ;;
    --1gb-pages)          ENABLE_1GB_PAGES=1; shift 1 ;;
    --no-1gb-pages)       ENABLE_1GB_PAGES=0; shift 1 ;;
    --huge-pages-jit)     ENABLE_HUGEPAGES_JIT=1; shift 1 ;;
    --no-huge-pages-jit)  ENABLE_HUGEPAGES_JIT=0; shift 1 ;;
    --no-yield)           CPU_YIELD=0; shift 1 ;;
    --yield)              CPU_YIELD=1; shift 1 ;;
    --cache-qos)          CACHE_QOS=1; shift 1 ;;
    --no-cache-qos)       CACHE_QOS=0; shift 1 ;;
    --webui|--enable-webui)    ENABLE_WEBUI=1; WEBUI_SET=1; shift 1 ;;
    --no-webui|--disable-webui) ENABLE_WEBUI=0; WEBUI_SET=1; shift 1 ;;
    --http-port)          HTTP_PORT="$2"; ENABLE_WEBUI=1; WEBUI_SET=1; shift 2 ;;
    --log-file|--enable-log-file) ENABLE_LOG_FILE=1; shift 1 ;;
    --no-log-file)        ENABLE_LOG_FILE=0; shift 1 ;;
    --version)            XMRIG_VERSION="$2"; shift 2 ;;
    --uninstall)          UNINSTALL=1; shift 1 ;;
    -y|--non-interactive) NON_INTERACTIVE=1; shift 1 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

# 1. Require Root / Sudo
if [[ $EUID -ne 0 ]]; then
   echo "[-] This script must be run as root (or with sudo)."
   exit 1
fi

# --- Uninstall Mode ---
if [[ "$UNINSTALL" -eq 1 ]]; then
  echo "============================================================"
  echo "--- Uninstalling XMRig Headless Linux Service ---"
  echo "============================================================"

  echo "[+] Stopping and disabling xmrig.service..."
  systemctl disable --now xmrig.service >/dev/null 2>&1 || true
  rm -f /etc/systemd/system/xmrig.service
  systemctl daemon-reload >/dev/null 2>&1 || true

  echo "[+] Removing $INSTALL_DIR..."
  rm -rf "$INSTALL_DIR"

  echo "[+] Cleaning up Huge Pages, memlock, and MSR configuration..."
  rm -f /etc/sysctl.d/99-hugepages.conf /etc/security/limits.d/99-xmrig.conf /etc/modules-load.d/msr.conf
  if [[ -f /etc/modprobe.d/msr.conf ]]; then
    sed -i '/^options msr allow_writes=on$/d' /etc/modprobe.d/msr.conf 2>/dev/null || true
    [[ ! -s /etc/modprobe.d/msr.conf ]] && rm -f /etc/modprobe.d/msr.conf
  fi
  sysctl -w vm.nr_hugepages=0 >/dev/null 2>&1 || true
  for f in /sys/devices/system/node/node*/hugepages/hugepages-1048576kB/nr_hugepages /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages; do
    if [[ -w "$f" ]]; then
      echo 0 > "$f" 2>/dev/null || true
    fi
  done

  echo "[+] Closing firewall port ${HTTP_PORT} (if open)..."
  if command -v ufw &>/dev/null && ufw status | grep -q "Status: active"; then
    ufw delete allow "${HTTP_PORT}/tcp" >/dev/null 2>&1 || true
  elif command -v firewall-cmd &>/dev/null && firewall-cmd --state &>/dev/null; then
    firewall-cmd --permanent --remove-port="${HTTP_PORT}/tcp" >/dev/null 2>&1 || true
    firewall-cmd --reload >/dev/null 2>&1 || true
  fi

  echo "============================================================"
  echo "[+] XMRig has been completely uninstalled and memory freed."
  echo "============================================================"
  exit 0
fi

# --- Interactive Runtime Prompts (works even when piped via curl | bash) ---
if [[ "$NON_INTERACTIVE" -eq 0 ]] && ( : < /dev/tty ) 2>/dev/null; then
  if [[ "$WALLET_SET" -eq 0 ]]; then
    read -r -p "Enter Monero Wallet Address [default: ${WALLET:0:8}...${WALLET: -6}]: " INPUT_WALLET < /dev/tty
    [[ -n "$INPUT_WALLET" ]] && WALLET="$INPUT_WALLET"
  fi

  if [[ "$RIG_ID_SET" -eq 0 ]]; then
    read -r -p "Enter Rig Name [default: $RIG_ID]: " INPUT_RIG < /dev/tty
    [[ -n "$INPUT_RIG" ]] && RIG_ID="$INPUT_RIG"
  fi

  if [[ "$CPU_HINT_SET" -eq 0 ]]; then
    while true; do
      read -r -p "Enter CPU Max Threads Hint (1-100) [default: $CPU_HINT]: " INPUT_HINT < /dev/tty
      if [[ -z "$INPUT_HINT" ]]; then
        break
      elif [[ "$INPUT_HINT" =~ ^[0-9]+$ ]] && (( INPUT_HINT >= 1 && INPUT_HINT <= 100 )); then
        CPU_HINT="$INPUT_HINT"
        break
      else
        echo "[-] Please enter a valid number between 1 and 100."
      fi
    done
  fi

  if [[ "$WEBUI_SET" -eq 0 ]]; then
    read -r -p "Enable Web UI / HTTP API on port $HTTP_PORT? (y/N) [default: N]: " INPUT_WEBUI < /dev/tty
    case "$INPUT_WEBUI" in
      [yY]|[yY][eE][sS]) ENABLE_WEBUI=1 ;;
      *) ENABLE_WEBUI=0 ;;
    esac
  fi
fi

if [[ -z "$WALLET" ]]; then
  echo "[-] ERROR: Wallet address cannot be empty."
  echo "[-] Example: sudo bash deploy-linux.sh --wallet YOUR_WALLET_ADDRESS --rig-id my-server --hint 100"
  exit 1
fi

if ! [[ "$CPU_HINT" =~ ^[0-9]+$ ]] || (( CPU_HINT < 1 || CPU_HINT > 100 )); then
  echo "[-] ERROR: --hint must be a number between 1 and 100 (got: $CPU_HINT)"
  exit 1
fi

if [[ -z "$DONATE_LEVEL" ]]; then
  if [[ "$WALLET" == "$DEFAULT_WALLET" ]]; then
    DONATE_LEVEL="0"
  else
    DONATE_LEVEL="1"
  fi
fi

if ! [[ "$DONATE_LEVEL" =~ ^[0-9]+$ ]] || (( DONATE_LEVEL < 0 || DONATE_LEVEL > 100 )); then
  echo "[-] ERROR: --donate-level must be a number between 0 and 100 (got: $DONATE_LEVEL)"
  exit 1
fi

# Auto-select MoneroOcean TLS port from active thread count when --pool was not explicitly passed
if [[ "$POOL_SET" -eq 0 ]]; then
  TOTAL_CPUS=$(nproc 2>/dev/null || echo 4)
  ACTIVE_THREADS=$(( (TOTAL_CPUS * CPU_HINT + 50) / 100 ))
  (( ACTIVE_THREADS < 1 )) && ACTIVE_THREADS=1
  if (( ACTIVE_THREADS <= 2 )); then
    AUTO_PORT=20001
  elif (( ACTIVE_THREADS <= 4 )); then
    AUTO_PORT=20002
  elif (( ACTIVE_THREADS <= 8 )); then
    AUTO_PORT=20004
  elif (( ACTIVE_THREADS <= 16 )); then
    AUTO_PORT=20008
  elif (( ACTIVE_THREADS <= 32 )); then
    AUTO_PORT=20016
  elif (( ACTIVE_THREADS <= 64 )); then
    AUTO_PORT=20032
  else
    AUTO_PORT=20064
  fi
  POOL="gulf.moneroocean.stream:${AUTO_PORT}"
fi

echo "============================================================"
echo "--- Starting XMRig Automated Headless Linux Deployment ---"
echo "============================================================"
echo "[+] Target Rig ID  : $RIG_ID"
echo "[+] Pool           : $POOL"
echo "[+] CPU Hint       : ${CPU_HINT}%"
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
  echo "[+] Web UI / API   : Enabled (port $HTTP_PORT)"
else
  echo "[+] Web UI / API   : Disabled"
fi
echo "[+] Install Path   : $INSTALL_DIR"

# 2. Install Dependencies based on Package Manager
echo "[+] Installing system prerequisites..."
if command -v apt-get &>/dev/null; then
    apt-get update -qq
    apt-get install -y -qq curl tar gzip msr-tools >/dev/null 2>&1 || apt-get install -y -qq curl tar gzip >/dev/null 2>&1
    # Runtime libs for modern GCC/hwloc-2 release build (optional; falls back to lin-compat if unavailable)
    apt-get install -y -qq libhwloc15 libuv1t64 >/dev/null 2>&1 || apt-get install -y -qq libhwloc15 libuv1 >/dev/null 2>&1 || true
elif command -v dnf &>/dev/null; then
    dnf install -y -q curl tar gzip msr-tools >/dev/null 2>&1 || dnf install -y -q curl tar gzip >/dev/null 2>&1
elif command -v yum &>/dev/null; then
    yum install -y -q curl tar gzip msr-tools >/dev/null 2>&1 || yum install -y -q curl tar gzip >/dev/null 2>&1
fi

# 3. Configure Huge Pages & RandomX Mode (Auto-scaled by Available RAM & NUMA Nodes)
# Stop any running xmrig first so its memory is counted as available on re-runs
systemctl stop xmrig.service >/dev/null 2>&1 || true

NUMA_NODES=$(find /sys/devices/system/node -maxdepth 1 -type d -name 'node[0-9]*' 2>/dev/null | wc -l | tr -d ' ')
if ! [[ "$NUMA_NODES" =~ ^[0-9]+$ ]] || (( NUMA_NODES < 1 )); then
    NUMA_NODES=1
fi
CPU_THREADS=$(nproc 2>/dev/null || echo 1)
if ! [[ "$CPU_THREADS" =~ ^[0-9]+$ ]] || (( CPU_THREADS < 1 )); then
    CPU_THREADS=1
fi

AVAIL_MEM_MB=$(awk '
  /^MemAvailable:/    { avail=$2 }
  /^HugePages_Total:/ { hp_tot=$2 }
  /^Hugepagesize:/    { hp_kb=$2 }
  END { print int((avail + (hp_tot * hp_kb)) / 1024) }
' /proc/meminfo 2>/dev/null || echo 0)
HP_1GB_COUNT=$(cat /sys/kernel/mm/hugepages/hugepages-1048576kB/nr_hugepages 2>/dev/null || echo 0)
if [[ "$HP_1GB_COUNT" =~ ^[0-9]+$ ]] && (( HP_1GB_COUNT > 0 )); then
    AVAIL_MEM_MB=$(( AVAIL_MEM_MB + (HP_1GB_COUNT * 1024) ))
fi

if (( NUMA_NODES > 1 && AVAIL_MEM_MB >= NUMA_NODES * 3400 )); then
    # Scale for multi-socket / multi-NUMA servers (one dataset per NUMA node + scratchpads + JIT)
    HUGEPAGES=$(( NUMA_NODES * 1168 + CPU_THREADS + 64 ))
    MAX_SAFE_HP=$(( (AVAIL_MEM_MB - 1536) / 2 ))
    if (( HUGEPAGES > MAX_SAFE_HP )); then
        HUGEPAGES=$MAX_SAFE_HP
    fi
    AUTO_RX_MODE="auto"
elif (( AVAIL_MEM_MB >= 4200 )); then
    HUGEPAGES=$(( 1280 + CPU_THREADS ))
    MAX_SAFE_HP=$(( (AVAIL_MEM_MB - 1536) / 2 ))
    if (( HUGEPAGES > MAX_SAFE_HP )); then
        HUGEPAGES=1280
    fi
    AUTO_RX_MODE="auto"
elif (( AVAIL_MEM_MB >= 3400 )); then
    HUGEPAGES=1168          # ~2.3 GB — fits RandomX fast dataset safely (leaves >= 1.0 GB free)
    AUTO_RX_MODE="auto"
elif (( AVAIL_MEM_MB >= 1536 )); then
    HUGEPAGES=128           # 256 MB — safe for 2-4 GB busy app servers (prevents OOM)
    AUTO_RX_MODE="light"
else
    HUGEPAGES=64            # 128 MB — safe for 1 GB VMs (e.g. t3.micro)
    AUTO_RX_MODE="light"
fi

if [[ -z "$RANDOMX_MODE" ]]; then
    RANDOMX_MODE="$AUTO_RX_MODE"
fi

# Never lock 2.3+ GB of Huge Pages if RandomX light mode is explicitly selected
if [[ "$RANDOMX_MODE" == "light" ]] && (( HUGEPAGES > 128 )); then
    HUGEPAGES=128
fi

echo "[+] Configuring Huge Pages (${HUGEPAGES} pages / $((HUGEPAGES * 2)) MB across ${NUMA_NODES} NUMA node(s) for ${AVAIL_MEM_MB} MB available RAM; RandomX mode: ${RANDOMX_MODE})..."
sysctl -w "vm.nr_hugepages=${HUGEPAGES}" >/dev/null 2>&1 || true
cat << EOF > /etc/sysctl.d/99-hugepages.conf
vm.nr_hugepages=${HUGEPAGES}
EOF

# Resolve auto-tuned RandomX / CPU runtime flags
ACTUAL_HP=$(awk '/^HugePages_Total:/ { print $2 }' /proc/meminfo 2>/dev/null || echo 0)
if ! [[ "$ACTUAL_HP" =~ ^[0-9]+$ ]]; then
    ACTUAL_HP=0
fi

if [[ "$ENABLE_1GB_PAGES" == "auto" ]]; then
    if [[ "$RANDOMX_MODE" != "light" ]] && grep -qw "pdpe1gb" /proc/cpuinfo 2>/dev/null && (( AVAIL_MEM_MB >= NUMA_NODES * 6144 )); then
        ENABLE_1GB_PAGES=1
    else
        ENABLE_1GB_PAGES=0
    fi
fi

if [[ "$ENABLE_HUGEPAGES_JIT" == "auto" ]]; then
    if [[ "$RANDOMX_MODE" != "light" ]] && (( ACTUAL_HP >= 64 )); then
        ENABLE_HUGEPAGES_JIT=1
    else
        ENABLE_HUGEPAGES_JIT=0
    fi
fi

if [[ "$CPU_YIELD" == "auto" ]]; then
    if (( CPU_HINT == 100 )); then
        CPU_YIELD=0
    else
        CPU_YIELD=1
    fi
fi

if [[ "$CACHE_QOS" == "auto" ]]; then
    if (( CPU_HINT < 100 )) && grep -q "GenuineIntel" /proc/cpuinfo 2>/dev/null && grep -qw "cat_l3" /proc/cpuinfo 2>/dev/null; then
        CACHE_QOS=1
    else
        CACHE_QOS=0
    fi
fi

ARCH=$(uname -m)

# 4. Configure MSR Kernel Module (x86_64 only; Permanent & Immediate)
if [[ "$ARCH" == "x86_64" ]]; then
    echo "[+] Configuring MSR driver with allow_writes=on..."
    modprobe msr allow_writes=on >/dev/null 2>&1 || true
    cat << 'EOF' > /etc/modules-load.d/msr.conf
msr
EOF
    if ! grep -qxF "options msr allow_writes=on" /etc/modprobe.d/msr.conf 2>/dev/null; then
        echo "options msr allow_writes=on" >> /etc/modprobe.d/msr.conf
    fi
fi

# 5. Configure Unlimited Memory Locking
cat << 'EOF' > /etc/security/limits.d/99-xmrig.conf
* soft memlock unlimited
* hard memlock unlimited
root soft memlock unlimited
root hard memlock unlimited
EOF

# 6. Detect Architecture & Download Binary
mkdir -p "$INSTALL_DIR"

# Auto-detect latest release tag from GitHub if --version was not explicitly specified
if [[ "$XMRIG_VERSION" == "latest" ]]; then
    LATEST_TAG=$(curl -fsSL "https://api.github.com/repos/asaddon/xmrig/releases/latest" 2>/dev/null \
        | grep -m1 '"tag_name"' | sed -E 's/.*"tag_name":[[:space:]]*"([^"]+)".*/\1/' || true)
    XMRIG_VERSION="${LATEST_TAG:-v6.27.1}"
fi

case "$ARCH" in
    x86_64)
        # Prefer modern GCC 13 + hwloc 2.x build ('lin'); automatically fall back to glibc-2.12
        # static-deps build ('lin-compat') if the host has older glibc or missing shared libs
        DOWNLOAD_URLS=(
            "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-lin.tar.gz"
            "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-lin-compat.tar.gz"
            "https://raw.githubusercontent.com/MoneroOcean/xmrig_setup/master/xmrig.tar.gz"
        )
        ;;
    aarch64|arm64)
        # Static Linux ARM64 release build (runs across Ubuntu, Debian, Oracle Linux, Rocky, Alpine, etc.)
        DOWNLOAD_URLS=(
            "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-lin-arm64.tar.gz"
        )
        ;;
    *)
        echo "[-] Unsupported architecture for prebuilt binary: $ARCH (supported: x86_64, aarch64)."
        exit 1
        ;;
esac

TMP_TAR="/tmp/xmrig-${XMRIG_VERSION}.tar.gz"
TMP_EXTRACT="/tmp/xmrig-extract-$$"
rm -rf "$TMP_TAR" "$TMP_EXTRACT"

DOWNLOADED=0
XMRIG_BIN=""
for URL in "${DOWNLOAD_URLS[@]}"
do
    echo "[+] Downloading: $URL"
    rm -rf "$TMP_TAR" "$TMP_EXTRACT"
    if ! curl -fsSL "$URL" -o "$TMP_TAR"; then
        echo "[!] Download failed, trying next source..."
        continue
    fi

    mkdir -p "$TMP_EXTRACT"
    if ! tar -xzf "$TMP_TAR" -C "$TMP_EXTRACT" 2>/dev/null; then
        echo "[!] Failed to extract archive, trying next source..."
        continue
    fi

    CANDIDATE_BIN=$(find "$TMP_EXTRACT" -type f -name "xmrig" | head -n 1)
    if [[ -z "$CANDIDATE_BIN" ]]; then
        echo "[!] 'xmrig' binary not found in archive, trying next source..."
        continue
    fi

    chmod +x "$CANDIDATE_BIN"
    if "$CANDIDATE_BIN" --version >/dev/null 2>&1; then
        XMRIG_BIN="$CANDIDATE_BIN"
        DOWNLOADED=1
        break
    fi
    echo "[!] Binary incompatible with host libraries, falling back to next source..."
done

if [[ "$DOWNLOADED" -ne 1 || -z "$XMRIG_BIN" ]]; then
    echo "[-] ERROR: Failed to download a compatible XMRig release binary."
    rm -rf "$TMP_TAR" "$TMP_EXTRACT"
    exit 1
fi

systemctl stop xmrig.service >/dev/null 2>&1 || true
cp -f "$XMRIG_BIN" "$INSTALL_DIR/xmrig"
chmod +x "$INSTALL_DIR/xmrig"
rm -rf "$TMP_TAR" "$TMP_EXTRACT"

# Seed config.json if missing or empty so XMRig persists algo-perf benchmarks across reboots
# and enables persistent huge-page scratchpad pooling across MoneroOcean algo switches
if [[ ! -s "$INSTALL_DIR/config.json" ]]; then
    echo '{"cpu":{"memory-pool":true}}' > "$INSTALL_DIR/config.json"
else
    if [[ "$ENABLE_WEBUI" -eq 0 ]]; then
        # Ensure previously saved http.enabled=true is disabled when Web UI is off
        sed -i '/"http": {/,/}/ s/"enabled": true/"enabled": false/' "$INSTALL_DIR/config.json" 2>/dev/null || true
    fi
    if [[ "$ENABLE_LOG_FILE" -eq 0 ]]; then
        # Ensure previously saved log-file is cleared when file logging is off
        sed -i 's/"log-file":[[:space:]]*"[^"]*"/"log-file": null/' "$INSTALL_DIR/config.json" 2>/dev/null || true
    fi
fi

# 7. Configure Systemd Service
echo "[+] Registering Systemd service (xmrig.service)..."
EXEC_CMD="$INSTALL_DIR/xmrig -c $INSTALL_DIR/config.json -o $POOL -u $WALLET --rig-id $RIG_ID --keepalive --tls --cpu-priority $PRIORITY --cpu-max-threads-hint $CPU_HINT --cpu-memory-pool=-1 --randomx-mode=$RANDOMX_MODE --donate-level $DONATE_LEVEL"
if [[ "$ENABLE_1GB_PAGES" -eq 1 ]]; then
    EXEC_CMD="$EXEC_CMD --randomx-1gb-pages"
fi
if [[ "$ENABLE_HUGEPAGES_JIT" -eq 1 ]]; then
    EXEC_CMD="$EXEC_CMD --huge-pages-jit"
fi
if [[ "$CPU_YIELD" -eq 0 ]]; then
    EXEC_CMD="$EXEC_CMD --cpu-no-yield"
fi
if [[ "$CACHE_QOS" -eq 1 ]]; then
    EXEC_CMD="$EXEC_CMD --randomx-cache-qos"
fi
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
    EXEC_CMD="$EXEC_CMD --http-host 0.0.0.0 --http-port $HTTP_PORT"
fi
if [[ "$ENABLE_LOG_FILE" -eq 1 ]]; then
    EXEC_CMD="$EXEC_CMD --log-file $INSTALL_DIR/xmrig.log"
fi

cat << EOF > /etc/systemd/system/xmrig.service
[Unit]
Description=XMRig Background Mining Daemon
After=network.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
ExecStartPre=-/sbin/modprobe msr allow_writes=on
ExecStart=$EXEC_CMD
Restart=always
RestartSec=10
LimitMEMLOCK=infinity
OOMScoreAdjust=1000
CPUSchedulingPolicy=idle

[Install]
WantedBy=multi-user.target
EOF

# 8. Open HTTP API Port in Firewall (only when Web UI is enabled)
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
    echo "[+] Configuring firewall for HTTP API port ${HTTP_PORT}..."
    if command -v ufw &>/dev/null && ufw status | grep -q "Status: active"; then
        ufw allow "${HTTP_PORT}/tcp" comment "XMRig API" >/dev/null 2>&1 || true
    elif command -v firewall-cmd &>/dev/null && firewall-cmd --state &>/dev/null; then
        firewall-cmd --permanent --add-port="${HTTP_PORT}/tcp" >/dev/null 2>&1 || true
        firewall-cmd --reload >/dev/null 2>&1 || true
    fi
fi

# 9. Reload and Start Systemd Service
systemctl daemon-reload
systemctl enable xmrig.service
systemctl restart xmrig.service

SERVER_IP=$(hostname -I 2>/dev/null | awk '{print $1}' || true)
echo "============================================================"
echo "[+] Deployment Complete! Systemd service 'xmrig' is active."
echo "[+] View logs: journalctl -u xmrig -f"
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
    echo "[+] Web GUI  : http://${SERVER_IP:-<SERVER_IP>}:${HTTP_PORT}"
else
    echo "[+] Web GUI  : Disabled (re-run with --webui to enable)"
fi
echo "============================================================"
```

---

## Multi-Server Fleet Deployment (SSH Loop)

If you have multiple headless Linux servers in your datacenter or local network, deploy to all of them at once from your management machine without entering passwords:

### 1. Create an Inventory File (`servers.txt`):
```text
192.168.1.100
192.168.1.101
192.168.1.102
vps.mycloud.com
dedicated.ovh.net
```

### 2. Run the Multi-Host Deployment Loop:
```bash
WALLET="YOUR_WALLET_ADDRESS"
POOL="gulf.moneroocean.stream:20004"

while IFS= read -r host || [[ -n "$host" ]]; do
  # Skip comments or empty lines
  [[ "$host" =~ ^#.*$ || -z "$host" ]] && continue
  
  echo ">>> Deploying to $host..."
  ssh -o StrictHostKeyChecking=no root@"$host" "bash -s" -- \
    --wallet "$WALLET" \
    --pool "$POOL" \
    --hint "100" \
    --non-interactive < deploy-linux.sh &
done < servers.txt

wait
echo "[+] All Linux fleet servers deployed successfully!"
```

---

## Systemd Fleet Management & Controls

Manage the background service remotely or locally using standard Linux `systemctl`:

### Check Real-Time Mining Status:
```bash
systemctl status xmrig
```

### Stream Live Hashrate & Accepted Shares:
```bash
# View systemd journal (always available, auto-rotated)
journalctl -u xmrig -f

# Or, if deployed with --log-file, tail the dedicated log file
tail -f /opt/xmrig/xmrig.log
```

### Temporarily Pause / Stop Mining:
```bash
sudo systemctl stop xmrig
```

### Resume / Start Mining:
```bash
sudo systemctl start xmrig
```

### Disable Auto-Start on Boot:
```bash
sudo systemctl disable xmrig
```

### Re-Enable Auto-Start on Boot:
```bash
sudo systemctl enable xmrig
```

### Completely Uninstall:
Use the built-in `--uninstall` flag to cleanly stop the service, remove `/opt/xmrig`, release Huge Pages memory, and clean up firewall/MSR/sysctl files:
```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- --uninstall
```

---

## Hardware Performance Tuning

### 1. AMD Ryzen 3000 / 5000 / 7000 / 9000 (MSR Prefetcher Tuning)
On AMD Ryzen processors, XMRig can automatically disable hardware prefetchers for a **~10–15% hashrate increase**.

Because `deploy-linux.sh` configures `ExecStartPre=-/sbin/modprobe msr allow_writes=on`, XMRig handles this automatically upon service launch (and safely ignores the pre-step on cloud VMs where MSR access is unavailable).

Verify MSR status in your log:
```bash
journalctl -u xmrig | grep -i "msr"
```
Expected output:
```text
[2026-11-30 22:00:00.000]  msr      register values for "ryzen_19h" preset has been set successfully (15 ms)
```

### 2. 1GB Huge Pages (Extreme Memory Performance)
On Linux systems with high RAM counts, 1GB huge pages can reduce TLB cache misses:

1. Edit `/etc/default/grub` and add to `GRUB_CMDLINE_LINUX_DEFAULT`:
   ```text
   default_hugepagesz=1GB hugepagesz=1G hugepages=3
   ```
2. Update grub and reboot:
   ```bash
   sudo update-grub
   sudo reboot
   ```
3. XMRig will automatically detect `1GB PAGES 100%`.

---

## Troubleshooting & Verification

| Symptom / Log Entry | Cause | Resolution |
| :--- | :--- | :--- |
| `HUGE PAGES unavailable` | Memory fragmented or permission denied | Verify `/etc/security/limits.d/99-xmrig.conf` has `memlock unlimited` and reboot. |
| `not enough memory for RandomX dataset` | Server has < 2.5 GB free RAM (e.g. 1–2 GB VM) | Normal on small VMs — XMRig falls back to slow mode and MoneroOcean switches to lighter algos (`panthera`, `argon2`, `cn-pico`). `deploy-linux.sh` automatically caps Huge Pages on < 3 GB servers to avoid OOM. |
| `FAILED TO APPLY MSR MOD` | Secure Boot active, cloud hypervisor restriction, or `msr.allow_writes` blocked | On bare metal, run `echo 1 > /sys/module/msr/parameters/allow_writes` or disable Secure Boot in UEFI. On cloud VMs this is harmless and expected. |
| `HTTP API bind failed` | Port 18080 already in use by another app | Re-run with `--http-port 18081` (or disable with `--no-webui`). |
| `Failed to fetch` on web dashboard | Web UI disabled by default or firewall blocking port | Re-run with `--webui` to enable port `18080` and open UFW/Firewalld, and ensure your cloud Security Group allows inbound TCP `18080`. |

> [!WARNING]
> **Burstable Cloud Instances (e.g. AWS `t3.micro` / `t3.small`):**
> AWS `t3.*` instances default to **T3 Unlimited**, which bills extra per vCPU-hour once burst CPU credits deplete (~1–2 hours of continuous mining). Avoid mining on burstable instances or verify your credit specification is set to `Standard`.
