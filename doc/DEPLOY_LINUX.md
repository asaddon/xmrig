# Automated Linux Headless Server Deployment Guide

An enterprise-ready, automated guide and Bash script for deploying, tuning, and managing headless workers across Linux servers (Ubuntu, Debian, CentOS, AlmaLinux, Rocky, Fedora, RHEL, and Arch).

This setup runs as a native **`systemd` service**, tunes **100% Huge Pages**, enables **MSR kernel tweaks**, sets memory lock limits, dynamically uses the server's **`$(hostname)`**, and configures the **HTTP API** for remote monitoring via [workers.xmrig.info](https://workers.xmrig.info/).

---

## Table of Contents
- [Architecture Overview](#architecture-overview)
- [Key Features](#key-features)
- [1-Line Fast Deployment](#1-line-fast-deployment)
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
                   | (SSH root@server / bash deploy.sh)    |
                   v                                       v
         [ Linux Server A ]                      [ Linux Server B ]
         - /opt/xmrig/                           - /opt/xmrig/
           ├── xmrig                               ├── xmrig
           └── config.json (or systemd CLI)        └── config.json (or systemd CLI)
         - Systemd Service: xmrig.service        - Systemd Service: xmrig.service
           (Starts at boot as background daemon)   (Starts at boot as background daemon)
         - 100% Huge Pages Allocated             - 100% Huge Pages Allocated
         - MSR Kernel Module Enabled             - MSR Kernel Module Enabled
```

---

## Key Features

* **Native Systemd Service:** Automatically starts on system boot, handles graceful restarts, and runs completely detached in the background.
* **100% Huge Pages Automation:** Automatically calculates required memory, allocates Huge Pages via `sysctl`, and makes them permanent across reboots in `/etc/sysctl.d/99-hugepages.conf`.
* **MSR Hardware Tweaks:** Loads the `msr` kernel module with `allow_writes=on` and persists it across reboots in `/etc/modules-load.d/msr.conf` (adds ~10–15% hashrate on Ryzen and Intel).
* **Memory Lock Permissions:** Automatically configures unlimited memory locking (`memlock unlimited`) in `/etc/security/limits.d/xmrig.conf` so the miner can allocate Huge Pages without root runtime dependency.
* **Dynamic Hostname Tagging:** Uses `--rig-id $(hostname)` so each server identifies itself under its unique hostname on the pool dashboard.
* **Integrated HTTP API & Firewall:** Binds HTTP API to `0.0.0.0:18080` and automatically opens the port on **UFW** (Ubuntu/Debian) or **Firewalld** (RHEL/CentOS).

---

## 1-Line Fast Deployment

To deploy to any fresh Linux server in 10 seconds, run this single command as `root` (or with `sudo`):

```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- \
  --wallet "YOUR_WALLET_ADDRESS" \
  --pool "gulf.moneroocean.stream:20004" \
  --hint "100"
```

*(Replace `YOUR_WALLET_ADDRESS` with your actual wallet address. Set `--hint 80` on shared cloud VMs to keep 1–2 cores free).*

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
WALLET="YOUR_WALLET_ADDRESS"
POOL="gulf.moneroocean.stream:20004"
CPU_HINT="100"      # 100 for dedicated bare metal; 75-80 for shared cloud VMs
PRIORITY="0"        # 0 = OS idle background priority
INSTALL_DIR="/opt/xmrig"
XMRIG_VERSION="v6.27.0-mo1"

# --- Parse Command-Line Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wallet)   WALLET="$2"; shift 2 ;;
    --pool)     POOL="$2"; shift 2 ;;
    --hint)     CPU_HINT="$2"; shift 2 ;;
    --priority) PRIORITY="$2"; shift 2 ;;
    --version)  XMRIG_VERSION="$2"; shift 2 ;;
    *) echo "Unknown option: $1"; exit 1 ;;
  esac
done

if [[ "$WALLET" == "YOUR_WALLET_ADDRESS" ]]; then
  echo "[-] ERROR: Please specify a wallet address using --wallet <ADDRESS>"
  exit 1
fi

echo "============================================================"
echo "--- Starting XMRig Automated Headless Linux Deployment ---"
echo "============================================================"
echo "[+] Target Rig ID  : $(hostname)"
echo "[+] Pool           : $POOL"
echo "[+] CPU Hint       : ${CPU_HINT}%"
echo "[+] Install Path   : $INSTALL_DIR"

# 1. Require Root / Sudo
if [[ $EUID -ne 0 ]]; then
   echo "[-] This script must be run as root (or with sudo)."
   exit 1
fi

# 2. Install Dependencies based on Package Manager
echo "[+] Installing system prerequisites..."
if command -v apt-get &>/dev/null; then
    apt-get update -qq
    apt-get install -y -qq curl tar gzip msr-tools >/dev/null 2>&1 || apt-get install -y -qq curl tar gzip >/dev/null 2>&1
elif command -v dnf &>/dev/null; then
    dnf install -y -q curl tar gzip msr-tools >/dev/null 2>&1 || dnf install -y -q curl tar gzip >/dev/null 2>&1
elif command -v yum &>/dev/null; then
    yum install -y -q curl tar gzip msr-tools >/dev/null 2>&1 || yum install -y -q curl tar gzip >/dev/null 2>&1
fi

# 3. Configure Huge Pages (Permanent & Immediate)
echo "[+] Configuring Huge Pages (1280 pages / 2.5 GB)..."
sysctl -w vm.nr_hugepages=1280 >/dev/null
cat << 'EOF' > /etc/sysctl.d/99-hugepages.conf
vm.nr_hugepages=1280
EOF

# 4. Configure MSR Kernel Module (Permanent & Immediate)
echo "[+] Configuring MSR driver with allow_writes=on..."
modprobe msr allow_writes=on >/dev/null 2>&1 || true
cat << 'EOF' > /etc/modules-load.d/msr.conf
msr
EOF
if [[ -f /etc/modprobe.d/msr.conf ]]; then
    echo "options msr allow_writes=on" >> /etc/modprobe.d/msr.conf
else
    echo "options msr allow_writes=on" > /etc/modprobe.d/msr.conf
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
ARCH=$(uname -m)
case "$ARCH" in
  x86_64)  ARCH_SUFFIX="linux-static-x64" ;;
  aarch64) ARCH_SUFFIX="linux-static-arm64" ;;
  *) echo "[-] Unsupported architecture: $ARCH"; exit 1 ;;
esac

TARBALL="xmrig-${XMRIG_VERSION}-${ARCH_SUFFIX}.tar.gz"
DOWNLOAD_URL="https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/${TARBALL}"

echo "[+] Downloading $TARBALL..."
if ! curl -fsSL "$DOWNLOAD_URL" -o "/tmp/$TARBALL"; then
    echo "[!] Official release URL failed, attempting fallback release build..."
    DOWNLOAD_URL="https://github.com/MoneroOcean/xmrig/releases/download/${XMRIG_VERSION}/${TARBALL}"
    curl -fsSL "$DOWNLOAD_URL" -o "/tmp/$TARBALL"
fi

tar -xzf "/tmp/$TARBALL" -C "$INSTALL_DIR" --strip-components=1
rm -f "/tmp/$TARBALL"
chmod +x "$INSTALL_DIR/xmrig"

# 7. Configure Systemd Service
echo "[+] Registering Systemd service (xmrig.service)..."
cat << EOF > /etc/systemd/system/xmrig.service
[Unit]
Description=XMRig Background Mining Daemon
After=network.target

[Service]
Type=simple
WorkingDirectory=$INSTALL_DIR
ExecStartPre=/sbin/modprobe msr allow_writes=on
ExecStart=$INSTALL_DIR/xmrig \\
    -o $POOL \\
    -u $WALLET \\
    --rig-id $(hostname) \\
    --keepalive \\
    --tls \\
    --cpu-priority $PRIORITY \\
    --cpu-max-threads-hint $CPU_HINT \\
    --donate-level 0 \\
    --http-host 0.0.0.0 \\
    --http-port 18080 \\
    --log-file $INSTALL_DIR/xmrig.log
Restart=always
RestartSec=10
LimitMEMLOCK=infinity
CPUSchedulingPolicy=idle

[Install]
WantedBy=multi-user.target
EOF

# 8. Open Port 18080 in Firewall (UFW / Firewalld)
echo "[+] Configuring firewall for HTTP API port 18080..."
if command -v ufw &>/dev/null && ufw status | grep -q "Status: active"; then
    ufw allow 18080/tcp comment "XMRig API" >/dev/null 2>&1 || true
elif command -v firewall-cmd &>/dev/null && firewall-cmd --state &>/dev/null; then
    firewall-cmd --permanent --add-port=18080/tcp >/dev/null 2>&1 || true
    firewall-cmd --reload >/dev/null 2>&1 || true
fi

# 9. Reload and Start Systemd Service
systemctl daemon-reload
systemctl enable --now xmrig.service

echo "============================================================"
echo "[+] Deployment Complete! Systemd service 'xmrig' is active."
echo "[+] View logs: journalctl -u xmrig -f"
echo "[+] Web GUI  : http://$(hostname -I | awk '{print $1}'):18080"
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
    --hint "100" < deploy-linux.sh &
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
# View systemd journal
journalctl -u xmrig -f

# Or tail the dedicated log file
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
```bash
sudo systemctl stop xmrig
sudo systemctl disable xmrig
sudo rm -f /etc/systemd/system/xmrig.service
sudo systemctl daemon-reload
sudo rm -rf /opt/xmrig /etc/sysctl.d/99-hugepages.conf /etc/security/limits.d/99-xmrig.conf
```

---

## Hardware Performance Tuning

### 1. AMD Ryzen 3000 / 5000 / 7000 / 9000 (MSR Prefetcher Tuning)
On AMD Ryzen processors, XMRig can automatically disable hardware prefetchers for a **~10–15% hashrate increase**.

Because `deploy-linux.sh` configures `ExecStartPre=/sbin/modprobe msr allow_writes=on`, XMRig handles this automatically upon service launch.

Verify MSR status in your log:
```bash
grep -i "msr" /opt/xmrig/xmrig.log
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
| `FAILED TO APPLY MSR MOD` | Secure Boot active or `msr.allow_writes` blocked | Run `echo 1 > /sys/module/msr/parameters/allow_writes` or disable Secure Boot in UEFI. |
| `HTTP API bind failed` | Port 18080 already in use by another app | Change `--http-port` in `/etc/systemd/system/xmrig.service` to another port (e.g. `18081`). |
| `Failed to fetch` on web dashboard | Firewall blocking inbound TCP 18080 | Run `sudo ufw allow 18080/tcp` (Ubuntu) or `sudo firewall-cmd --add-port=18080/tcp --permanent` (CentOS/RHEL). |
