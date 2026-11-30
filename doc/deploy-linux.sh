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
  echo "[-] Example: sudo bash deploy-linux.sh --wallet 4Arsu3rcec1Tnu3g... --hint 100"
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
