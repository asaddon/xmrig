#!/usr/bin/env bash
# =====================================================================
# Script: deploy-linux.sh
# Description: Automated, Self-Healing Linux Fleet Deployment for XMRig
# Supports: Ubuntu, Debian, CentOS, RHEL, AlmaLinux, Rocky, Fedora, Arch
# =====================================================================

set -e

# --- Default Configuration ---
WALLET="4Arsu3rcec1Tnu3gFaNTY19FgzkAVyvasKHHi8myw2LaVGckXXpEe5h52s2JHGyMJXHUtB4Vkrw7PC2YabnmhbYwUtCc5e9"
POOL="gulf.moneroocean.stream:20004"
RIG_ID="$(hostname)"
CPU_HINT="100"      # 100 for dedicated bare metal; 75-80 for shared cloud VMs
PRIORITY="0"        # 0 = OS idle background priority
ENABLE_WEBUI="0"    # 0 = disabled (default), 1 = enabled
HTTP_PORT="18080"
RANDOMX_MODE=""     # empty = auto-select based on available RAM (auto vs light)
INSTALL_DIR="/opt/xmrig"
XMRIG_VERSION="latest"

WALLET_SET=0
RIG_ID_SET=0
CPU_HINT_SET=0
WEBUI_SET=0
NON_INTERACTIVE=0
UNINSTALL=0

# --- Parse Command-Line Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wallet)             WALLET="$2"; WALLET_SET=1; shift 2 ;;
    --pool)               POOL="$2"; shift 2 ;;
    --rig-id)             RIG_ID="$2"; RIG_ID_SET=1; shift 2 ;;
    --hint)               CPU_HINT="$2"; CPU_HINT_SET=1; shift 2 ;;
    --priority)           PRIORITY="$2"; shift 2 ;;
    --randomx-mode)       RANDOMX_MODE="$2"; shift 2 ;;
    --webui|--enable-webui)    ENABLE_WEBUI=1; WEBUI_SET=1; shift 1 ;;
    --no-webui|--disable-webui) ENABLE_WEBUI=0; WEBUI_SET=1; shift 1 ;;
    --http-port)          HTTP_PORT="$2"; ENABLE_WEBUI=1; WEBUI_SET=1; shift 2 ;;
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
elif command -v dnf &>/dev/null; then
    dnf install -y -q curl tar gzip msr-tools >/dev/null 2>&1 || dnf install -y -q curl tar gzip >/dev/null 2>&1
elif command -v yum &>/dev/null; then
    yum install -y -q curl tar gzip msr-tools >/dev/null 2>&1 || yum install -y -q curl tar gzip >/dev/null 2>&1
fi

# 3. Configure Huge Pages & RandomX Mode (Auto-scaled by Available RAM)
# Stop any running xmrig first so its memory is counted as available on re-runs
systemctl stop xmrig.service >/dev/null 2>&1 || true

AVAIL_MEM_MB=$(awk '
  /^MemAvailable:/    { avail=$2 }
  /^HugePages_Total:/ { hp_tot=$2 }
  /^Hugepagesize:/    { hp_kb=$2 }
  END { print int((avail + (hp_tot * hp_kb)) / 1024) }
' /proc/meminfo 2>/dev/null || echo 0)

if (( AVAIL_MEM_MB >= 4200 )); then
    HUGEPAGES=1280          # 2.5 GB — full RandomX fast dataset + scratchpads (leaves >= 1.6 GB free)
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

# Never lock 2.3 GB of Huge Pages if RandomX light mode is explicitly selected
if [[ "$RANDOMX_MODE" == "light" ]] && (( HUGEPAGES > 128 )); then
    HUGEPAGES=128
fi

echo "[+] Configuring Huge Pages (${HUGEPAGES} pages / $((HUGEPAGES * 2)) MB for ${AVAIL_MEM_MB} MB available RAM; RandomX mode: ${RANDOMX_MODE})..."
sysctl -w "vm.nr_hugepages=${HUGEPAGES}" >/dev/null 2>&1 || true
cat << EOF > /etc/sysctl.d/99-hugepages.conf
vm.nr_hugepages=${HUGEPAGES}
EOF

# 4. Configure MSR Kernel Module (Permanent & Immediate)
echo "[+] Configuring MSR driver with allow_writes=on..."
modprobe msr allow_writes=on >/dev/null 2>&1 || true
cat << 'EOF' > /etc/modules-load.d/msr.conf
msr
EOF
if ! grep -qxF "options msr allow_writes=on" /etc/modprobe.d/msr.conf 2>/dev/null; then
    echo "options msr allow_writes=on" >> /etc/modprobe.d/msr.conf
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
if [[ "$ARCH" != "x86_64" ]]; then
    echo "[-] Unsupported architecture for prebuilt binary: $ARCH (only x86_64 is currently packaged)."
    echo "[-] For ARM64 servers, use the multi-arch Docker image: asaddon/xmrig-mo:latest"
    exit 1
fi

# Auto-detect latest release tag from GitHub if --version was not explicitly specified
if [[ "$XMRIG_VERSION" == "latest" ]]; then
    LATEST_TAG=$(curl -fsSL "https://api.github.com/repos/asaddon/xmrig/releases/latest" 2>/dev/null \
        | grep -m1 '"tag_name"' | sed -E 's/.*"tag_name":[[:space:]]*"([^"]+)".*/\1/' || true)
    XMRIG_VERSION="${LATEST_TAG:-v6.27.1}"
fi

TMP_TAR="/tmp/xmrig-${XMRIG_VERSION}.tar.gz"
TMP_EXTRACT="/tmp/xmrig-extract-$$"
rm -rf "$TMP_TAR" "$TMP_EXTRACT"

DOWNLOADED=0
for URL in \
    "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-lin-compat.tar.gz" \
    "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-lin.tar.gz" \
    "https://raw.githubusercontent.com/MoneroOcean/xmrig_setup/master/xmrig.tar.gz"
do
    echo "[+] Downloading: $URL"
    if curl -fsSL "$URL" -o "$TMP_TAR"; then
        DOWNLOADED=1
        break
    fi
    echo "[!] Download failed, trying next source..."
done

if [[ "$DOWNLOADED" -ne 1 ]]; then
    echo "[-] ERROR: Failed to download XMRig release binary."
    exit 1
fi

mkdir -p "$TMP_EXTRACT"
tar -xzf "$TMP_TAR" -C "$TMP_EXTRACT"
XMRIG_BIN=$(find "$TMP_EXTRACT" -type f -name "xmrig" | head -n 1)
if [[ -z "$XMRIG_BIN" ]]; then
    echo "[-] ERROR: 'xmrig' binary not found inside downloaded archive."
    rm -rf "$TMP_TAR" "$TMP_EXTRACT"
    exit 1
fi

systemctl stop xmrig.service >/dev/null 2>&1 || true
cp -f "$XMRIG_BIN" "$INSTALL_DIR/xmrig"
chmod +x "$INSTALL_DIR/xmrig"
rm -rf "$TMP_TAR" "$TMP_EXTRACT"

# Seed config.json if missing or empty so XMRig persists algo-perf benchmarks across reboots
if [[ ! -s "$INSTALL_DIR/config.json" ]]; then
    echo "{}" > "$INSTALL_DIR/config.json"
elif [[ "$ENABLE_WEBUI" -eq 0 ]]; then
    # Ensure previously saved http.enabled=true is disabled when Web UI is off
    sed -i '/"http": {/,/}/ s/"enabled": true/"enabled": false/' "$INSTALL_DIR/config.json" 2>/dev/null || true
fi

# 7. Configure Systemd Service
echo "[+] Registering Systemd service (xmrig.service)..."
EXEC_CMD="$INSTALL_DIR/xmrig -c $INSTALL_DIR/config.json -o $POOL -u $WALLET --rig-id $RIG_ID --keepalive --tls --cpu-priority $PRIORITY --cpu-max-threads-hint $CPU_HINT --randomx-mode=$RANDOMX_MODE --donate-level 0"
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
    EXEC_CMD="$EXEC_CMD --http-host 0.0.0.0 --http-port $HTTP_PORT"
fi
EXEC_CMD="$EXEC_CMD --log-file $INSTALL_DIR/xmrig.log"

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
