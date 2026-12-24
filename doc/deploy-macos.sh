#!/usr/bin/env bash
# =====================================================================
# Script: deploy-macos.sh
# Description: Automated, Self-Healing macOS Deployment for XMRig
# Supports: Apple Silicon (M1/M2/M3/M4 arm64) & Intel (x86_64) macOS
# Modes: System LaunchDaemon (with sudo) or User LaunchAgent (no sudo)
# =====================================================================

set -e

# --- Ensure macOS ---
OS_NAME="$(uname -s)"
if [[ "$OS_NAME" != "Darwin" ]]; then
  echo "[-] This script is intended for macOS (Darwin). Detected: $OS_NAME"
  case "$OS_NAME" in
    Linux) echo "[-] For Linux, use doc/deploy-linux.sh instead." ;;
    MINGW*|MSYS*|CYGWIN*) echo "[-] For Windows, use doc/deploy-windows.ps1 instead." ;;
  esac
  exit 1
fi

# --- Default Configuration ---
DEFAULT_WALLET="4Arsu3rcec1Tnu3gFaNTY19FgzkAVyvasKHHi8myw2LaVGckXXpEe5h52s2JHGyMJXHUtB4Vkrw7PC2YabnmhbYwUtCc5e9"
WALLET="$DEFAULT_WALLET"
POOL="gulf.moneroocean.stream:20004"
RIG_ID="$(scutil --get LocalHostName 2>/dev/null || hostname -s 2>/dev/null || hostname)"
CPU_HINT="75"              # 75 keeps Mac desktops/laptops responsive; 100 for dedicated Mac mini/Studio
PRIORITY="0"               # 0 = lowest OS background priority (nice 19)
DONATE_LEVEL=""            # empty = default (0% for built-in default wallet, 1% otherwise)
ENABLE_WEBUI="0"           # 0 = disabled (default), 1 = enabled
HTTP_PORT="18080"
ENABLE_LOG_FILE="0"        # 0 = disabled (default), 1 = write xmrig.log
RANDOMX_MODE=""            # empty = auto-select based on available RAM (auto vs light)
RANDOMX_PREFETCH_MODE=""   # empty = XMRig default (1); 0=off, 1=prefetcht0, 2=prefetchnta, 3=mov
CPU_YIELD="1"              # 1 = yield on (desktop safe); 0 = --cpu-no-yield
PAUSE_ON_BATTERY="1"       # 1 = pause automatically on MacBook battery power
PAUSE_ON_ACTIVE=""         # empty = disabled; seconds of user inactivity before resuming
BACKGROUND_QOS="0"         # 0 = Nice 19 (uses P+E cores); 1 = launchd ProcessType=Background (E-cores only on Apple Silicon)
FORCE_USER_AGENT="0"       # 0 = auto (LaunchDaemon if sudo, LaunchAgent if non-root); 1 = LaunchAgent
INSTALL_DIR=""             # empty = /opt/xmrig (root) or $HOME/.local/share/xmrig (user)
SERVICE_LABEL="com.xmrig.miner"
XMRIG_VERSION="latest"

WALLET_SET=0
POOL_SET=0
RIG_ID_SET=0
CPU_HINT_SET=0
WEBUI_SET=0
REBENCH=0
NON_INTERACTIVE=0
UNINSTALL=0

# --- Usage Helper ---
print_usage() {
  cat <<'EOF'
Usage: deploy-macos.sh [OPTIONS]

Modes:
  Run with sudo    Installs as a boot-persistent system LaunchDaemon (/Library/LaunchDaemons)
  Run without sudo Installs as a per-user LaunchAgent (~/Library/LaunchAgents)

Options:
  --wallet <ADDR>                  Monero payout address
  --pool <HOST:PORT>               Stratum pool URL (auto-selected MoneroOcean TLS port by default)
  --rig-id <NAME>                  Worker name (default: macOS LocalHostName)
  --hint <1-100>                   CPU max threads hint percentage (default: 75)
  --priority <0-5>                 CPU thread priority (default: 0 = idle / nice 19)
  --donate-level <0-100>           Dev donation percentage
  --randomx-mode <auto|fast|light> Force RandomX mode (default: auto-scaled by available RAM)
  --randomx-prefetch-mode <0-3>    RandomX scratchpad prefetch mode (0=off, 1=t0, 2=nta, 3=mov)
  --no-yield / --yield             Toggle --cpu-no-yield (default: --yield)
  --pause-on-battery               Pause mining on battery power (default: enabled)
  --no-pause-on-battery            Keep mining even on battery power
  --pause-on-active <SEC>          Pause while user is active; resume after SEC seconds idle
  --background-qos                 Set launchd ProcessType=Background (silent E-core-only on Apple Silicon)
  --webui / --no-webui             Enable or disable HTTP Web UI / API (default: disabled)
  --http-port <PORT>               HTTP API port (default: 18080; implies --webui)
  --log-file / --no-log-file       Enable or disable file logging to xmrig.log (default: disabled)
  --install-dir <PATH>             Custom install directory
  --user                           Install/uninstall user LaunchAgent (run without sudo)
  --version <TAG>                  Pin specific release tag (e.g. v6.27.3; default: latest)
  --rebench                        Clear cached algo-perf scores to force fresh calibration on upgrade
  -y, --non-interactive            Skip interactive prompts and use defaults/flags
  --uninstall                      Stop service and remove XMRig cleanly
  -h, --help                       Show this help
EOF
}

# --- Parse Command-Line Arguments ---
while [[ $# -gt 0 ]]; do
  case "$1" in
    --wallet)                       WALLET="$2"; WALLET_SET=1; shift 2 ;;
    --pool)                         POOL="$2"; POOL_SET=1; shift 2 ;;
    --rig-id)                       RIG_ID="$2"; RIG_ID_SET=1; shift 2 ;;
    --hint)                         CPU_HINT="$2"; CPU_HINT_SET=1; shift 2 ;;
    --priority)                     PRIORITY="$2"; shift 2 ;;
    --donate-level)                 DONATE_LEVEL="$2"; shift 2 ;;
    --randomx-mode)                 RANDOMX_MODE="$2"; shift 2 ;;
    --randomx-prefetch-mode|--prefetch-mode) RANDOMX_PREFETCH_MODE="$2"; shift 2 ;;
    --no-yield)                     CPU_YIELD=0; shift 1 ;;
    --yield)                        CPU_YIELD=1; shift 1 ;;
    --pause-on-battery)             PAUSE_ON_BATTERY=1; shift 1 ;;
    --no-pause-on-battery)          PAUSE_ON_BATTERY=0; shift 1 ;;
    --pause-on-active)              PAUSE_ON_ACTIVE="$2"; shift 2 ;;
    --background-qos)               BACKGROUND_QOS=1; shift 1 ;;
    --webui|--enable-webui)         ENABLE_WEBUI=1; WEBUI_SET=1; shift 1 ;;
    --no-webui|--disable-webui)     ENABLE_WEBUI=0; WEBUI_SET=1; shift 1 ;;
    --http-port)                    HTTP_PORT="$2"; ENABLE_WEBUI=1; WEBUI_SET=1; shift 2 ;;
    --log-file|--enable-log-file)   ENABLE_LOG_FILE=1; shift 1 ;;
    --no-log-file)                  ENABLE_LOG_FILE=0; shift 1 ;;
    --install-dir)                  INSTALL_DIR="$2"; shift 2 ;;
    --user)                         FORCE_USER_AGENT=1; shift 1 ;;
    --version)                      XMRIG_VERSION="$2"; shift 2 ;;
    --rebench)                      REBENCH=1; shift 1 ;;
    --uninstall)                    UNINSTALL=1; shift 1 ;;
    -y|--non-interactive)           NON_INTERACTIVE=1; shift 1 ;;
    -h|--help)                      print_usage; exit 0 ;;
    *) echo "Unknown option: $1"; print_usage; exit 1 ;;
  esac
done

# --- Determine Service Scope (System LaunchDaemon vs User LaunchAgent) ---
if [[ "$FORCE_USER_AGENT" -eq 1 ]]; then
  if [[ $EUID -eq 0 ]]; then
    echo "[-] --user mode should be run as your regular macOS user (without sudo)."
    exit 1
  fi
  SERVICE_SCOPE="user"
elif [[ $EUID -eq 0 ]]; then
  SERVICE_SCOPE="system"
else
  SERVICE_SCOPE="user"
fi

if [[ "$SERVICE_SCOPE" == "system" ]]; then
  PLIST_DIR="/Library/LaunchDaemons"
  PLIST_PATH="${PLIST_DIR}/${SERVICE_LABEL}.plist"
  LAUNCHCTL_DOMAIN="system"
  [[ -z "$INSTALL_DIR" ]] && INSTALL_DIR="/opt/xmrig"
else
  PLIST_DIR="${HOME}/Library/LaunchAgents"
  PLIST_PATH="${PLIST_DIR}/${SERVICE_LABEL}.plist"
  LAUNCHCTL_DOMAIN="gui/$(id -u)"
  [[ -z "$INSTALL_DIR" ]] && INSTALL_DIR="${HOME}/.local/share/xmrig"
fi

LAUNCHCTL_TARGET="${LAUNCHCTL_DOMAIN}/${SERVICE_LABEL}"

# --- Guard against unsafe --install-dir values (e.g. /, $HOME, /opt) ---
INSTALL_DIR="${INSTALL_DIR%/}"
case "$INSTALL_DIR" in
  ""|"/"|"/opt"|"/usr"|"/usr/local"|"/System"|"/Library"|"/Applications"|"/Users"|"$HOME"|"$HOME/Library"|"$HOME/.local"|"$HOME/.local/share")
    echo "[-] ERROR: Refusing to use unsafe install directory: '${INSTALL_DIR:-/}'"
    exit 1
    ;;
  /*) ;;
  *)
    echo "[-] ERROR: --install-dir must be an absolute path (got: '$INSTALL_DIR')"
    exit 1
    ;;
esac

# Helper to escape XML entities for launchd plist entries
xml_escape() {
  printf '%s' "$1" | sed -e 's/&/\&amp;/g' -e 's/</\&lt;/g' -e 's/>/\&gt;/g'
}

# Helper to stop and unload launchd service cleanly
stop_service() {
  launchctl bootout "$LAUNCHCTL_TARGET" >/dev/null 2>&1 || true
  if [[ -f "$PLIST_PATH" ]]; then
    launchctl bootout "$LAUNCHCTL_DOMAIN" "$PLIST_PATH" >/dev/null 2>&1 || true
  fi
  # Wait briefly for launchd to finish tearing down the previous instance
  local i=0
  while launchctl print "$LAUNCHCTL_TARGET" >/dev/null 2>&1 && (( i < 10 )); do
    sleep 0.3
    i=$((i + 1))
  done
}

# --- Uninstall Mode ---
if [[ "$UNINSTALL" -eq 1 ]]; then
  echo "============================================================"
  echo "--- Uninstalling XMRig macOS Service (${SERVICE_SCOPE}) ---"
  echo "============================================================"

  echo "[+] Stopping and unloading ${SERVICE_LABEL} (${LAUNCHCTL_DOMAIN})..."
  stop_service
  pkill -f "^${INSTALL_DIR}/xmrig([[:space:]]|\$)" >/dev/null 2>&1 || true
  rm -f "$PLIST_PATH"

  if [[ "$SERVICE_SCOPE" == "system" && -x "/usr/libexec/ApplicationFirewall/socketfilterfw" && -f "$INSTALL_DIR/xmrig" ]]; then
    echo "[+] Removing macOS Application Firewall entry (if present)..."
    /usr/libexec/ApplicationFirewall/socketfilterfw --remove "$INSTALL_DIR/xmrig" >/dev/null 2>&1 || true
  fi

  echo "[+] Removing $INSTALL_DIR..."
  rm -rf "$INSTALL_DIR"

  echo "============================================================"
  echo "[+] XMRig (${SERVICE_SCOPE}) has been completely uninstalled."
  if [[ "$SERVICE_SCOPE" == "user" && -f "/Library/LaunchDaemons/${SERVICE_LABEL}.plist" ]]; then
    echo "[!] Note: A system LaunchDaemon also exists. Run with 'sudo ... --uninstall' to remove it."
  elif [[ "$SERVICE_SCOPE" == "system" && -n "${SUDO_USER:-}" ]]; then
    USER_HOME=$(eval echo "~${SUDO_USER}" 2>/dev/null || true)
    if [[ -n "$USER_HOME" && -f "${USER_HOME}/Library/LaunchAgents/${SERVICE_LABEL}.plist" ]]; then
      echo "[!] Note: A user LaunchAgent also exists for ${SUDO_USER}. Run without sudo with '--uninstall' to remove it."
    fi
  fi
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

# --- Validate Inputs ---
if [[ -z "$WALLET" ]]; then
  echo "[-] ERROR: Wallet address cannot be empty."
  echo "[-] Example: sudo bash deploy-macos.sh --wallet YOUR_WALLET_ADDRESS --rig-id my-mac --hint 75"
  exit 1
fi

if ! [[ "$CPU_HINT" =~ ^[0-9]+$ ]] || (( CPU_HINT < 1 || CPU_HINT > 100 )); then
  echo "[-] ERROR: --hint must be a number between 1 and 100 (got: $CPU_HINT)"
  exit 1
fi

if ! [[ "$PRIORITY" =~ ^[0-5]$ ]]; then
  echo "[-] ERROR: --priority must be a number between 0 and 5 (got: $PRIORITY)"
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

if [[ -n "$RANDOMX_MODE" ]] && [[ "$RANDOMX_MODE" != "auto" && "$RANDOMX_MODE" != "fast" && "$RANDOMX_MODE" != "light" ]]; then
  echo "[-] ERROR: --randomx-mode must be 'auto', 'fast', or 'light' (got: $RANDOMX_MODE)"
  exit 1
fi

if ! [[ "$HTTP_PORT" =~ ^[0-9]+$ ]] || (( HTTP_PORT < 1 || HTTP_PORT > 65535 )); then
  echo "[-] ERROR: --http-port must be between 1 and 65535 (got: $HTTP_PORT)"
  exit 1
fi

if [[ -n "$RANDOMX_PREFETCH_MODE" ]] && ! [[ "$RANDOMX_PREFETCH_MODE" =~ ^[0-3]$ ]]; then
  echo "[-] ERROR: --randomx-prefetch-mode must be 0, 1, 2, or 3 (got: $RANDOMX_PREFETCH_MODE)"
  exit 1
fi

if [[ -n "$PAUSE_ON_ACTIVE" ]] && ( ! [[ "$PAUSE_ON_ACTIVE" =~ ^[0-9]+$ ]] || (( PAUSE_ON_ACTIVE < 1 )) ); then
  echo "[-] ERROR: --pause-on-active must be a positive integer in seconds (got: $PAUSE_ON_ACTIVE)"
  exit 1
fi

# --- Detect Hardware (Architecture, CPU Threads, Available RAM) ---
# Detect Apple Silicon reliably even if invoked from a Rosetta 2 (x86_64) shell
if [[ "$(sysctl -n hw.optional.arm64 2>/dev/null || echo 0)" == "1" ]]; then
  ARCH="arm64"
else
  ARCH="$(uname -m)"
fi

CPU_THREADS="$(sysctl -n hw.logicalcpu 2>/dev/null || echo 4)"
if ! [[ "$CPU_THREADS" =~ ^[0-9]+$ ]] || (( CPU_THREADS < 1 )); then
  CPU_THREADS=4
fi

# Auto-select MoneroOcean TLS port from active thread count when --pool was not explicitly passed
if [[ "$POOL_SET" -eq 0 ]]; then
  ACTIVE_THREADS=$(( (CPU_THREADS * CPU_HINT + 50) / 100 ))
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

# Stop any running xmrig first so its memory is counted as available on re-runs
stop_service

# Warn if the opposite launchd scope (LaunchDaemon vs LaunchAgent) is also installed
if [[ "$SERVICE_SCOPE" == "user" && -f "/Library/LaunchDaemons/${SERVICE_LABEL}.plist" ]]; then
  echo "[!] WARNING: A system LaunchDaemon (/Library/LaunchDaemons/${SERVICE_LABEL}.plist) is also installed."
  echo "[!] Running both scopes at once will launch two XMRig instances. Uninstall the system daemon with 'sudo ... --uninstall'."
elif [[ "$SERVICE_SCOPE" == "system" && -n "${SUDO_USER:-}" ]]; then
  OTHER_USER_HOME=$(eval echo "~${SUDO_USER}" 2>/dev/null || true)
  if [[ -n "$OTHER_USER_HOME" && -f "${OTHER_USER_HOME}/Library/LaunchAgents/${SERVICE_LABEL}.plist" ]]; then
    echo "[!] WARNING: A user LaunchAgent (${OTHER_USER_HOME}/Library/LaunchAgents/${SERVICE_LABEL}.plist) is also installed."
    echo "[!] Running both scopes at once will launch two XMRig instances. Uninstall the user agent without sudo using '--uninstall'."
  fi
fi

PAGE_SIZE="$(sysctl -n hw.pagesize 2>/dev/null || echo 4096)"
TOTAL_MEM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
TOTAL_MEM_MB=$(( TOTAL_MEM_BYTES / 1048576 ))

AVAIL_PAGES=$(vm_stat 2>/dev/null | awk '
  /^Pages free:/        { gsub(/\./, "", $3); sum += $3 }
  /^Pages inactive:/    { gsub(/\./, "", $3); sum += $3 }
  /^Pages speculative:/ { gsub(/\./, "", $3); sum += $3 }
  /^Pages purgeable:/   { gsub(/\./, "", $3); sum += $3 }
  END { print sum + 0 }
')
AVAIL_MEM_MB=$(( (AVAIL_PAGES * PAGE_SIZE) / 1048576 ))

if (( AVAIL_MEM_MB >= 3400 )); then
  AUTO_RX_MODE="auto"
else
  AUTO_RX_MODE="light"
fi

if [[ -z "$RANDOMX_MODE" ]]; then
  RANDOMX_MODE="$AUTO_RX_MODE"
fi

echo "============================================================"
echo "--- Starting XMRig Automated macOS Deployment ---"
echo "============================================================"
echo "[+] Service Scope  : ${SERVICE_SCOPE} (${PLIST_PATH})"
echo "[+] Architecture   : ${ARCH} (${CPU_THREADS} logical CPUs)"
echo "[+] Memory         : ${AVAIL_MEM_MB} MB available / ${TOTAL_MEM_MB} MB total (RandomX mode: ${RANDOMX_MODE})"
echo "[+] Target Rig ID  : $RIG_ID"
echo "[+] Pool           : $POOL"
echo "[+] CPU Hint       : ${CPU_HINT}%"
if [[ "$PAUSE_ON_BATTERY" -eq 1 ]]; then
  echo "[+] Battery Pause  : Enabled (--pause-on-battery)"
else
  echo "[+] Battery Pause  : Disabled"
fi
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
  echo "[+] Web UI / API   : Enabled (port $HTTP_PORT)"
else
  echo "[+] Web UI / API   : Disabled"
fi
echo "[+] Install Path   : $INSTALL_DIR"

# --- Download & Verify Release Binary ---
mkdir -p "$INSTALL_DIR"

if [[ "$XMRIG_VERSION" == "latest" ]]; then
  LATEST_TAG=$(curl -fsSL "https://api.github.com/repos/asaddon/xmrig/releases/latest" 2>/dev/null \
    | grep -m1 '"tag_name"' | sed -E 's/.*"tag_name":[[:space:]]*"([^"]+)".*/\1/' || true)
  XMRIG_VERSION="${LATEST_TAG:-v6.27.3}"
fi

case "$ARCH" in
  arm64)
    DOWNLOAD_URLS=(
      "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-mac.tar.gz"
    )
    ;;
  x86_64)
    DOWNLOAD_URLS=(
      "https://github.com/asaddon/xmrig/releases/download/${XMRIG_VERSION}/xmrig-${XMRIG_VERSION}-mac-intel.tar.gz"
    )
    ;;
  *)
    echo "[-] Unsupported macOS architecture: $ARCH (supported: arm64, x86_64)."
    exit 1
    ;;
esac

TMP_TAR="/tmp/xmrig-${XMRIG_VERSION}-$$.tar.gz"
TMP_EXTRACT="/tmp/xmrig-extract-$$"
trap 'rm -rf "$TMP_TAR" "$TMP_EXTRACT"' EXIT

DOWNLOADED=0
XMRIG_BIN=""
for URL in "${DOWNLOAD_URLS[@]}"; do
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
  xattr -dr com.apple.quarantine "$CANDIDATE_BIN" >/dev/null 2>&1 || true

  # Apple Silicon requires at least an ad-hoc code signature to execute Mach-O binaries
  if command -v codesign >/dev/null 2>&1 && ! codesign --verify "$CANDIDATE_BIN" >/dev/null 2>&1; then
    codesign --force --sign - "$CANDIDATE_BIN" >/dev/null 2>&1 || true
  fi

  if "$CANDIDATE_BIN" --version >/dev/null 2>&1; then
    XMRIG_BIN="$CANDIDATE_BIN"
    DOWNLOADED=1
    break
  fi
  echo "[!] Binary failed self-check (--version), trying next source..."
done

if [[ "$DOWNLOADED" -ne 1 || -z "$XMRIG_BIN" ]]; then
  echo "[-] ERROR: Failed to download a compatible macOS XMRig release binary (${XMRIG_VERSION}, ${ARCH})."
  exit 1
fi

cp -f "$XMRIG_BIN" "$INSTALL_DIR/xmrig"
chmod +x "$INSTALL_DIR/xmrig"
xattr -dr com.apple.quarantine "$INSTALL_DIR/xmrig" >/dev/null 2>&1 || true
if command -v codesign >/dev/null 2>&1 && ! codesign --verify "$INSTALL_DIR/xmrig" >/dev/null 2>&1; then
  codesign --force --sign - "$INSTALL_DIR/xmrig" >/dev/null 2>&1 || true
fi

# Seed config.json if missing or empty so XMRig persists algo-perf benchmarks across reboots
# and enables persistent memory pooling across MoneroOcean algo switches
if [[ ! -s "$INSTALL_DIR/config.json" ]]; then
  echo '{"cpu":{"memory-pool":true}}' > "$INSTALL_DIR/config.json"
else
  if [[ "$REBENCH" -eq 1 ]]; then
    echo "[+] Clearing cached algo-perf scores for fresh benchmark calibration..."
    if command -v python3 >/dev/null 2>&1; then
      python3 -c 'import json,sys; p=sys.argv[1]; d=json.load(open(p)); d["algo-perf"]={}; open(p,"w").write(json.dumps(d,indent=4)+"\n")' "$INSTALL_DIR/config.json" 2>/dev/null || echo '{"cpu":{"memory-pool":true}}' > "$INSTALL_DIR/config.json"
    else
      echo '{"cpu":{"memory-pool":true}}' > "$INSTALL_DIR/config.json"
    fi
  fi
  if [[ "$ENABLE_WEBUI" -eq 0 ]]; then
    sed -i '' '/"http": {/,/}/ s/"enabled": true/"enabled": false/' "$INSTALL_DIR/config.json" 2>/dev/null || true
  fi
  if [[ "$ENABLE_LOG_FILE" -eq 0 ]]; then
    sed -i '' 's/"log-file":[[:space:]]*"[^"]*"/"log-file": null/' "$INSTALL_DIR/config.json" 2>/dev/null || true
  fi
fi

# --- Build ProgramArguments for launchd ---
ARGS=(
  "$INSTALL_DIR/xmrig"
  "-c" "$INSTALL_DIR/config.json"
  "-o" "$POOL"
  "-u" "$WALLET"
  "--rig-id" "$RIG_ID"
  "--keepalive"
  "--tls"
  "--cpu-priority" "$PRIORITY"
  "--cpu-max-threads-hint" "$CPU_HINT"
  "--cpu-memory-pool=-1"
  "--randomx-mode=${RANDOMX_MODE}"
  "--donate-level" "$DONATE_LEVEL"
)

if [[ -n "$RANDOMX_PREFETCH_MODE" ]]; then
  ARGS+=("--randomx-prefetch-mode=${RANDOMX_PREFETCH_MODE}")
fi
if [[ "$CPU_YIELD" -eq 0 ]]; then
  ARGS+=("--cpu-no-yield")
fi
if [[ "$PAUSE_ON_BATTERY" -eq 1 ]]; then
  ARGS+=("--pause-on-battery")
fi
if [[ -n "$PAUSE_ON_ACTIVE" ]]; then
  ARGS+=("--pause-on-active=${PAUSE_ON_ACTIVE}")
fi
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
  ARGS+=("--http-host" "0.0.0.0" "--http-port" "$HTTP_PORT")
fi
if [[ "$ENABLE_LOG_FILE" -eq 1 ]]; then
  ARGS+=("--log-file" "$INSTALL_DIR/xmrig.log")
fi

# --- Write launchd Property List ---
echo "[+] Registering launchd service (${SERVICE_LABEL})..."
mkdir -p "$PLIST_DIR"

{
  cat <<'EOF'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0">
<dict>
  <key>Label</key>
EOF
  printf '  <string>%s</string>\n' "$(xml_escape "$SERVICE_LABEL")"
  cat <<'EOF'
  <key>ProgramArguments</key>
  <array>
EOF
  for ARG in "${ARGS[@]}"; do
    printf '    <string>%s</string>\n' "$(xml_escape "$ARG")"
  done
  cat <<'EOF'
  </array>
  <key>WorkingDirectory</key>
EOF
  printf '  <string>%s</string>\n' "$(xml_escape "$INSTALL_DIR")"
  cat <<'EOF'
  <key>RunAtLoad</key>
  <true/>
  <key>KeepAlive</key>
  <true/>
  <key>ThrottleInterval</key>
  <integer>10</integer>
  <key>Nice</key>
  <integer>19</integer>
  <key>LowPriorityIO</key>
  <true/>
EOF
  if [[ "$BACKGROUND_QOS" -eq 1 ]]; then
    cat <<'EOF'
  <key>ProcessType</key>
  <string>Background</string>
EOF
  fi
  cat <<'EOF'
  <key>StandardOutPath</key>
  <string>/dev/null</string>
  <key>StandardErrorPath</key>
EOF
  printf '  <string>%s</string>\n' "$(xml_escape "$INSTALL_DIR/xmrig.err.log")"
  cat <<'EOF'
</dict>
</plist>
EOF
} > "$PLIST_PATH"

if [[ "$SERVICE_SCOPE" == "system" ]]; then
  chown root:wheel "$PLIST_PATH"
fi
chmod 644 "$PLIST_PATH"

# Validate generated plist if plutil is available
if command -v plutil >/dev/null 2>&1; then
  plutil -lint "$PLIST_PATH" >/dev/null
fi

# --- Configure macOS Application Firewall (only when Web UI is enabled in system mode) ---
if [[ "$ENABLE_WEBUI" -eq 1 && "$SERVICE_SCOPE" == "system" && -x "/usr/libexec/ApplicationFirewall/socketfilterfw" ]]; then
  echo "[+] Allowing xmrig through macOS Application Firewall..."
  /usr/libexec/ApplicationFirewall/socketfilterfw --add "$INSTALL_DIR/xmrig" >/dev/null 2>&1 || true
  /usr/libexec/ApplicationFirewall/socketfilterfw --unblockapp "$INSTALL_DIR/xmrig" >/dev/null 2>&1 || true
fi

# --- Load and Start launchd Service ---
launchctl enable "$LAUNCHCTL_TARGET" >/dev/null 2>&1 || true
if ! launchctl bootstrap "$LAUNCHCTL_DOMAIN" "$PLIST_PATH" 2>/dev/null; then
  sleep 1
  launchctl bootstrap "$LAUNCHCTL_DOMAIN" "$PLIST_PATH"
fi
launchctl kickstart -k "$LAUNCHCTL_TARGET" >/dev/null 2>&1 || true

LOCAL_IP=$(ipconfig getifaddr en0 2>/dev/null || ipconfig getifaddr en1 2>/dev/null || true)

echo "============================================================"
echo "[+] Deployment Complete! launchd service '${SERVICE_LABEL}' is active."
echo "[+] Check status : launchctl print ${LAUNCHCTL_TARGET}"
if [[ "$ENABLE_LOG_FILE" -eq 1 ]]; then
  echo "[+] View logs    : tail -f ${INSTALL_DIR}/xmrig.log"
else
  echo "[+] File logging : Disabled (re-run with --log-file to write xmrig.log)"
fi
if [[ "$ENABLE_WEBUI" -eq 1 ]]; then
  echo "[+] Web GUI      : http://${LOCAL_IP:-<MAC_IP>}:${HTTP_PORT}"
else
  echo "[+] Web GUI      : Disabled (re-run with --webui to enable)"
fi
echo "============================================================"
