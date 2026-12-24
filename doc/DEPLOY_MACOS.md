# macOS 1-Line Deployment Guide (Apple Silicon & Intel)

An automated, zero-prerequisite deployment script for **macOS** (**Apple Silicon M1/M2/M3/M4** and **Intel x86_64**).

The script runs as a native **`launchd`** background service — either a **system-wide `LaunchDaemon`** (starts at boot before login when run with `sudo`) or a **per-user `LaunchAgent`** (starts at user login when run without `sudo`). It automatically detects Apple Silicon even from a Rosetta 2 shell, clears Gatekeeper quarantine attributes, persists **`algo-perf` benchmarks** in `config.json`, auto-selects **RandomX mode** from available RAM, pauses automatically on MacBook battery power, keeps the **Web UI / HTTP API off by default**, and supports a clean **1-line `--uninstall`**.

---

## Table of Contents
- [Key Features](#key-features)
- [1-Line Fast Deployment](#1-line-fast-deployment)
- [CLI Options Reference](#cli-options-reference)
- [Management & Controls](#management--controls)
- [Always-On Mac Server Tips](#always-on-mac-server-tips)
- [Troubleshooting](#troubleshooting)

---

## Key Features

* **True 1-Line Install (`curl | bash`):** No Homebrew, Xcode, or manual tarball extraction needed — macOS release binaries statically bundle `hwloc`, `OpenSSL`, and `libuv`.
* **Rosetta-Safe Architecture Auto-Detection:** Uses `sysctl hw.optional.arm64` so Apple Silicon Macs always download the native `arm64` (`-mac.tar.gz`) build (with Phase 2 NEON & ARMv8 Crypto SIMD kernels) even if run inside a Rosetta 2 terminal, while Intel Macs fetch `-mac-intel.tar.gz`.
* **Dual Service Mode (`LaunchDaemon` or `LaunchAgent`):**
  * **With `sudo` (System `LaunchDaemon`):** Installs to `/opt/xmrig` and `/Library/LaunchDaemons/com.xmrig.miner.plist` — starts automatically at boot before anyone logs in (best for Mac mini, Mac Studio, or headless Macs).
  * **Without `sudo` (User `LaunchAgent`):** Installs to `~/.local/share/xmrig` and `~/Library/LaunchAgents/com.xmrig.miner.plist` — zero admin privileges required (best for personal MacBooks).
* **Full Performance + Desktop Responsiveness:** Runs at `Nice = 19`, `LowPriorityIO = true`, and `--cpu-priority 0` so foreground apps preempt XMRig immediately without locking threads to Efficiency cores on Apple Silicon. *(Pass `--background-qos` if you specifically want silent E-core-only mining via `ProcessType=Background`.)*
* **MacBook Battery & Idle Protection:** Enables `--pause-on-battery` by default (zero impact on desktop Macs plugged into AC power; disable with `--no-pause-on-battery`), and optionally supports `--pause-on-active <SEC>` to mine only while the Mac is idle.
* **Persistent Benchmark Calibration & Memory Pool:** Auto-seeds `config.json` with `{"cpu":{"memory-pool":true}}` (preserving any existing `algo-perf` table across updates) and passes `--cpu-memory-pool=-1`.
* **Available-RAM RandomX Auto-Scaling:** Reads live `vm_stat` reclaimable memory and selects `--randomx-mode=auto` when `>= 3.4 GB` is available, or `--randomx-mode=light` on memory-constrained Macs.
* **Gatekeeper & Code Signature Cleanliness:** Strips `com.apple.quarantine` extended attributes and verifies ad-hoc code signing automatically so macOS never blocks execution.
* **Optional Web UI / HTTP API (Off by Default):** Disabled by default for security. Answer `y` at the prompt or pass `--webui` to bind `0.0.0.0:18080` (and allow `xmrig` through the macOS Application Firewall in system mode).

---

## 1-Line Fast Deployment

### Interactive Install — System LaunchDaemon (Starts at Boot, Recommended for Mac mini / Studio)
Prompts for Wallet Address, Rig Name, CPU Hint, and Web UI toggle (press **Enter** to accept defaults):

```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash
```

### Interactive Install — User LaunchAgent (No `sudo` Required, Great for Personal MacBooks)
```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | bash
```

### Non-Interactive Install (Custom Flags)
Pass flags directly without prompts:

```bash
# Dedicated Mac mini / Mac Studio (100% threads, no yield, Web UI enabled)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash -s -- \
  --wallet "YOUR_WALLET_ADDRESS" \
  --rig-id "Mac-Studio" \
  --hint 100 \
  --no-yield \
  --webui \
  -y
```

```bash
# Personal MacBook (user LaunchAgent, 75% threads, pauses on battery & while actively typing/mousing)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | bash -s -- \
  --wallet "YOUR_WALLET_ADDRESS" \
  --rig-id "MacBook-Pro" \
  --hint 75 \
  --pause-on-active 120 \
  --no-webui \
  -y
```

### 1-Line Complete Uninstall
```bash
# If installed with sudo (System LaunchDaemon):
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash -s -- --uninstall

# If installed without sudo (User LaunchAgent):
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | bash -s -- --uninstall
```

---

## CLI Options Reference

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--wallet <ADDR>` | Built-in default wallet | Monero payout address (prompted if omitted). |
| `--pool <HOST:PORT>` | Auto (`gulf.moneroocean.stream:20001..20064`) | Stratum pool URL (TLS enabled; port auto-selected from active thread count when omitted; pass `:443` on restricted networks). |
| `--rig-id <NAME>` | macOS `LocalHostName` | Worker name displayed on the pool dashboard. |
| `--hint <1-100>` | `75` | `--cpu-max-threads-hint` percentage (`75` desktop/laptop, `100` dedicated server). |
| `--priority <0-5>` | `0` | Process CPU priority (`0` = idle / `nice 19`). |
| `--donate-level <0-100>` | `1` (`0` on default wallet) | Dev donation percentage (`0-100`). |
| `--randomx-mode <MODE>` | Auto-detected | Force `auto`, `fast`, or `light` (`light` is chosen automatically when available RAM < 3.4 GB). |
| `--randomx-prefetch-mode <0-3>` | XMRig default (`1`) | RandomX scratchpad prefetch mode (`0=off`, `1=prefetcht0`, `2=prefetchnta`, `3=mov`). |
| `--no-yield` / `--yield` | `--yield` | Pass `--cpu-no-yield` on dedicated Macs for slightly higher hashrate (keep `--yield` on interactive desktops). |
| `--pause-on-battery` / `--no-pause-on-battery` | Enabled | Automatically pause when running on MacBook battery power. |
| `--pause-on-active <SEC>` | Disabled | Pause mining while user input is active; resume after `<SEC>` seconds of inactivity. |
| `--background-qos` | Off | Set launchd `ProcessType=Background` (ultra-quiet E-core-only mode on Apple Silicon; significantly lower hashrate). |
| `--webui` / `--no-webui` | Disabled | Enable or disable HTTP API (`0.0.0.0:18080`) for [workers.xmrig.info](https://workers.xmrig.info/). |
| `--http-port <PORT>` | `18080` | Custom HTTP API port (automatically enables Web UI). |
| `--log-file` / `--no-log-file` | Disabled | Write miner output to `<install-dir>/xmrig.log` (off by default to avoid continuous SSD writes). |
| `--install-dir <PATH>` | `/opt/xmrig` (root) or `~/.local/share/xmrig` (user) | Custom installation directory. |
| `--user` | Auto | Explicitly target user `LaunchAgent` scope (run without `sudo`). |
| `--version <TAG>` | `latest` | Pin a specific GitHub release tag (e.g. `v6.27.3`). |
| `--rebench` | Off | Clear cached `algo-perf` scores during install/upgrade to force a fresh benchmark calibration. |
| `-y`, `--non-interactive` | Off | Skip all prompts and use defaults/flags. |
| `--uninstall` | Off | Stop and unload the launchd service, remove firewall rule, and delete the install folder. |

---

## Management & Controls

Replace `system` with `gui/$(id -u)` (and omit `sudo`) if you installed as a **User LaunchAgent** (where the install dir is `~/.local/share/xmrig`).

### Check Service & Process Status
```bash
# System LaunchDaemon
sudo launchctl print system/com.xmrig.miner | head -n 30
pgrep -fl xmrig

# User LaunchAgent
launchctl print "gui/$(id -u)/com.xmrig.miner" | head -n 30
```

### Stream Live Miner Log *(when deployed with `--log-file`)*
```bash
tail -f /opt/xmrig/xmrig.log
```

### Restart Mining
```bash
# System LaunchDaemon
sudo launchctl kickstart -k system/com.xmrig.miner

# User LaunchAgent
launchctl kickstart -k "gui/$(id -u)/com.xmrig.miner"
```

### Temporarily Stop / Start Mining
```bash
# Stop (System LaunchDaemon)
sudo launchctl bootout system/com.xmrig.miner

# Start again
sudo launchctl bootstrap system /Library/LaunchDaemons/com.xmrig.miner.plist
```

### Force a Fresh Algorithm Calibration
```bash
sudo launchctl bootout system/com.xmrig.miner
echo '{"cpu":{"memory-pool":true}}' | sudo tee /opt/xmrig/config.json >/dev/null
sudo launchctl bootstrap system /Library/LaunchDaemons/com.xmrig.miner.plist
```

---

## Always-On Mac Server Tips

If you are running XMRig on a dedicated **Mac mini** or **Mac Studio**:

1. **Prevent Automatic Sleep (AC power):**
   ```bash
   sudo pmset -c sleep 0 disksleep 0 autorestart 1
   ```
   - `sleep 0`: prevents macOS from sleeping while mining.
   - `autorestart 1`: automatically boots back up after a power outage.
2. **Use `sudo` (`LaunchDaemon`) Mode:** Ensures XMRig starts immediately after reboot without waiting for a GUI login.
3. **Avoid `--background-qos` unless you want E-cores only:** By default, the installer omits `ProcessType=Background` and uses `Nice = 19` so Apple Silicon P-cores and E-cores both mine at full speed while still yielding immediately to interactive tasks.

---

## Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| Service stopped or shows `EX_CONFIG` in `launchctl print` | Startup error in `xmrig` | Check `/opt/xmrig/xmrig.err.log` (or `~/.local/share/xmrig/xmrig.err.log`) for error details. |
| Very low hashrate on Apple Silicon | Installed with `--background-qos` (or running under Rosetta) | Re-run without `--background-qos` so macOS schedules threads onto Performance cores as well as Efficiency cores. |
| Miner pauses unexpectedly on MacBook | Mac is unplugged (`--pause-on-battery` is enabled by default) | Plug into AC power, or re-run with `--no-pause-on-battery` if intentional. |
| `Failed to fetch` on `workers.xmrig.info` | Web UI is disabled by default | Re-run the installer with `--webui` to bind port `18080` and allow `xmrig` in the macOS firewall. |
| Binary killed immediately (`SIGKILL`) | Corrupt download or invalid code signature | Re-run the installer; it strips `com.apple.quarantine` and verifies/applies an ad-hoc `codesign` automatically. |
