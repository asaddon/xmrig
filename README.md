# XMRig

[![Github All Releases](https://img.shields.io/github/downloads/asaddon/xmrig/total.svg)](https://github.com/asaddon/xmrig/releases)
[![GitHub release](https://img.shields.io/github/release/asaddon/xmrig/all.svg)](https://github.com/asaddon/xmrig/releases)
[![GitHub Release Date](https://img.shields.io/github/release-date/asaddon/xmrig.svg)](https://github.com/asaddon/xmrig/releases)
[![GitHub license](https://img.shields.io/github/license/asaddon/xmrig.svg)](https://github.com/asaddon/xmrig/blob/master/LICENSE)
[![GitHub stars](https://img.shields.io/github/stars/asaddon/xmrig.svg)](https://github.com/asaddon/xmrig/stargazers)
[![GitHub forks](https://img.shields.io/github/forks/asaddon/xmrig.svg)](https://github.com/asaddon/xmrig/network)

XMRig is a high performance, open source, cross platform RandomX, KawPow, CryptoNight and [GhostRider](https://github.com/xmrig/xmrig/tree/master/src/crypto/ghostrider#readme) unified CPU/GPU miner and [RandomX benchmark](https://xmrig.com/benchmark). Official binaries are available for Windows, Linux, macOS and FreeBSD.

## Mining backends

- **CPU** (x86/x64/ARMv7/ARMv8/RISC-V)
- **OpenCL** for AMD GPUs.
- **CUDA** for NVIDIA GPUs via external [CUDA plugin](https://github.com/xmrig/xmrig-cuda).

## Download

- **[Binary releases](https://github.com/asaddon/xmrig/releases)**
- **[Build from source](https://xmrig.com/docs/miner/build)**

## Usage

The preferred way to configure the miner is the [JSON config file](https://xmrig.com/docs/miner/config) as it is more flexible and human friendly. The [command line interface](https://xmrig.com/docs/miner/command-line-options) does not cover all features, such as mining profiles for different algorithms. Important options can be changed during runtime without miner restart by editing the config file or executing [API](https://xmrig.com/docs/miner/api) calls.

- **[Wizard](https://xmrig.com/wizard)** helps you create initial configuration for the miner.
- **[Workers](http://workers.xmrig.info)** helps manage your miners via HTTP API.

## Hash tests

Run the offline CPU hash suite without pool, API, or miner network dependencies:

```bash
./tests/hash/check.sh
```

The script builds the standalone hash-test binary and runs both the regular known-answer suite and the full RandomX mode checks.

## Automated Deployment & Fleet Guides

Ready-to-use deployment guides and automated 1-line installers with **persistent `algo-perf` calibration** (instant restarts), **available-RAM RandomX & Huge Pages auto-scaling**, **optional HTTP Web UI** (off by default), and **1-command uninstall**:

| Target Platform | Guide | Highlights |
| :--- | :--- | :--- |
| **Docker / Portainer** | **[DOCKER.md](doc/DOCKER.md)** | Multi-arch (`amd64`/`arm64`) image, auto-seeded persistent `/xmrig/config.json`, `SCHED_IDLE` yielding |
| **Linux Servers (Headless)** | **[DEPLOY_LINUX.md](doc/DEPLOY_LINUX.md)** | 1-line systemd installer, RAM-aware Huge Pages + `light`/`auto` mode, `OOMScoreAdjust=1000`, MSR tweaks, `--uninstall` |
| **macOS (Apple Silicon & Intel)** | **[DEPLOY_MACOS.md](doc/DEPLOY_MACOS.md)** | 1-line `launchd` installer (`LaunchDaemon` / `LaunchAgent`), Rosetta-safe `arm64`/`x86_64` auto-detect, battery pause, `--uninstall` |
| **Windows (Standalone / Non-Domain)** | **[DEPLOY_WINDOWS.md](doc/DEPLOY_WINDOWS.md)** | 1-line PowerShell installer (`irm \| iex`), Defender-first exclusions, headless `SYSTEM` Scheduled Task, `-Uninstall` |
| **Windows Active Directory Fleet** | **[DEPLOY_AD.md](doc/DEPLOY_AD.md)** | Zero-WinRM domain-wide automation via Netlogon + SMB + Task Scheduler |

### Quick 1-Line Installers

**Linux (Ubuntu / Debian / CentOS / RHEL / Amazon Linux / Arch):**
```bash
# Interactive install (prompts for Wallet, Rig Name, CPU Hint & Web UI)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash

# Upgrade to latest release + re-calibrate algo-perf
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- --rebench

# Uninstall
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- --uninstall
```

**macOS (Apple Silicon M1–M4 & Intel):**
```bash
# Interactive install as boot-persistent LaunchDaemon (omit sudo for per-user LaunchAgent)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash

# Upgrade to latest release + re-calibrate algo-perf (omit sudo for user LaunchAgent)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash -s -- --rebench

# Uninstall (omit sudo if installed as a user LaunchAgent)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash -s -- --uninstall
```

**Windows (Standalone / Non-Domain — PowerShell as Administrator):**
```powershell
# Interactive install (prompts for Wallet, Rig Name, CPU Hint & Web UI)
irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1 | iex

# Upgrade to latest release + re-calibrate algo-perf
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) -Rebench

# Uninstall
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) -Uninstall
```

### Force Fresh Algorithm Calibration (After Upgrades)

After upgrading to a new release with algorithm/SIMD optimizations, re-calibrate `algo-perf` so MoneroOcean receives your updated benchmark scores (takes ~2–3 minutes once, then persists across restarts):

**Linux (`systemd` — upgrades binary & clears `algo-perf`):**
```bash
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-linux.sh | sudo bash -s -- --rebench
```

**macOS (`launchd` — upgrades binary & clears `algo-perf`):**
```bash
# System LaunchDaemon (installed with sudo)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | sudo bash -s -- --rebench

# User LaunchAgent (installed without sudo)
curl -fsSL https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-macos.sh | bash -s -- --rebench
```

**Windows (PowerShell as Administrator — upgrades binary & clears `algo-perf`):**
```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) -Rebench
```

**Docker** *(clears only `algo-perf` while preserving custom `config.json` settings — run `docker compose pull && docker compose up -d` first if updating the image)*:
```bash
docker stop MoneroOcean && sudo python3 -c 'import json; p="/path/to/config.json"; d=json.load(open(p)); d["algo-perf"]={}; open(p,"w").write(json.dumps(d,indent=4)+"\n")' && docker start MoneroOcean
```

## Docker (MoneroOcean Edition)

This image is built specifically for **MoneroOcean**, with automatic multi-algorithm switching and automatic `config.json` / `algo-perf` persistence when a volume is mounted at `/xmrig`. For Portainer stacks, Compose templates, and performance tuning, see **[DOCKER.md](doc/DOCKER.md)**.

- **Docker Hub:**
  - **[asaddon/xmrig-mo (Primary)](https://hub.docker.com/r/asaddon/xmrig-mo)**
  - **[asaddon/xmrig-moneroocean (Backup)](https://hub.docker.com/r/asaddon/xmrig-moneroocean)**

Pull and run directly from Docker Hub:

```bash
# Run with persistent benchmark storage, custom wallet, and MoneroOcean pool
docker run -d --name MoneroOcean --restart unless-stopped \
  -v xmrig_data:/xmrig \
  -e POOL_URL="gulf.moneroocean.stream:20004" \
  -e WALLET_ADDRESS="YOUR_WALLET_ADDRESS" \
  -e EXTRA_ARGS="--tls --cpu-priority 0 --cpu-max-threads-hint 100" \
  asaddon/xmrig-mo

# Or build locally
docker build -t xmrig-mo .
docker run -d --name MoneroOcean -v xmrig_data:/xmrig xmrig-mo
```

## Donations

- Default donation 1% (1 minute in 100 minutes) can be increased via option `donate-level` or disabled in source code.
- XMR: `4Arsu3rcec1Tnu3gFaNTY19FgzkAVyvasKHHi8myw2LaVGckXXpEe5h52s2JHGyMJXHUtB4Vkrw7PC2YabnmhbYwUtCc5e9`

## Developers

- **[xmrig](https://github.com/xmrig)**
- **[sech1](https://github.com/SChernykh)**

## Contacts

- support@xmrig.com
- [reddit](https://www.reddit.com/user/XMRig/)
- [twitter](https://twitter.com/xmrig_dev)
