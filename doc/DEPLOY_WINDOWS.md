# Standalone Windows 1-Line Deployment Guide (Non-Domain)

An automated, zero-prerequisite PowerShell deployment script for standalone **Windows 10, Windows 11, and Windows Server** machines that are **not** joined to an Active Directory domain.

*(For domain-joined enterprise workstations managed from a Domain Controller, see **[DEPLOY_AD.md](DEPLOY_AD.md)** instead.)*

This script runs as a boot-persistent **Session 0 Scheduled Task** under `NT AUTHORITY\SYSTEM` (no black console windows), adds **Windows Defender exclusions** before downloading, auto-detects the **latest GitHub release**, persists **`algo-perf` benchmarks** in `C:\MoneroOcean\config.json`, auto-selects **RandomX mode** from available RAM, keeps the **Web UI / HTTP API off by default**, and supports a clean **1-line `-Uninstall`**.

---

## Table of Contents
- [Key Features](#key-features)
- [1-Line Fast Deployment](#1-line-fast-deployment)
- [CLI Options Reference](#cli-options-reference)
- [Management & Controls](#management--controls)
- [Troubleshooting](#troubleshooting)

---

## Key Features

* **True 1-Line Install (`irm | iex`):** Paste a single command into an elevated PowerShell prompt — no manual ZIP downloads, folder creation, or Task Scheduler clicking.
* **Interactive Runtime Prompts:** Prompts for **Wallet Address** (with built-in default), **Rig Name** (defaults to `%COMPUTERNAME%`), **CPU Hint** (defaults to `75%` for desktop responsiveness), and whether to enable the **Web UI**.
* **Defender-First Staging:** Adds Windows Defender exclusions for both `C:\MoneroOcean` and the temporary download folder *before* fetching the ZIP, then removes the temporary folder and temp exclusion automatically after installation.
* **Headless Session 0 Execution (`SYSTEM`) & Fast Startup Resilience:** Runs with highest privileges for **100% Huge Pages** (including **`--huge-pages-jit`** for RandomX JIT code) and **`WinRing0x64.sys` MSR tweaks**, at idle CPU priority (`--cpu-priority 0`) and automatic battery pause (`--pause-on-battery`). Uses triple triggers (**Startup + 30s network delay**, **Any User Logon**, and a **30-minute watchdog** with `IgnoreNew` + unlimited runtime) so Windows Fast Startup, Sleep/Wake, or the default 72-hour task limit never stop it.
* **Persistent Benchmark Calibration & Memory Pool:** Auto-seeds `C:\MoneroOcean\config.json` with `{"cpu":{"memory-pool":true}}` (preserving any existing saved file on upgrades) and passes `-c C:\MoneroOcean\config.json` first so `algo-perf` calibration runs once and persistent huge-page scratchpad pooling stays active across MoneroOcean algo switches.
* **Available-RAM RandomX Auto-Scaling:** Automatically selects `--randomx-mode=light` on machines with `< 3.4 GB` free RAM to prevent memory starvation, and full fast mode (`auto`) on machines with `≥ 3.4 GB` free RAM.
* **Optional Web UI / HTTP API (Off by Default):** Disabled by default for security. Answer `y` at the prompt or pass `-EnableWebUI` to bind `0.0.0.0:18080` and automatically add the Windows Firewall rule for [workers.xmrig.info](https://workers.xmrig.info/).
* **Clean 1-Line Uninstall:** Stops and unregisters the Scheduled Task, removes the firewall rule and Defender exclusion, and deletes `C:\MoneroOcean`.

---

## 1-Line Fast Deployment

Open **PowerShell as Administrator** on the Windows machine and run:

### Interactive Install (Recommended)
Prompts for Wallet Address, Rig Name, CPU Hint, and Web UI toggle (press **Enter** to accept defaults):

```powershell
irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1 | iex
```

### Non-Interactive Install (Custom Flags)
Pass parameters directly without prompts:

```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) `
  -Wallet "YOUR_WALLET_ADDRESS" `
  -RigId "Home-Desktop" `
  -CpuHint 80 `
  -DisableWebUI `
  -NonInteractive
```

*(Pass `-EnableWebUI` instead of `-DisableWebUI` to open port `18080` for local monitoring.)*

### 1-Line Complete Uninstall
```powershell
& ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) -Uninstall
```

---

## CLI Options Reference

| Parameter | Default | Description |
| :--- | :--- | :--- |
| `-Wallet <ADDR>` | Built-in default wallet | Monero payout address (prompted if omitted). |
| `-Pool <HOST:PORT>` | Auto (`gulf.moneroocean.stream:20001..20064`) | Stratum pool URL (TLS enabled; port auto-selected from active thread count when omitted; pass `:443` on restricted networks). |
| `-RigId <NAME>` | `$env:COMPUTERNAME` | Worker name displayed on the pool dashboard. |
| `-CpuHint <1-100>` | `75` | `--cpu-max-threads-hint` percentage (`75` desktop, `100` dedicated). |
| `-Priority <0-5>` | `0` | Process CPU priority (`0` = idle background). |
| `-DonateLevel <0-100>` | `1` | Dev donation percentage (`0–100`). |
| `-RandomXMode <MODE>` | Auto-detected | Force `auto`, `fast`, or `light` (`light` is chosen automatically when free RAM < 3.4 GB). |
| `-NoYield` | Off | Pass `--cpu-no-yield` for slightly higher hashrate on dedicated Windows Server nodes (leave off on interactive desktops). |
| `-EnableWebUI` | Off | Bind HTTP API to `0.0.0.0:18080` and add Windows Firewall rule. |
| `-DisableWebUI` | Off | Explicitly keep HTTP API disabled without prompting. |
| `-HttpPort <PORT>` | `18080` | Custom HTTP API port (automatically enables Web UI). |
| `-EnableLogFile` | Off | Write miner output to `C:\MoneroOcean\xmrig.log` (off by default to avoid continuous disk writes). |
| `-InstallDir <PATH>` | `C:\MoneroOcean` | Local installation directory. |
| `-TaskName <NAME>` | `XMRigMiner` | Windows Task Scheduler task name. |
| `-Version <TAG>` | `latest` | Pin a specific release tag (e.g. `v6.27.3`) instead of latest. |
| `-Rebench` | Off | Clear cached `algo-perf` scores during install/upgrade to force a fresh benchmark calibration. |
| `-NonInteractive` | Off | Skip all prompts and use defaults/parameters. |
| `-Uninstall` | Off | Completely remove the task, firewall rule, Defender exclusion, and install folder. |

---

## Management & Controls

Run these commands in an elevated PowerShell prompt:

### Stream Live Miner Log *(when deployed with `-EnableLogFile`)*
```powershell
Get-Content "C:\MoneroOcean\xmrig.log" -Tail 30 -Wait
```

### Check Task & Process Status
```powershell
Get-ScheduledTask -TaskName "XMRigMiner" | Get-ScheduledTaskInfo
Get-Process xmrig -ErrorAction SilentlyContinue
```

### Temporarily Stop / Pause Mining
```powershell
Stop-ScheduledTask -TaskName "XMRigMiner"
Stop-Process -Name "xmrig" -Force -ErrorAction SilentlyContinue
```

### Start / Resume Mining
```powershell
Start-ScheduledTask -TaskName "XMRigMiner"
```

### Force a Fresh Algorithm Calibration
```powershell
Stop-ScheduledTask -TaskName "XMRigMiner"
Stop-Process -Name "xmrig" -Force -ErrorAction SilentlyContinue
Set-Content -Path "C:\MoneroOcean\config.json" -Value '{"cpu":{"memory-pool":true}}' -Encoding ASCII -Force
Start-ScheduledTask -TaskName "XMRigMiner"
```

---

## Troubleshooting

| Symptom | Cause | Resolution |
| :--- | :--- | :--- |
| `Please run this script in PowerShell as Administrator` | Standard non-elevated PowerShell window | Right-click PowerShell $\rightarrow$ **Run as administrator** and re-run. |
| `xmrig.exe` missing after install | Third-party antivirus (Avast, Kaspersky, Malwarebytes, etc.) quarantined it | Add `C:\MoneroOcean` to your antivirus exclusion list and re-run the script. |
| `FAILED TO APPLY MSR MOD` | Windows **Core Isolation / Memory Integrity (HVCI)** is enabled | Expected when Memory Integrity is active on Windows 11; XMRig still mines normally with Huge Pages. |
| `huge pages 0%` on first install | `SeLockMemoryPrivilege` was newly granted to the account | Reboot once so Windows applies the Lock Pages in Memory right; subsequent boots use 100% Huge Pages. |
| `Failed to fetch` on `workers.xmrig.info` | Web UI is disabled by default | Re-run the installer with `-EnableWebUI` to bind port `18080` and add the firewall rule. |
