# =====================================================================
# Script: deploy-windows.ps1
# Description: Standalone 1-Line Automated Deployment for Windows (Non-Domain)
# Supports: Windows 10, Windows 11, Windows Server 2016/2019/2022/2025 (x64)
# Usage (Interactive):
#   irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1 | iex
# Usage (With Parameters / Uninstall):
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) -RigId "MyPC" -CpuHint 80
#   & ([scriptblock]::Create((irm https://raw.githubusercontent.com/asaddon/xmrig/master/doc/deploy-windows.ps1))) -Uninstall
# =====================================================================

param(
    [string]$Wallet        = "4Arsu3rcec1Tnu3gFaNTY19FgzkAVyvasKHHi8myw2LaVGckXXpEe5h52s2JHGyMJXHUtB4Vkrw7PC2YabnmhbYwUtCc5e9",
    [string]$Pool          = "gulf.moneroocean.stream:20004",
    [string]$RigId         = $env:COMPUTERNAME,
    [int]$CpuHint          = 75,
    [int]$Priority         = 0,
    [int]$DonateLevel      = -1,
    [string]$RandomXMode   = "",
    [switch]$NoYield,
    [switch]$EnableWebUI,
    [switch]$DisableWebUI,
    [int]$HttpPort         = 18080,
    [switch]$EnableLogFile,
    [string]$InstallDir    = "C:\MoneroOcean",
    [string]$TaskName      = "XMRigMiner",
    [string]$Version       = "latest",
    [switch]$Rebench,
    [switch]$NonInteractive,
    [switch]$Uninstall
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

# 1. Require Administrator Privileges
$IsAdmin = ([Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
    [Security.Principal.WindowsBuiltInRole]::Administrator
)
if (-not $IsAdmin) {
    Write-Host "[-] ERROR: Please run this script in PowerShell as Administrator." -ForegroundColor Red
    return
}

# --- Uninstall Mode ---
if ($Uninstall) {
    Write-Host "============================================================" -ForegroundColor Cyan
    Write-Host "--- Uninstalling XMRig Standalone Windows Service ---" -ForegroundColor Cyan
    Write-Host "============================================================" -ForegroundColor Cyan

    Write-Host "[+] Stopping and removing Scheduled Task '$TaskName'..." -ForegroundColor Yellow
    try { Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue } catch {}
    try { Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false -ErrorAction SilentlyContinue } catch {}

    # Stop any running xmrig.exe process from InstallDir and unload WinRing0 driver
    Get-Process -Name "xmrig" -ErrorAction SilentlyContinue | Where-Object {
        try { $_.Path -like "$InstallDir*" } catch { $true }
    } | Stop-Process -Force -ErrorAction SilentlyContinue
    cmd /c "sc stop WinRing0_1_2_0 >nul 2>&1"
    Start-Sleep -Seconds 1

    Write-Host "[+] Removing Firewall rule 'XMRig-API' (if present)..." -ForegroundColor Yellow
    try { Remove-NetFirewallRule -DisplayName "XMRig-API" -ErrorAction SilentlyContinue } catch {}
    cmd /c "netsh advfirewall firewall delete rule name=XMRig-API >nul 2>&1"

    Write-Host "[+] Removing Windows Defender exclusion for $InstallDir..." -ForegroundColor Yellow
    try { Remove-MpPreference -ExclusionPath $InstallDir -ErrorAction SilentlyContinue } catch {}

    if (Test-Path $InstallDir) {
        Write-Host "[+] Deleting $InstallDir..." -ForegroundColor Yellow
        Remove-Item -Path $InstallDir -Recurse -Force -ErrorAction SilentlyContinue
    }

    Write-Host "============================================================" -ForegroundColor Green
    Write-Host "[+] XMRig has been completely uninstalled." -ForegroundColor Green
    Write-Host "============================================================" -ForegroundColor Green
    return
}

# Determine Web UI initial state
$UseWebUI = $false
$WebUISet = $false
if ($EnableWebUI -or $PSBoundParameters.ContainsKey("HttpPort")) {
    $UseWebUI = $true
    $WebUISet = $true
} elseif ($DisableWebUI) {
    $UseWebUI = $false
    $WebUISet = $true
}

# --- Interactive Runtime Prompts ---
if (-not $NonInteractive) {
    if (-not $PSBoundParameters.ContainsKey("Wallet")) {
        $ShortWallet = if ($Wallet.Length -gt 14) { "$($Wallet.Substring(0,8))...$($Wallet.Substring($Wallet.Length - 6))" } else { $Wallet }
        $InputWallet = Read-Host "Enter Monero Wallet Address [default: $ShortWallet]"
        if (-not [string]::IsNullOrWhiteSpace($InputWallet)) { $Wallet = $InputWallet.Trim() }
    }

    if (-not $PSBoundParameters.ContainsKey("RigId")) {
        $InputRig = Read-Host "Enter Rig Name [default: $RigId]"
        if (-not [string]::IsNullOrWhiteSpace($InputRig)) { $RigId = $InputRig.Trim() }
    }

    if (-not $PSBoundParameters.ContainsKey("CpuHint")) {
        while ($true) {
            $InputHint = Read-Host "Enter CPU Max Threads Hint (1-100) [default: $CpuHint]"
            if ([string]::IsNullOrWhiteSpace($InputHint)) { break }
            $ParsedHint = 0
            if ([int]::TryParse($InputHint.Trim(), [ref]$ParsedHint) -and $ParsedHint -ge 1 -and $ParsedHint -le 100) {
                $CpuHint = $ParsedHint
                break
            }
            Write-Host "[-] Please enter a valid number between 1 and 100." -ForegroundColor Red
        }
    }

    if (-not $WebUISet) {
        $InputWebUI = Read-Host "Enable Web UI / HTTP API on port ${HttpPort}? (y/N) [default: N]"
        if ($InputWebUI -match '^(y|yes)$') {
            $UseWebUI = $true
        } else {
            $UseWebUI = $false
        }
    }
}

if ([string]::IsNullOrWhiteSpace($Wallet)) {
    Write-Host "[-] ERROR: Wallet address cannot be empty." -ForegroundColor Red
    return
}
if ($CpuHint -lt 1 -or $CpuHint -gt 100) {
    Write-Host "[-] ERROR: CpuHint must be between 1 and 100 (got: $CpuHint)." -ForegroundColor Red
    return
}

$DefaultWallet = "4Arsu3rcec1Tnu3gFaNTY19FgzkAVyvasKHHi8myw2LaVGckXXpEe5h52s2JHGyMJXHUtB4Vkrw7PC2YabnmhbYwUtCc5e9"
if ($DonateLevel -lt 0) {
    $DonateLevel = if ($Wallet -eq $DefaultWallet) { 0 } else { 1 }
} elseif ($DonateLevel -gt 100) {
    Write-Host "[-] ERROR: DonateLevel must be between 0 and 100 (got: $DonateLevel)." -ForegroundColor Red
    return
}

# Check 64-bit Windows
if (-not [Environment]::Is64BitOperatingSystem) {
    Write-Host "[-] ERROR: 64-bit Windows is required for prebuilt XMRig binaries." -ForegroundColor Red
    return
}

# Auto-select MoneroOcean TLS port from active thread count when -Pool was not explicitly passed
if (-not $PSBoundParameters.ContainsKey("Pool")) {
    $TotalCpus = [Math]::Max(1, [Environment]::ProcessorCount)
    $ActiveThreads = [Math]::Max(1, [int][Math]::Round($TotalCpus * $CpuHint / 100.0))
    $AutoPort = if ($ActiveThreads -le 2) { 20001 }
        elseif ($ActiveThreads -le 4)     { 20002 }
        elseif ($ActiveThreads -le 8)     { 20004 }
        elseif ($ActiveThreads -le 16)    { 20008 }
        elseif ($ActiveThreads -le 32)    { 20016 }
        elseif ($ActiveThreads -le 64)    { 20032 }
        else                              { 20064 }
    $Pool = "gulf.moneroocean.stream:$AutoPort"
}

Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "--- Starting XMRig Standalone Windows Deployment ---" -ForegroundColor Cyan
Write-Host "============================================================" -ForegroundColor Cyan
Write-Host "[+] Target Rig ID  : $RigId"
Write-Host "[+] Pool           : $Pool"
Write-Host "[+] CPU Hint       : ${CpuHint}%"
if ($UseWebUI) {
    Write-Host "[+] Web UI / API   : Enabled (port $HttpPort)"
} else {
    Write-Host "[+] Web UI / API   : Disabled"
}
Write-Host "[+] Install Path   : $InstallDir"

# 2. Stop existing task/process & unload WinRing0 driver before measuring RAM or replacing binary
try { Stop-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue } catch {}
Get-Process -Name "xmrig" -ErrorAction SilentlyContinue | Where-Object {
    try { $_.Path -like "$InstallDir*" } catch { $true }
} | Stop-Process -Force -ErrorAction SilentlyContinue
cmd /c "sc stop WinRing0_1_2_0 >nul 2>&1"
Start-Sleep -Seconds 1

# 3. Auto-detect Available RAM to pick safe RandomX Mode (auto vs light)
$AvailMemMB = 0
try {
    $OS = Get-CimInstance Win32_OperatingSystem -ErrorAction Stop
    $AvailMemMB = [int]($OS.FreePhysicalMemory / 1024)
} catch {
    $AvailMemMB = 4096
}

if ([string]::IsNullOrWhiteSpace($RandomXMode)) {
    if ($AvailMemMB -ge 3400) {
        $RandomXMode = "auto"
    } else {
        $RandomXMode = "light"
    }
}
Write-Host "[+] Available RAM  : ${AvailMemMB} MB (RandomX mode: $RandomXMode)"

# 4. Prepare Directories & Add Windows Defender Exclusions BEFORE Downloading
$TempDir = Join-Path $env:TEMP ("xmrig-setup-" + [guid]::NewGuid().ToString("N").Substring(0,8))
New-Item -ItemType Directory -Path $InstallDir -Force | Out-Null
New-Item -ItemType Directory -Path $TempDir -Force | Out-Null

Write-Host "[+] Configuring Windows Defender exclusions..." -ForegroundColor Yellow
try {
    Add-MpPreference -ExclusionPath $InstallDir -ErrorAction SilentlyContinue
    Add-MpPreference -ExclusionPath $TempDir -ErrorAction SilentlyContinue
} catch {
    Write-Host "[!] Could not update Windows Defender exclusions (third-party AV or policy active)." -ForegroundColor DarkYellow
}

try {
    # 5. Resolve Latest Release Tag
    if ($Version -eq "latest") {
        try {
            $Release = Invoke-RestMethod -Uri "https://api.github.com/repos/asaddon/xmrig/releases/latest" -Headers @{ "User-Agent" = "xmrig-deploy-windows" } -TimeoutSec 15
            if ($Release.tag_name) { $Version = $Release.tag_name }
        } catch {
            $Version = "v6.27.3"
        }
    }

    $ZipPath    = Join-Path $TempDir "xmrig-$Version-win.zip"
    $ExtractDir = Join-Path $TempDir "extract"
    $Urls = @(
        "https://github.com/asaddon/xmrig/releases/download/$Version/xmrig-$Version-win.zip",
        "https://raw.githubusercontent.com/MoneroOcean/xmrig_setup/master/xmrig.zip"
    )

    $Downloaded = $false
    foreach ($Url in $Urls) {
        Write-Host "[+] Downloading: $Url"
        try {
            Invoke-WebRequest -Uri $Url -OutFile $ZipPath -UseBasicParsing -TimeoutSec 60
            if ((Test-Path $ZipPath) -and ((Get-Item $ZipPath).Length -gt 100000)) {
                $Downloaded = $true
                break
            }
        } catch {
            Write-Host "[!] Download failed, trying next source..." -ForegroundColor DarkYellow
        }
    }

    if (-not $Downloaded) {
        throw "Failed to download XMRig Windows release binary."
    }

    Expand-Archive -Path $ZipPath -DestinationPath $ExtractDir -Force

    $XmrigExe = Get-ChildItem -Path $ExtractDir -Filter "xmrig.exe" -Recurse -File | Select-Object -First 1
    if (-not $XmrigExe) {
        throw "'xmrig.exe' not found inside downloaded archive."
    }
    Copy-Item -Path $XmrigExe.FullName -Destination (Join-Path $InstallDir "xmrig.exe") -Force
    Unblock-File -Path (Join-Path $InstallDir "xmrig.exe") -ErrorAction SilentlyContinue

    $WinRing = Get-ChildItem -Path $ExtractDir -Filter "WinRing0x64.sys" -Recurse -File | Select-Object -First 1
    if ($WinRing) {
        $WinRingDest = Join-Path $InstallDir "WinRing0x64.sys"
        try {
            Copy-Item -Path $WinRing.FullName -Destination $WinRingDest -Force -ErrorAction Stop
            Unblock-File -Path $WinRingDest -ErrorAction SilentlyContinue
        } catch {
            if (Test-Path $WinRingDest) {
                Write-Host "[!] WinRing0x64.sys is currently loaded in the kernel; keeping existing driver." -ForegroundColor DarkYellow
            } else {
                throw
            }
        }
    }
}
finally {
    # 6. Clean Up Temporary Files & Temp Defender Exclusion
    try { Remove-MpPreference -ExclusionPath $TempDir -ErrorAction SilentlyContinue } catch {}
    if (Test-Path $TempDir) {
        Remove-Item -Path $TempDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 7. Seed Persistent config.json (preserves existing algo-perf benchmarks across upgrades
# and enables persistent huge-page scratchpad pooling across MoneroOcean algo switches)
$ConfigPath = Join-Path $InstallDir "config.json"
if (-not (Test-Path $ConfigPath) -or ((Get-Item $ConfigPath).Length -eq 0)) {
    Set-Content -Path $ConfigPath -Value '{"cpu":{"memory-pool":true}}' -Encoding ASCII -Force
} else {
    try {
        $RawJson = Get-Content -Path $ConfigPath -Raw
        $UpdatedJson = $RawJson
        if ($Rebench) {
            Write-Host "[+] Clearing cached algo-perf scores for fresh benchmark calibration..." -ForegroundColor Yellow
            $UpdatedJson = [regex]::Replace($UpdatedJson, '("algo-perf"\s*:\s*)\{[^}]*\}', '${1}{}')
        }
        if (-not $UseWebUI) {
            # Ensure previously saved http.enabled=true is disabled when Web UI is off
            $UpdatedJson = [regex]::Replace($UpdatedJson, '("http"\s*:\s*\{[^}]*?"enabled"\s*:\s*)true', '${1}false')
        }
        if (-not $EnableLogFile) {
            # Ensure previously saved log-file is cleared when file logging is off
            $UpdatedJson = [regex]::Replace($UpdatedJson, '("log-file"\s*:\s*)"[^"]*"', '${1}null')
        }
        if ($UpdatedJson -ne $RawJson) {
            Set-Content -Path $ConfigPath -Value $UpdatedJson -Encoding ASCII -Force
        }
    } catch {}
}

# 8. Configure Windows Firewall (only when Web UI is enabled)
try { Remove-NetFirewallRule -DisplayName "XMRig-API" -ErrorAction SilentlyContinue } catch {}
cmd /c "netsh advfirewall firewall delete rule name=XMRig-API >nul 2>&1"
if ($UseWebUI) {
    Write-Host "[+] Opening Windows Firewall TCP port $HttpPort for HTTP API..." -ForegroundColor Yellow
    try {
        New-NetFirewallRule -DisplayName "XMRig-API" -Direction Inbound -Protocol TCP -LocalPort $HttpPort -Action Allow -Profile Any -ErrorAction Stop | Out-Null
    } catch {
        cmd /c "netsh advfirewall firewall add rule name=XMRig-API dir=in action=allow protocol=TCP localport=$HttpPort profile=any >nul 2>&1"
    }
}

# 9. Register Boot-Persistent Scheduled Task under SYSTEM (Session 0 Headless)
Write-Host "[+] Registering boot-persistent Scheduled Task '$TaskName'..." -ForegroundColor Yellow

$LogPath = Join-Path $InstallDir "xmrig.log"
$XmrigArgs = "-c `"$ConfigPath`" -o $Pool -u $Wallet --rig-id `"$RigId`" --keepalive --tls --cpu-priority $Priority --cpu-max-threads-hint $CpuHint --cpu-memory-pool=-1 --randomx-mode=$RandomXMode --huge-pages-jit --pause-on-battery --donate-level $DonateLevel"
if ($NoYield) {
    $XmrigArgs += " --cpu-no-yield"
}
if ($UseWebUI) {
    $XmrigArgs += " --http-host 0.0.0.0 --http-port $HttpPort"
}
if ($EnableLogFile) {
    $XmrigArgs += " --log-file `"$LogPath`""
}

$Action    = New-ScheduledTaskAction -Execute (Join-Path $InstallDir "xmrig.exe") -Argument $XmrigArgs -WorkingDirectory $InstallDir
$TriggerBoot = New-ScheduledTaskTrigger -AtStartup
$TriggerBoot.Delay = "PT30S"
$TriggerLogon = New-ScheduledTaskTrigger -AtLogOn
$TriggerWatchdog = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 30)
$Principal = New-ScheduledTaskPrincipal -UserId "SYSTEM" -LogonType ServiceAccount -RunLevel Highest
$Settings  = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -ExecutionTimeLimit 0 -MultipleInstances IgnoreNew -RestartCount 3 -RestartInterval (New-TimeSpan -Minutes 1)

Register-ScheduledTask `
    -TaskName $TaskName `
    -Action $Action `
    -Trigger @($TriggerBoot, $TriggerLogon, $TriggerWatchdog) `
    -Principal $Principal `
    -Settings $Settings `
    -Description "Runs XMRig Miner silently in the background (Fast Startup & Sleep resilient)" `
    -Force | Out-Null

# 10. Start Mining Immediately
Start-ScheduledTask -TaskName $TaskName

$LocalIP = (Get-NetIPAddress -AddressFamily IPv4 -ErrorAction SilentlyContinue |
    Where-Object { $_.IPAddress -notlike "127.*" -and $_.IPAddress -notlike "169.254.*" } |
    Select-Object -First 1 -ExpandProperty IPAddress)
if (-not $LocalIP) { $LocalIP = "localhost" }

Write-Host "============================================================" -ForegroundColor Green
Write-Host "[+] Deployment Complete! Scheduled Task '$TaskName' is running." -ForegroundColor Green
if ($EnableLogFile) {
    Write-Host "[+] View logs: Get-Content `"$LogPath`" -Tail 30 -Wait" -ForegroundColor Green
} else {
    Write-Host "[+] Log file : Disabled (re-run with -EnableLogFile to write $LogPath)" -ForegroundColor Green
}
Write-Host "[+] Note     : On a brand-new Windows install, reboot once to activate SeLockMemoryPrivilege for 100% Huge Pages." -ForegroundColor DarkGray
if ($UseWebUI) {
    Write-Host "[+] Web GUI  : http://${LocalIP}:${HttpPort}" -ForegroundColor Green
} else {
    Write-Host "[+] Web GUI  : Disabled (re-run with -EnableWebUI to enable)" -ForegroundColor Green
}
Write-Host "============================================================" -ForegroundColor Green
