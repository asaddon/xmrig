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

## Docker (MoneroOcean Edition)

This image is built specifically for **MoneroOcean**, with automatic multi-algorithm switching support. For detailed configuration, Portainer templates, and tuning guides, see **[DOCKER.md](doc/DOCKER.md)**.

For automated, headless deployment across Windows Active Directory domain workstations, see **[DEPLOY_AD.md](doc/DEPLOY_AD.md)**.

For automated, headless deployment across standalone Linux servers (Ubuntu/Debian/CentOS/RHEL), see **[DEPLOY_LINUX.md](doc/DEPLOY_LINUX.md)**.

- **Docker Hub:**
  - **[asaddon/xmrig-mo (Primary)](https://hub.docker.com/r/asaddon/xmrig-mo)**
  - **[asaddon/xmrig-moneroocean (Backup)](https://hub.docker.com/r/asaddon/xmrig-moneroocean)**

Pull and run directly from Docker Hub:

```bash
# Run with custom wallet and MoneroOcean pool
docker run -d --name xmrig-mo \
  -e POOL_URL="gulf.moneroocean.stream:20004" \
  -e WALLET_ADDRESS="YOUR_WALLET_ADDRESS" \
  asaddon/xmrig-mo

# Or build locally
docker build -t xmrig-mo .
docker run -d --name xmrig-mo xmrig-mo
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
