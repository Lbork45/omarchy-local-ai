# AMD `gfx1151` Native HIP Blueprint (`tensorfold-hip`)

This document is the architecture, memory-budgeting, security-contract, empirical verification, and PR 2 activation blueprint for running [TensorFold](https://github.com/ashhart/TensorFold)'s native Zig + HIP engine (`tensorfold-native`) on AMD RDNA 3.5 unified-memory APUs (`gfx1151`: **Ryzen AI Max+ 395 / Strix Halo** and **Ryzen AI Max+ PRO 495 / Gorgon Halo**) inside `omarchy-local-ai`.

---

## 1. Architecture & Target Hardware

### Hardware class (`amd-strix-halo` / `gfx1151`)

| Property | Ryzen AI Max+ 395 (Strix Halo) | Ryzen AI Max+ PRO 495 (Gorgon Halo) |
| --- | --- | --- |
| ISA / KFD target | `gfx1151` (RDNA 3.5, Wave32, WMMA11, BF16) | `gfx1151` (RDNA 3.5, Wave32, WMMA11, BF16) |
| `omarchy-local-ai` GPU family | `amd-strix-halo` | `amd-strix-halo` |
| Typical RAM SKUs | 64 GB / 128 GB | 128 GB / 192 GB |
| Peak unified bandwidth | ~256 GB/s (LPDDR5X-8000, 256-bit) | ~256–273 GB/s (LPDDR5X, 256-bit) |
| Linux GPU device nodes | `/dev/kfd`, `/dev/dri/renderD*` | `/dev/kfd`, `/dev/dri/renderD*` |

Both Strix Halo (395+) and Gorgon Halo (495+) share the exact `gfx1151` ISA and map to `amd-strix-halo` in `agent_local.py` (`GFX_FAMILIES["gfx1151"] = "amd-strix-halo"`). One compiled `tensorfold-hip` image built with `-Dgpu=gfx1151 -Dcpu=x86_64_v3` serves both chips cleanly.

### Image design (`images/tensorfold-hip/Containerfile`)

- The build pins the Arch Linux base by digest, official Zig `0.17.0` (`x86_64-linux`) by SHA-256, `ashhart/TensorFold` `v1.5.0` (`639320983c420aee853bdbc6d139e73675a6d1f4`), `mlc-ai/xgrammar` `v0.2.8` (`97787376faee5ed8466cfad57c99855e4ce2f6aa`, submodule `dlpack` `bbd2f4d32427e548797929af08cfe2a9cbb3cf12`), `libjpeg-turbo` `3.1.4.1`, and `libwebp` `1.6.0`. Arch packages come from the mirrors at build time. The hardware tests used ROCm 10.2. Check `/opt/tensorfold/LICENSES/arch/PACKAGES.txt` in the published image for the actual package versions.
- **Single-GPU stripped binary**: Built via `zig build -Dgpu=gfx1151 -Dcpu=x86_64_v3 -Doptimize=fast -Dstrip=true -Dversion=1.5.0 -Dhipcc=/opt/rocm/bin/hipcc -Dhip-include=/opt/rocm/include -Dhip-device-lib=/opt/rocm/amdgcn/bitcode`. Only `gfx1151` `.hsaco` code objects are embedded in `/opt/tensorfold/bin/tensorfold-native`, and TensorFold's HIP runtime (`zig/src/hip/policy.zig`) automatically enables the RDNA 3.5 single-GPU default (`prefill_step = 4096`).
- **Structured output & vision codecs**: `libtfgrammar.so` is built in the separate non-`-Dgpu` step (`zig build grammar -Dxgrammar=/src/xgrammar`) and installed alongside `libturbojpeg.so.0` and `libwebpdecoder.so.3` in `/opt/tensorfold/lib/` (`../lib` relative to the executable, matching `zig/src/platform/optional_libraries.zig`).
- **Self-contained ROCm runtime on `scratch`**: The final image stages the selected runtime files onto `FROM scratch`: `libamdhip64.so`, `libhsa-runtime64.so`, `libamd_comgr.so`, `libhiprtc.so`, `librocblas.so`, `libhipblaslt.so`, `libMIOpen.so`, `rocm-device-libs` bitcode, and `gfx1151`-filtered `rocblas/library`, `hipblaslt/library/gfx1151`, and `miopen/db` files. Hosts do **not** need `hip-runtime-amd` or any ROCm userspace installed — only the Linux kernel `amdgpu`/`amdkfd` driver (`/dev/kfd` and `/dev/dri/renderD*`).
- **Runtime environment & licenses**: Bakes `TENSORFOLD_MEMORY_RESERVE_GIB=9`, `TENSORFOLD_NO_UPDATE_CHECK=1`, `HF_HUB_OFFLINE=1`, `HOME=/tmp`, `TMPDIR=/tmp`, `XDG_CACHE_HOME=/tmp/cache`, and MIOpen cache paths under `/tmp`. Uses `pacman -Qoq` to list staged Arch packages in `PACKAGES.txt` and copies their available license directories plus `/usr/share/licenses/spdx/` alongside TensorFold, xgrammar, dlpack, libjpeg-turbo, and libwebp notices under `/opt/tensorfold/LICENSES/`.

---

## 2. Memory Budgeting (128 GB vs 192 GB / 176.6 GiB GTT)

On unified-memory AMD APUs, `omarchy-local-ai` computes the GPU memory ceiling (`gpu_memory_ceiling_gib` in `agent_local.py`) as:

```text
gpu_ceiling_gib = max(current_gtt_plus_vram, uma_vram_gib + max(0, linux_ram_gib - desktop_reserve_gib))
```

where `desktop_reserve_gib` is **8 GiB** on the full desktop and **6 GiB** in Tiny mode (`omarchy system tiny on`). `omarchy-local-ai use` raises `ttm.pages_limit` (via the Omarchy helper) to `ram_bytes - desktop_reserve` so GTT can address nearly all system RAM.

Inside the container, TensorFold's HIP admission planner (`zig/src/hip/admission.zig`) detects an integrated GPU without a fixed discrete carve-out (`source = .host`, `policy = .host_shared`), reads `/proc/meminfo`, and applies `TENSORFOLD_MEMORY_RESERVE_GIB` (or an explicit cap via `TENSORFOLD_HIP_MEMORY_LIMIT_GB`). The image sets `TENSORFOLD_MEMORY_RESERVE_GIB=9` (matching `images/tensorfold` and `images/tensorfold-inkling2`), preventing TensorFold's default 10% unified-memory reserve from setting aside ~12.2 GiB on 128 GB Strix Halo or ~18.5 GiB on 192 GB Gorgon Halo and giving that headroom back to the prompt cache.

### Platform budgets

| Platform | Total RAM | Typical Linux-visible RAM (`MemTotal`) | Desktop ceiling (`-8 GiB` reserve) | Tiny ceiling (`-6 GiB` reserve) | Practical model + KV + prompt-cache budget |
| --- | --- | --- | --- | --- | --- |
| **Strix Halo 64 GB** | 64 GB | ~60–62 GiB (with 0.5–4 GiB UMA) | ~54 GiB | ~56 GiB | Up to ~52 GiB peak (e.g., Qwen4 35B-A3B, future Muse Glimmer 1.5) |
| **Strix Halo 128 GB** | 128 GB | ~122–125 GiB (0.5–4 GiB UMA) | ~116 GiB | ~118 GiB | Up to ~114 GiB peak (Qwen4 35B-A3B + 24 GiB prompt cache; Qwen3.8-Flash-Next 262K @ ~89 GiB) |
| **Gorgon Halo 192 GB** | 192 GB | ~184.6 GiB (`MemTotal`, ~8 GiB UMA/firmware) | **~176.6 GiB GTT** | **~178.6 GiB GTT** | Up to ~174 GiB peak (128 GB models with large multi-stream prompt caches, plus future 150–170 GiB MoE checkpoints such as DeepSeek V4.1 Flash) |

### Operational rules for unified memory

1. **Keep disk prompt-cache / spill off (`--prompt-cache-disk` & `--spill-gib` reserved)**: `tensorfold-native 1.5.0` removed `--spill-gib` (passing `--spill-gib 0` exits with code 2) and instead exposes optional disk caching via `--prompt-cache-disk DIR` (and `--workspace DIR --workspace-state DIR`), which are disabled by default. Because `HOME=/tmp` and `TMPDIR=/tmp` are a RAM-backed `tmpfs` under `ReadOnly=true`, writing prompt caches or conversation spills to `/tmp` would double-consume unified memory (`ashhart/TensorFold#7447`). `runtimes/tensorfold-hip.toml` omits `--spill-gib` from `command` and keeps `--spill-gib`, `--prompt-cache-disk`, `--workspace`, and `--workspace-state` in `reserved` as forward guards.
2. **BIOS UMA carve-out**: Keep BIOS UMA frame buffer minimal (0.5–4 GiB, or "Auto") so Linux owns the unified pool via TTM/GTT. Large static BIOS carve-outs fragment memory between host RAM (used for TensorFold's prompt cache and mmap'd n-gram tables) and GPU VRAM.
3. **`tmpfs = "/tmp"` (and optional `memlock`)**: `tmpfs = "/tmp"` provides the writable scratch/cache mount for MIOpen DBs, `HOME`, and `TMPDIR` under `ReadOnly=true`. Do **not** set `memlock = "unlimited"` in `runtimes/tensorfold-hip.toml` for single-node serving: rootless Podman cannot raise a user session's finite hard `RLIMIT_MEMLOCK` (and `omarchy-local-ai` only checks/configures host `limits.conf` for paired runtimes), matching `runtimes/voice-rocm.toml`.

---

## 3. Security Contract

PR 2 must enforce the [local model engine contract](engine.md) when it activates this image. The image alone does not configure Podman or authentication.

| Control | Enforcement |
| --- | --- |
| **Rootless container** | Rootless Podman (`crun`), no `privileged`, no host IPC/PID/network |
| **Network isolation** | Internal Podman network (`--network none` in CI checks; loopback-only port publish `127.0.0.1:<port>` at runtime); `TENSORFOLD_NO_UPDATE_CHECK=1` and `HF_HUB_OFFLINE=1` baked into image, and `--no-update-check` locked in `command` |
| **Read-only filesystem** | `ReadOnly=true` rootfs and read-only `/models` mount; writable `tmpfs` at `/tmp` only (`run = { ..., tmpfs = "/tmp" }`). Image sets `HOME=/tmp`, `TMPDIR=/tmp`, `XDG_CACHE_HOME=/tmp/cache`, `MIOPEN_USER_DB_PATH=/tmp/miopen`, `MIOPEN_CUSTOM_CACHE_DIR=/tmp/miopen-cache` |
| **Capabilities & privilege** | `DropCapability=all` (`CapEff: 0`), `NoNewPrivileges=true` |
| **Device allowlist** | `devices = ["render", "kfd"]`, `group_add = "keep-groups"`, `tmpfs = "/tmp"` |
| **Authentication** | Host-generated mode-0600 Podman secret injected as `TENSORFOLD_API_KEY` (never on cmdline, never in unit files). Post-start verification asserts 401 without key / wrong key and 200 with key on `/v1/models` advertising the recipe ID |
| **Reserved flags & env** | Runtime reserves `--host`, `--port`, `--spill-gib`, `--prompt-cache-disk`, `--workspace`, `--workspace-state`, `--api-key`, `--api-key-file`, `--allowed-host`, `--allowed-origin`, `--learn*`, `--recall*`, `--record`, `--dashboard`, `--metrics-open`, `--speed-up`, `--vision-urls`, `--tp`, `--rank`, `--master`, `TENSORFOLD_API_KEY`, `TENSORFOLD_NO_UPDATE_CHECK`, `TENSORFOLD_MEMORY_RESERVE_GIB`, `TENSORFOLD_HIP_MEMORY_LIMIT_GB`, `TENSORFOLD_HIP`, `HF_HUB_OFFLINE`, `HF_TOKEN` |

---

## 4. Upstream TensorFold `v1.5.0` HIP Family Support Matrix & Empirical Verification

From `zig/src/native/hip.zig` in `ashhart/TensorFold@v1.5.0` (`63932098`) and live hardware testing:

| Model family | Upstream `v1.5.0` HIP status | Notes |
| --- | --- | --- |
| **Qwen4 35B-A3B** (`qwen4_moe` -> `qwen4_exp`) | **Supported now (empirically verified)** | Live-verified on a 192 GB AMD Ryzen AI Max+ PRO 495 (`gfx1151`): `Qwen4-35B-A3B-TFQ-4.60 + DFlash2`, 5.2 s load, 26.2 GiB RAM, 96.6–100.2 tok/s short decode, 2054–2151 tok/s prefill, 83.5 tok/s 32K long decode, 188.5 tok/s edit, bit-exact drafted parity (`SHA 896c01b9ee8d`), strict JSON via bundled `libtfgrammar.so` |
| **Qwen3.8 Flash Next** (`flashnext` / `qwen4_exp`) | **Supported now** | Native HIP kernels (`mlx-q3g32`, `mlx-q4g32`, `mlx-q4g64`, `mlx-q6g32`, `mlx-q8g64`, `tfq6`, `modelopt-mixed`, `exl3`) + MTP head (text-only on HIP in `v1.5.0`; `flashnext/hip/native.zig` returns `vision = null`) |
| **Qwen3.8 27B / Qwen3.5** (`qwen3_5`, `qwen3_5_moe`) | **Supported now** *(Qwen3.8-27B retired in catalog)* | Native HIP MLX 2–8 bit + DFlash2 `--drafter` + Qwen-VL `--vision`. Note: `recipes/qwen3.8-27b-tensorfold.toml` is already marked `retired = true` in the catalog, superseded by Qwen4 35B-A3B |
| **Nemotron 3.5** (`nemotron_h`) | **Supported now** | Native HIP kernels (`mlx-q4g64`–`mlx-q8g64`) |
| **Qwen3 / Mistral3 / OCR** (`qwen3`, `mistral3`, `glm_ocr`, `dots_ocr`, `nemotron_parse`, `lighton_ocr`) | **Supported now** | Uses bundled `librocblas`, `libhipblaslt`, `libMIOpen` |
| **Muse Glimmer 1.5** | **Pending upstream HIP** | CUDA path exists in `v1.5.0`; parallel upstream TensorFold HIP PR work underway — activate once HIP family registers in `native/hip.zig` |
| **DeepSeek V4.1 Flash** | **Pending upstream HIP** | Served on 192 GB Gorgon Halo via `gufo-0.44` today; parallel upstream TensorFold HIP PR work underway — activate once TensorFold HIP adds DeepSeek family |

### Empirical Verification Summary

1. **Clean-room host verification (192 GB `gfx1151` host without host ROCm userspace)**: Verified on a host with **no** `hip-runtime-amd`, `rocblas`, `hipblaslt`, or `miopen-hip` packages installed. Under `--read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none --tmpfs /tmp`, `tensorfold-native capabilities --json` reported `"backends": ["hip"]` and detected all **6 bundled optional libraries** (`rocBLAS`, `hipBLASLt`, `MIOpen`, `libjpeg-turbo` with `usable: true`, `libwebp` with `usable: true`, and `TensorFold grammar`).
2. **Live `gfx1151` inference & parity (192 GB AMD Ryzen AI Max+ PRO 495 / Gorgon Halo)**:
   - Model: `Qwen4-35B-A3B-TFQ-4.60` + `DFlash2` drafter (`qwen4_moe` routed through `qwen4_exp` HIP kernels).
   - Load time: **5.2 s**, resident memory: **26.2 GiB**.
   - Throughput: **96.6–100.2 tok/s** short decode, **2054–2151 tok/s** prefill, **83.5 tok/s** at 32K context, **188.5 tok/s** edit workload.
   - Correctness: **bit-exact drafted parity** (`SHA 896c01b9ee8d`) between drafted and non-drafted decode, and **strict JSON schema** enforcement verified via bundled `libtfgrammar.so`.

---

## 5. PR 2 Activation Templates

After PR 1 merges and `.github/workflows/images.yml` publishes `ghcr.io/omacom/omarchy-local-ai/tensorfold-hip@sha256:<DIGEST>`, PR 2 activates the runtime, review, recipes, and hardware measurements together. Treat the variant memory figures below as estimates until measured on the published image. Use the image’s `rocm-core` version for `<ROCM_VERSION>`, the published manifest digest for `<DIGEST>` and its first 12 hex characters for `<DIGEST12>`.

### 5.1 `runtimes/tensorfold-hip.toml`

```toml
# TensorFold's native AMD HIP server (tensorfold-native), built from pinned upstream source (1.5.0)
# for gfx1151 (Strix Halo / Gorgon Halo) with bundled ROCm <ROCM_VERSION> runtime libraries, libtfgrammar,
# libturbojpeg and libwebpdecoder. Runs without host ROCm userspace; requires only /dev/kfd and
# /dev/dri/renderD*. Published by Omacom from images/tensorfold-hip.
image = "ghcr.io/omacom/omarchy-local-ai/tensorfold-hip@sha256:<DIGEST>"
tier = "third-party"
review = "reviews/tensorfold-hip-<DIGEST12>.toml"
arch = "x86_64"
port = 8888
# Disk prompt-cache / spill options (--prompt-cache-disk, --workspace) are off by default in 1.5.0
# and reserved below so recipes cannot write caches into RAM-backed tmpfs /tmp.
command = ["tensorfold-native", "serve", "--host", "0.0.0.0", "--port", "8888", "--no-update-check"]
health = { probe = ["curl", "-fsS", "--max-time", "4", "http://127.0.0.1:8888/health"] }
# The tmpfs holds HOME, TMPDIR, and MIOpen's kernel cache under ReadOnly=true.
# Omit memlock = "unlimited" so standard user sessions with a finite hard RLIMIT_MEMLOCK start cleanly.
run = { devices = ["render", "kfd"], group_add = "keep-groups", tmpfs = "/tmp" }
# Built with -Dgpu=gfx1151 for Strix Halo (Ryzen AI Max+ 395) and Gorgon Halo (Max+ PRO 495).
gpus = ["amd-strix-halo"]
reserved = [
  "--host", "--port", "--spill-gib", "--prompt-cache-disk",
  "--workspace", "--workspace-state",
  "--api-key", "--api-key-file",
  "--allowed-host", "--allowed-origin", "--learn", "--learn-dir",
  "--learn-conversations", "--recall", "--recall-dir", "--record",
  "--dashboard", "--metrics-open", "--speed-up", "--vision-urls",
  "--tp", "--rank", "--master",
  "TENSORFOLD_API_KEY", "TENSORFOLD_NO_UPDATE_CHECK",
  "TENSORFOLD_MEMORY_RESERVE_GIB", "TENSORFOLD_HIP_MEMORY_LIMIT_GB",
  "TENSORFOLD_HIP", "HF_HUB_OFFLINE", "HF_TOKEN",
]

[inputs]
model = { positional = true }
draft = { arg = "--drafter" }
ctx = { arg = "--context" }
alias = { arg = "--name" }
key = { env = "TENSORFOLD_API_KEY" }
temperature = { arg = "--temperature" }
top_p = { arg = "--top-p" }
top_k = { arg = "--top-k" }
```

### 5.2 `reviews/tensorfold-hip-<DIGEST12>.toml`

```toml
image = "ghcr.io/omacom/omarchy-local-ai/tensorfold-hip@sha256:<DIGEST>"
publisher = "Omacom (built and published by .github/workflows/images.yml from images/tensorfold-hip as tensorfold-hip:1.5.0-<RUN>: TensorFold v1.5.0 built from source for gfx1151 with Zig 0.17.0 and Arch ROCm <ROCM_VERSION> runtime closure)"
reviewer = "<REVIEWER>"
date = "<YYYY-MM-DD>"
version = "TensorFold 1.5.0 (63932098), native HIP build (-Dgpu=gfx1151 -Dcpu=x86_64_v3) with xgrammar v0.2.8, libjpeg-turbo 3.1.4.1, libwebp 1.6.0, and Arch ROCm <ROCM_VERSION> runtime libraries"
source = "open"
license_url = "https://raw.githubusercontent.com/ashhart/TensorFold/639320983c420aee853bdbc6d139e73675a6d1f4/LICENSE"
license_sha256 = "cfc7749b96f63bd31c3c42b5c471bf756814053e847c10f3eb003417bc523d30"
checked = [
  "license: /opt/tensorfold/LICENSES/tensorfold/LICENSE matches Apache-2.0 at 63932098. /opt/tensorfold/LICENSES includes notices for TensorFold, xgrammar, dlpack, libjpeg-turbo, libwebp, dynamic pacman -Qoq Arch package notices + PACKAGES.txt, and /opt/tensorfold/LICENSES/spdx/.",
  "build: images.yml run <RUN_ID> published the amd64 image. Zig 0.17.0, libjpeg-turbo 3.1.4.1, and libwebp 1.6.0 were verified by SHA-256; TensorFold (63932098) and xgrammar (97787376 / dlpack bbd2f4d3) were verified by exact git commit SHA.",
  "behavior: self-contained ROCm runtime verified on a clean-room gfx1151 host (no host hip-runtime-amd/rocblas/hipblaslt/miopen-hip; all 6 bundled optional libs detected). --no-update-check locked in command; --spill-gib and --prompt-cache-disk reserved; TENSORFOLD_MEMORY_RESERVE_GIB=9, HF_HUB_OFFLINE=1, HOME=/tmp, TMPDIR=/tmp, and MIOpen caches baked into ENV; API key passed via TENSORFOLD_API_KEY.",
  "acceptance (<YYYY-MM-DD>): on <128 GB / 192 GB> gfx1151 host through ./omarchy-local-ai use: read-only root and /models, tmpfs /tmp, CapEff 0, NoNewPrivs set, internal network with no external egress; /v1/models returned 401 without key and with wrong key, 200 with key; clean stop on SIGTERM within 30s.",
  "bench (<YYYY-MM-DD>): ./tools/bench completed on Qwen4 35B-A3B and Qwen3.8 Flash Next with measurement records checked in.",
]
```

### 5.3 Ready-to-Activate Recipes (Supported NOW in `v1.5.0`)

#### `recipes/qwen4-35b-a3b-tensorfold-hip.toml` *(empirically verified on 192 GB `gfx1151`)*

Live 192 GB AMD Ryzen AI Max+ PRO 495 (`gfx1151`) baseline with `Qwen4-35B-A3B-TFQ-4.60 + DFlash2`: 5.2 s load, 26.2 GiB RAM, 96.6–100.2 tok/s short decode, 2054–2151 tok/s prefill, 83.5 tok/s 32K long decode, 188.5 tok/s edit, bit-exact drafted parity (`SHA 896c01b9ee8d`), strict JSON via `libtfgrammar.so`. Pin the final published Hugging Face repo revisions and re-record `./tools/bench` against the published GHCR digest in PR 2:

```toml
name = "Qwen4 35B-A3B"
runtime = "tensorfold-hip"
vendor = "qwen"
architecture = "moe"
# TensorFold v1.5.0 flashnext/hip/native.zig returns vision = null (text-only on HIP).
input = ["text"]
reasoning_efforts = ["low", "high", "xhigh"]

[[hardware]]
gpu = "amd-strix-halo"
measured = "measurements/qwen4-35b-a3b-tensorfold-hip-strix-halo.toml"

[[artifacts]]
repo = "<UPSTREAM_QWEN4_35B_A3B_TFQ_REPO>"
revision = "<40_HEX_COMMIT>"
license = "apache-2.0"
files = ["*.safetensors", "*.json", "chat_template.jinja", "vocab.json"]
dest = "target"
model = "."

[[artifacts]]
repo = "<UPSTREAM_QWEN4_35B_A3B_DFLASH2_REPO>"
revision = "<40_HEX_COMMIT>"
license = "apache-2.0"
files = ["*.safetensors", "config.json"]
dest = "drafter"
draft = "."

# 128 GB / 192 GB: 262K context, 4 streams + 24 GiB prompt cache.
# Adjust peaks from tools/bench on target hardware before removing this comment.
[[variant]]
ctx = 262144
peak_ram_gib = 76
peak_gpu_gib = 52
args = ["--parallel", "4", "--prompt-cache-gib", "24"]

# 64 GB: 262K context, 2 streams + 6 GiB prompt cache.
[[variant]]
ctx = 262144
peak_ram_gib = 52
peak_gpu_gib = 46
args = ["--parallel", "2", "--prompt-cache-gib", "6"]

[sampling]
temperature = 1.0
top_p = 0.95
top_k = 20

[server]
args = ["--max-tokens", "65536"]
```

#### `recipes/qwen3.8-flash-next-tensorfold-hip.toml`

```toml
name = "Qwen3.8 Flash Next"
runtime = "tensorfold-hip"
vendor = "qwen"
architecture = "moe"
# TensorFold v1.5.0 flashnext/hip/native.zig returns vision = null (text-only on HIP).
input = ["text"]

[[hardware]]
gpu = "amd-strix-halo"
measured = "measurements/qwen3.8-flash-next-tensorfold-hip-strix-halo.toml"

# TensorFold's MLX affine 4-bit, group-32 export with its MTP head (~73 GiB uploaded, n-gram tables
# mmap'd from shards). Same pinned artifact as recipes/qwen3.8-flash-next-tensorfold.toml.
[[artifacts]]
repo = "TensorFold/Qwen3.8-Flash-Next-MLX-4bit-MTP"
revision = "2b170fa6309d5d1ee380b35636075fac7945f286"
license = "other (Qwen3.8-Flash-Next model license, see the model card)"
files = ["*.safetensors", "*.json", "chat_template.jinja", "merges.txt", "vocab.json"]
dest = "target"
model = "."

# 192 GB Gorgon Halo: larger prompt cache (24 GiB) within the 176.6 GiB GTT ceiling.
# Adjust peaks from tools/bench on target hardware before removing this comment.
[[variant]]
ctx = 262144
peak_ram_gib = 108
peak_gpu_gib = 104
args = ["--parallel", "1", "--prompt-cache-gib", "24"]

# 128 GB Strix Halo: single stream + 8 GiB prompt cache (matches GB10 128 GB envelope).
[[variant]]
ctx = 262144
peak_ram_gib = 90
peak_gpu_gib = 88
args = ["--parallel", "1", "--prompt-cache-gib", "8"]

[sampling]
temperature = 1.0
top_p = 0.95
top_k = 20

[server]
args = ["--max-tokens", "65536"]
```

> **Note on `Qwen3.8-27B`**: Although `qwen3_5` dense kernels are supported in TensorFold `v1.5.0` HIP, `recipes/qwen3.8-27b-tensorfold.toml` is already marked `retired = true` in the existing catalog (superseded by Qwen4 35B-A3B), so no new `Qwen3.8-27B` HIP recipe needs to be added in PR 2.

### 5.4 Forward-Ready Templates (Pending Upstream TensorFold HIP Families)

Parallel upstream TensorFold HIP PR work is underway for these families. Once upstream `ashhart/TensorFold` registers them in `zig/src/native/hip.zig`, bump `TF_VERSION` / `COMMIT` in `images/tensorfold-hip/Containerfile`, republish the image digest, and fill in the exact pinned checkpoint revisions and measured peaks:

#### `recipes/muse-glimmer-1.5-30b-tensorfold-hip.toml` *(forward template)*

```toml
name = "Muse Glimmer 1.5 30B"
runtime = "tensorfold-hip"
vendor = "meta"
architecture = "dense"
# Update to ["text", "image"] and add --vision only once upstream HIP registers vision support.
input = ["text"]
reasoning_efforts = ["low", "medium", "high", "xhigh"]

[[hardware]]
gpu = "amd-strix-halo"
measured = "measurements/muse-glimmer-1.5-30b-tensorfold-hip-strix-halo.toml"

[[artifacts]]
repo = "<UPSTREAM_MUSE_1_5_TENSORFOLD_REPO>"
revision = "<40_HEX_COMMIT>"
license = "apache-2.0"
files = ["*.safetensors", "*.json", "chat_template.jinja"]
dest = "target"
model = "."

[[artifacts]]
repo = "<UPSTREAM_MUSE_1_5_DFLASH2_REPO>"
revision = "<40_HEX_COMMIT>"
license = "apache-2.0"
files = ["*.safetensors", "config.json"]
dest = "drafter"
draft = "."

# Expected 64 GB+ budget: ~24–30 GiB at 262K context (hybrid attention keeps KV compact).
[[variant]]
ctx = 262144
peak_ram_gib = 30
peak_gpu_gib = 28
args = ["--parallel", "1", "--prompt-cache-gib", "8"]

# Expected 32 GB budget: 131K context.
[[variant]]
ctx = 131072
peak_ram_gib = 23
peak_gpu_gib = 21
args = ["--parallel", "1", "--prompt-cache-gib", "2"]

[sampling]
temperature = 1.0
top_p = 0.95
top_k = 64

[server]
args = ["--max-tokens", "65536"]
```

#### `recipes/deepseek-v4.1-flash-tensorfold-hip.toml` *(forward template — 192 GB Gorgon Halo)*

```toml
name = "DeepSeek V4.1 Flash"
runtime = "tensorfold-hip"
vendor = "deepseek"
architecture = "moe"
experimental = true
# Update to ["text", "image"] and add --vision only once upstream HIP registers vision support.
input = ["text"]

[[hardware]]
gpu = "amd-strix-halo"
measured = "measurements/deepseek-v4.1-flash-tensorfold-hip-strix-halo.toml"

# Fits 192 GB Gorgon Halo (~176.6 GiB desktop GTT ceiling / ~178.6 GiB Tiny ceiling) when Engram
# tables remain mmap'd from SSD and active weights fit within ~165 GiB.
[[artifacts]]
repo = "<UPSTREAM_DEEPSEEK_V4_1_FLASH_TENSORFOLD_REPO>"
revision = "<40_HEX_COMMIT>"
license = "mit"
files = ["*.safetensors", "*.json", "chat_template.jinja"]
dest = "target"
model = "."

[[variant]]
ctx = 1048576
peak_ram_gib = 167
peak_gpu_gib = 166
args = ["--parallel", "1", "--prompt-cache-gib", "4"]

[sampling]
temperature = 1.0
top_p = 1.0
top_k = 0

[server]
args = ["--max-tokens", "65536"]
```

---

## 6. Verification Checklist for PR 2

Before submitting PR 2 with the pinned digest and recipes:

1. `./omarchy-local-ai validate . --online` passes with zero errors.
2. `./tests/engine-test.sh` passes completely.
3. On a `gfx1151` host (ideally one **without** host `hip-runtime-amd` installed as well as a 192 GB Gorgon Halo / 128 GB Strix Halo):
   - `podman run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none --tmpfs /tmp <IMAGE> sh -c "<.github/images.json check>"` exits 0.
   - `podman run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges --network=none --tmpfs /tmp --device /dev/kfd --device /dev/dri --group-add keep-groups <IMAGE> tensorfold-native capabilities --json` reports `"backends": ["hip"]`, a non-null `"chip"` (`"rdna3"` on `gfx1151` in TensorFold `v1.5.0`), and `"found": true` for `rocBLAS`, `hipBLASLt`, `MIOpen`, `libjpeg-turbo` (`usable: true`), `libwebp` (`usable: true`), and `TensorFold grammar`.
4. `./omarchy-local-ai use <recipe>` passes post-start auth (401 without/wrong key, 200 with key), serves `/v1/models`, and stops cleanly within 30 s on `SIGTERM`.
5. `./tools/bench <recipe> --output measurements/<recipe>-strix-halo.toml` records real timings, load time, and peak memory against the exact published digest.
