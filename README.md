# qwen4-35b-a3b-mi50

[English](README_en.md) · by [@hudiniiii](https://x.com/hudiniiii)

在单张被动散热 AMD Instinct MI50 16GB（`gfx906`，Vega 20）+ Intel Core i5-13400F + 64GB DDR5 + Linux 主机上，基于 [Strata](https://github.com/Niko1221/Strata) 运行 `Qwen4-35B-A3B`（`UD-Q4_K_M`，256K 上下文，MTP `spec=4`）的 HIP 算子补丁、`rocBLAS` 调优表与 120W 限功配置（不含预编译 ROCm 包或模型权重）。

---

## 1. 实测性能（120W 功耗上限）

MI50 16GB 具备 1,024 GB/s 的 HBM2 理论带宽（`mclk` 1,000 MHz）、原生 `v_dot4_i32_i8`（`sdot4`）与 `v_dot2_f32_f16`（`fdot2`），但无硬件矩阵核（无 MFMA / FP8 / FP4），固定 Wave64 执行，单核超过 128 VGPR 或单 workgroup 超过 32 KiB LDS 时驻留度会从 2 waves/SIMD 降至 1 wave/SIMD。*（注：`lspci` 会将 16GB 与 32GB 版 MI50 统印为 `32GB`，实际物理显存看 `/sys/class/drm/card*/device/mem_info_vram_total`，16GB 卡为 `17,163,091,968` 字节。）*

上游 Strata 在 `-DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF` 构建下默认未开启 `STRATA_ROCBLAS_AVAILABLE`，`STRATA_HIP_PROMPT_F16=0` 时冷读 Prefill 约 555–579 tok/s，K-quants（`Q4_K`/`Q5_K`/`Q6_K`）未走 Tile-8 `i8b_kernel`，`k8v4` 注意力也走通用标量路径。

以下数据均在 `udev` 锁 120W 功耗下测得（`Qwen4-35B-A3B UD-Q4_K_M`、`kv=k8v4`、`--ple-io direct`、`--spec 4 --spec-min-p 0.5`、`STRATA_ROUTE_TAIL_SKIP=0`）。更新 12 月 7 日新版 MTP 权重前，日常 120W 单路解码在 76–101 tok/s 之间（默认 190W 最高 103 tok/s；120 轮真实 Agent 会话均值 76.1 tok/s）；换用 12 月 7 日新版 MTP 权重后，英文代码基准解码升至 107.6 tok/s。

| 配置（全程 120W） | 切块 | 满块 Prefill | 端到端冷读（默认 12.6K） | 短基准 Decode (英文 / 中文) |
| :--- | :---: | :---: | :---: | :---: |
| 原版 `gfx906` 默认 (`PROMPT_F16=0`) | 1024 | 602–656 tok/s | 579.3 tok/s (21.84 s) | 84.0 / 80.2 tok/s |
| 社区 32GB MI50 参照 (`Strata#8409`, `Q8_0`, `K=2`) | 4096 | 753–786 tok/s | - | 76.2–82.6 tok/s |
| + FP16 Prefill + 77 行 `rocBLAS` 表 + 小矩阵直算 | 8192 | 1,154.3 tok/s | 1,077.0 tok/s (11.75 s) | 87.5 / 82.1 tok/s |
| + 单缓冲 K-quant Tile-8 (`i8b_kernel`) | 8192 | 1,216.2 tok/s | 1,114.7 tok/s (11.35 s) | 87.8 / 82.1 tok/s |
| + Wave64 `k8v4` `fdot2` 注意力（8K 切块） | 8192 | **1,238.4 tok/s** | **1,138.1 tok/s** (11.12 s) | 84.4 / 82.2 tok/s |
| + Wave64 `k8v4` `fdot2` 注意力（4K 切块） | 4096 | 1,102–1,166 tok/s | 1,027.0 tok/s (12.32 s) | 85.9 / 81.4 tok/s |
| + 换用 12 月 7 日新版 MTP 权重（4K 切块，基线对照） | 4096 | 1,119–1,177 tok/s | 1,018.2 tok/s (8.5K, 8.31 s) | **108.0 / 84.3 tok/s** |
| + 6 路 `f16_io` 直连 + 单遍 `dot2` QSA（4K 切块） | 4096 | 1,184–1,236 tok/s | 1,064.9 tok/s (8.5K, 7.95 s) | **107.6 / 83.9 tok/s** |

*注：最后两行使用 Qwen 12 月 7 日新版 MTP 权重（`Qwen/Qwen4-35B-A3B` `e45bb952` / `unsloth/Qwen4-35B-A3B-GGUF` `400b9113`），代码草稿接受率由 `77.1%` 升至 `93.5%`（8K 三探针召回 Decode `101.3 tok/s`，接受率 `93.8%`）。在 Strata 的动态早停（`--spec-min-p 0.5`）下，`--spec 4` 实测优于 `--spec 2`（代码 `107.6` vs `94.2 tok/s`，8K 召回 `101.3` vs `84.3 tok/s`）。*

### 主要算子与引擎改动

1. **77 行 `f16o` `rocBLAS` 调优表与 workspace 绑定**（[`configs/gfx906-rocblas-5.5.0.cd957402309.txt`](configs/gfx906-rocblas-5.5.0.cd957402309.txt)、[`patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch`](patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch)）：在 `STRATA_HIP_GFX906` 下启用 `STRATA_ROCBLAS_AVAILABLE=1`，将预分配缓冲区传入 `rocblas_set_workspace`，并按 `(N, K, ldy, T)` 维度匹配 FP32 累加的 `rocBLAS` kernel。
2. **128-bit FP16/BF16 预处理与 Wave64 小矩阵 BF16 直算核**（`gemm.cu`）：将 `widen_rows_f16` 与 `bf16_to_f16_rows` 改为 128-bit 向量读写；对 `N <= 4` 的窄 BF16 投影（如 Hyper-Connection inject `N=4, K=8192` 与共享专家门控 `N=1, K=2048`）直接由单个 Wave64 核完成 `FP16 * BF16 -> FP32` 归约（8K 块下 40 层 `hc read: inject` 耗时 `52 ms`）。
3. **单缓冲 `<= 32 KiB` LDS K-quant Tile-8 `i8b_kernel`**（`i8_expert.cuh`，`STRATA_I8B_KQUANT=1`）：将 `Q4_K`/`Q5_K`/`Q6_K` 与 `IQ4_XS` 的 Tile-8 共享内存控制在 26.1–27.2 KiB（满足 MI50 `<= 32 KiB` 2 blocks/CU 驻留条件），并使用三操作数 `v_dot4_i32_i8`。8K 块下 `gemm gate/up` 从 `2,139 ms` 降至 `1,807 ms`，输出与 Tile-4 逐比特一致。
4. **Wave64 `k8v4` `fdot2` 解码注意力核**（`qsa_decode_attn.cu`）：8K 块下 `qsa attn` 从 `1,189 ms` 降至 `1,010 ms`。
5. **6 路 `f16_io` 直连、单遍 `dot2` QSA Prompt Attention 与 ELF 静态检查**（`prefill.cpp`、`qsa_prompt_attn.cu`、`mtp.cpp`、[`tools/elf-audit-gfx906.py`](tools/elf-audit-gfx906.py)）：
   - 补齐 `mtp.cpp` 3 处 `defined(STRATA_HIP_GFX906)` 守卫；
   - 接入 6 路 `Gemm::f16_io_` FP16 输出直连（`STRATA_HC_MIX_H16` / `GDN_Z` / `PF_QKV` / `PF_BO` / `PF_SHEXP` / `PF_LO`），消除中间 `widen_rows_f16` 往返，4K 满块净省 ~59 ms；
   - 接入 `G=8` + `k8v4`/`int8` 双模单遍在线 Softmax `v_dot2_f32_f16` Prompt Attention（`STRATA_QSA_PF_DOT2_GFX906=1`，Q 驻寄存器、仅占 73–80 VGPR 与 16 KiB LDS，3–4 blocks/CU），4K 满块 `qsa attn` 由 `570 ms` 降至 `416 ms`（1.37×）；AMDHSA fatbin 静态检查确认全部热核实例 0 寄存器溢出（`<= 128` VGPR）。

---

## 2. 120W 限功与内存/显存分配

### `udev` 持久化 120W 功耗上限

MI50 为无风扇被动散热卡，靠机箱导流扇散热。本卡默认 190W 上限下，持续负载结温会升至 82–86 C，风道扇拉升至 3,500–3,760 RPM。由于稀疏 MoE 解码在 `gfx906` 上主要受限于 HBM2 带宽（`mclk` 1,000 MHz）而非核心最高频率，锁 120W 后显存频率仍保持 1,000 MHz，结温与风扇转速明显回落：

```bash
# 按需修改规则文件中的 PCI 地址
sudo cp configs/99-mi50-power-cap.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger -s hwmon
```

| 功耗上限 | 持续 GPU 功耗 | 结温 | 机箱风道扇 (`SYS_FAN4`) | 日常 MTP 解码区间 |
| :--- | :---: | :---: | :---: | :---: |
| 190 W（默认） | 180–198 W | 82–86 C | 3,500–3,760 RPM | 80–103 tok/s |
| 120 W (`udev`) | 115–120 W | 71–76 C | 2,200–2,600 RPM | 76–101 tok/s |
| 100 W | ~100 W | < 70 C | 1,666–2,068 RPM | 偶发 `mclk` 降频 |

### 显存与主机内存分配（16GB 显存 + 64GB 内存）

- **Engram 词表直读 NVMe（`--ple-io direct`）**：10.7 GiB 的逐层词表分片（`00002-of-00002.gguf`）直接走 NVMe 读取，不占主机内存（无 MTP 下解码损耗约 1.4%），64GB 主机可保留 20 GiB 以上空闲内存。
- **CPU 视觉侧车（`strata-vision` AVX2）**：`mmproj-BF16.gguf`（861 MiB）在 CPU 上运行（约占 900 MiB 内存、0 显存，高清截图端到端约 9.7 s），把 16 GiB HBM2 留给约 5,000 个常驻热专家（~9.2 GiB）与 KV 缓存。

---

## 3. 多槽并发与途中 Prefill 瓶颈说明（`--batch 2` vs `--batch 4`）

120 轮写代码 Agent 日志（累计 923 万输入 tokens，前缀复用率 96.3%，MTP 接受率 76.9%）中，单路平均解码为 76.1 tok/s。但开启 `--batch 4` 同时跑 4 个频繁调用工具的 Agent 时，尽管出字槽位单步瞬时速率仍有 ~54 tok/s，单路平均吞吐会跌至 10–12.5 tok/s。

无矩阵核显卡上的主要叠加因素：
1. **会话中途全量冷 Prefill**：4 槽抢占加上 GDN 线性注意力在非严格前缀续写时无法回滚状态（见 [`Niko1221/Strata#7966`](https://github.com/Niko1221/Strata/issues/7966)），会在中途触发 35K–40K 冷重读，每个切块阻塞解码数秒。
2. **插空解码占空比**：默认 `STRATA_BATCH_DECODE_SHARE=0.5` 下，每算完一个耗时 `T_chunk` 的 Prefill 块给解码槽位分配 `0.5 * T_chunk` 预算，持续重读期间解码时间占比上限为 `1/3`。
3. **热专家槽临时借用**：Prefill 会临时借用部分显存专家缓存槽作激活缓冲，增加插空解码落回 DDR5 CPU 线程的比例。
4. **多槽批模式不走 MTP**：多槽同时活跃时退回每步 1 token，不启用单路 MTP 草稿加速。

单张 16GB MI50 日常设为 `--batch 2`、配合 `--conversation-cache-mib 3072` 与 `--kv-resident 40960`（偏单路大文件首字延迟用 `--prefill 4096`，偏双路平顺度用 `1024`），多数轮次可维持单路 MTP 加速。

---

## 4. 目录与用法

```text
qwen4-35b-a3b-mi50/
├── configs/
│   ├── 99-mi50-power-cap.rules                # udev 120W 功耗上限规则
│   ├── fancontrol.example                     # 带 3 次滑动平均的 PWM 风扇配置示例
│   ├── gfx906-rocblas-5.5.0.cd957402309.txt   # 77 行 f16o rocBLAS 调优表
│   └── run-qwen4-16gb.sh                      # 256K 上下文 + NVMe Engram 启动脚本
├── patches/
│   ├── 0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch
│   └── 0002-wave1-7-gfx906-full-reference.patch
└── tools/
    ├── elf-audit-gfx906.py                    # AMDHSA fatbin VGPR 与寄存器溢出检查
    └── thermal-guard.py                       # sysfs 温度 / 风扇 / 内存守护脚本
```

- `patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch`：基于上游 `Niko1221/Strata` `main`（`209be8e6`）的独立补丁（含 `gfx906` `STRATA_ROCBLAS_TUNING`、128-bit FP16/BF16 预处理、小矩阵 BF16 直算核及 77 行 `f16o` 调优表）。
  ```bash
  git -C /path/to/Strata apply --check patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch
  ```
- `patches/0002-wave1-7-gfx906-full-reference.patch`：基于上游 `Niko1221/Strata` commit `d1c3a351` 的完整 `gfx906` 引擎改动参考补丁（含 K-quant Tile-8 `i8_expert.cuh`、Wave64 `k8v4` `fdot2` `qsa_decode_attn.cu`、单遍 `dot2` `qsa_prompt_attn.cu`、6 路 `f16_io` 直连、Wave64 0-spill MMVQ/GDN/Router 核及 `.cpp` `STRATA_HIP_GFX906` 守卫）。
- `configs/run-qwen4-16gb.sh`：启动脚本模板（需要全无损 KV 时可将 `KV_TYPE` 改为 `int8`）。
- `tools/elf-audit-gfx906.py` 与 `tools/thermal-guard.py`：
  ```bash
  python3 tools/elf-audit-gfx906.py --binary /path/to/build/strata --llvm-bin /opt/rocm/llvm/bin --out ./elf-audit-out
  python3 tools/thermal-guard.py --pci-bdf 0000:03:00.0 --board-hwmon nct6687 --fan-input fan6_input --out ./run-log -- ./your-cmd
  ```

## 致谢与相关 `gfx906` 项目

- [Niko1221/Strata](https://github.com/Niko1221/Strata) — 本项目所基于的上游本地推理引擎
- [LianHe-BI/dual-mi50-strata-x99](https://github.com/LianHe-BI/dual-mi50-strata-x99)（MIT）— 6 路 `f16_io` FP16 直连与 Zero-LDS Q `v_dot2_f32_f16` 单遍 QSA Prompt Attention 的核心参考设计（本仓适配至 `G=8` 与 `k8v4`）
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 与 [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — 12 月 7 日新版 MTP 投机解码权重更新
- [xxDoman/strata-gfx906](https://github.com/xxDoman/strata-gfx906) — `gfx906` 容器镜像构建
- [sixvolts/reinstinct](https://github.com/sixvolts/reinstinct) 与 [0c33/mi50-vllm-lab](https://github.com/0c33/mi50-vllm-lab) — 面向 MI50 / MI60 的自定义 Wave64 HIP 推理内核
- [nlzy/vllm-gfx906](https://github.com/nlzy/vllm-gfx906) 与 [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906) — Vega 20 社区维护的 vLLM 与 ROCm 软件栈构建
- [LaoBro/ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning) — ComfyUI `gfx906` / RDNA2 算子调优

## 许可

MIT License。
