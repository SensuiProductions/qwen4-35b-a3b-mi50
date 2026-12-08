# qwen4-35b-a3b-mi50

[中文说明](README.md) · by [@hudiniiii](https://x.com/hudiniiii)

HIP kernel patches, `rocBLAS` tuning table, and 120W power/thermal configs for running `Qwen4-35B-A3B` (`UD-Q4_K_M`, 256K context, MTP `spec=4`) on a single passive AMD Instinct MI50 16GB (`gfx906`, Vega 20) + Intel Core i5-13400F + 64GB DDR5 Linux host with [Strata](https://github.com/Niko1221/Strata) (no prebuilt ROCm packages or model weights included).

---

## 1. Benchmarks (120W PPT Cap)

MI50 16GB provides 1,024 GB/s theoretical HBM2 bandwidth (`mclk` 1,000 MHz), native `v_dot4_i32_i8` (`sdot4`), and `v_dot2_f32_f16` (`fdot2`), with no matrix cores (no MFMA / FP8 / FP4). All kernels run in Wave64, dropping from 2 waves/SIMD to 1 wave/SIMD above 128 VGPRs or 32 KiB LDS per workgroup. *(Note: `lspci` prints `32GB` for both 16GB and 32GB MI50 boards under PCI ID `1002:66a1`; check `/sys/class/drm/card*/device/mem_info_vram_total`, which reads `17,163,091,968` bytes on 16GB cards.)*

In stock `-DSTRATA_HIP_GFX906=ON -DSTRATA_ENABLE_HIP=OFF` builds, `STRATA_ROCBLAS_AVAILABLE` is disabled, prompt GEMMs default to `STRATA_HIP_PROMPT_F16=0` (~555–579 tok/s prefill), K-quants (`Q4_K`/`Q5_K`/`Q6_K`) bypass Tile-8 `i8b_kernel`, and `k8v4` attention uses a generic scalar path.

Results below were measured under a 120W hardware PPT cap (`Qwen4-35B-A3B UD-Q4_K_M`, `kv=k8v4`, `--ple-io direct`, `--spec 4 --spec-min-p 0.5`, `STRATA_ROUTE_TAIL_SKIP=0`). Prior to the Dec 7 MTP weight update, daily 120W solo MTP decode ran at 76–101 tok/s (up to 103 tok/s at stock 190W, and 76.1 tok/s average across 120 logged agent turns); with the Dec 7 MTP weights, English code decode reaches 107.6 tok/s.

| Configuration (120W Cap) | Chunk | Full-Chunk Prefill | Prompt E2E (12.6K unless noted) | Short-Bench Decode (EN / ZH) |
| :--- | :---: | :---: | :---: | :---: |
| Stock `gfx906` baseline (`PROMPT_F16=0`) | 1024 | 602–656 tok/s | 579.3 tok/s (21.84 s) | 84.0 / 80.2 tok/s |
| Community 32GB MI50 ref (`Strata#8409`, `Q8_0`, `K=2`) | 4096 | 753–786 tok/s | - | 76.2–82.6 tok/s |
| + FP16 prefill + 77-row `rocBLAS` table + small-N BF16 | 8192 | 1,154.3 tok/s | 1,077.0 tok/s (11.75 s) | 87.5 / 82.1 tok/s |
| + Single-buffered K-quant Tile-8 (`i8b_kernel`) | 8192 | 1,216.2 tok/s | 1,114.7 tok/s (11.35 s) | 87.8 / 82.1 tok/s |
| + Wave64 `k8v4` `fdot2` attention (8K chunk) | 8192 | **1,238.4 tok/s** | **1,138.1 tok/s** (11.12 s) | 84.4 / 82.2 tok/s |
| + Wave64 `k8v4` `fdot2` attention (4K chunk) | 4096 | 1,102–1,166 tok/s | 1,027.0 tok/s (12.32 s) | 85.9 / 81.4 tok/s |
| + Dec 7 updated MTP weights (4K chunk, baseline) | 4096 | 1,119–1,177 tok/s | 1,018.2 tok/s (8.5K, 8.31 s) | **108.0 / 84.3 tok/s** |
| + 6-path `f16_io` + single-pass `dot2` QSA (4K chunk) | 4096 | 1,184–1,236 tok/s | 1,064.9 tok/s (8.5K, 7.95 s) | **107.6 / 83.9 tok/s** |

*Note: the last two rows use Qwen's Dec 7 updated MTP weights (`Qwen/Qwen4-35B-A3B` `e45bb952` / `unsloth/Qwen4-35B-A3B-GGUF` `400b9113`), raising code draft acceptance from `77.1%` to `93.5%` (8K 3-needle recall decode at `101.3 tok/s`, `93.8%` acceptance). With Strata's adaptive early-stop (`--spec-min-p 0.5`), `--spec 4` outperforms `--spec 2` (`107.6` vs `94.2 tok/s` on code; `101.3` vs `84.3 tok/s` on 8K recall).*

### Summary of Kernel & Engine Changes

1. **77-row `f16o` `rocBLAS` table + workspace binding** ([`configs/gfx906-rocblas-5.5.0.cd957402309.txt`](configs/gfx906-rocblas-5.5.0.cd957402309.txt), [`patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch`](patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch)): enables `STRATA_ROCBLAS_AVAILABLE=1` on `STRATA_HIP_GFX906`, binds `Gemm`'s workspace via `rocblas_set_workspace`, and selects FP32-accumulating `rocBLAS` solutions per `(N, K, ldy, T)` shape.
2. **128-bit FP16/BF16 staging + Wave64 small-N BF16 kernel** (`gemm.cu`): vectorizes `widen_rows_f16` and `bf16_to_f16_rows` to 128-bit loads/stores, and computes `N <= 4` BF16 projections (Qwen4 hyper-connection inject `N=4, K=8192` and shared gate `N=1, K=2048`) directly in a Wave64 `FP16 * BF16 -> FP32` reduction kernel (`52 ms` across 40 layers at `T=8192`).
3. **Single-buffered `<= 32 KiB` LDS K-quant Tile-8 `i8b_kernel`** (`i8_expert.cuh`, `STRATA_I8B_KQUANT=1`): keeps `Q4_K`/`Q5_K`/`Q6_K` and `IQ4_XS` Tile-8 shared memory at 26.1–27.2 KiB (preserving 2 blocks/CU on MI50) with 3-operand `v_dot4_i32_i8`. Reduces 8K-chunk `gemm gate/up` from `2,139 ms` to `1,807 ms` with bit-identical output against Tile-4.
4. **Wave64 `k8v4` `fdot2` decode attention** (`qsa_decode_attn.cu`): reduces 8K-chunk `qsa attn` from `1,189 ms` to `1,010 ms`.
5. **6-path `f16_io`, single-pass `dot2` QSA prompt attention, & ELF spill check** (`prefill.cpp`, `qsa_prompt_attn.cu`, `mtp.cpp`, [`tools/elf-audit-gfx906.py`](tools/elf-audit-gfx906.py)):
   - adds the 3 missing `defined(STRATA_HIP_GFX906)` guards in `mtp.cpp`;
   - enables 6-path `Gemm::f16_io_` direct FP16 outputs (`STRATA_HC_MIX_H16` / `GDN_Z` / `PF_QKV` / `PF_BO` / `PF_SHEXP` / `PF_LO`), saving ~59 ms per 4K chunk by eliminating intermediate `widen_rows_f16` round-trips;
   - adds a single-pass online-softmax `v_dot2_f32_f16` QSA prompt attention kernel (`STRATA_QSA_PF_DOT2_GFX906=1`, `G=8`, supporting both `int8` and `k8v4`, Q kept in registers, 73–80 VGPRs / 16 KiB LDS, 3–4 blocks/CU), cutting 4K-chunk `qsa attn` from `570 ms` to `416 ms` (1.37x). Static AMDHSA fatbin check confirms 0 register spills across all hot kernel instances (`<= 128` VGPRs).

---

## 2. 120W Power Cap & Memory Layout

### Persistent 120W PPT Cap via `udev`

MI50 uses a passive server fin-stack cooled by chassis duct airflow. At the card's 190W default limit, sustained loads push junction temperature to 82–86 C and drive the duct fan to 3,500–3,760 RPM. Because sparse MoE decode on `gfx906` is bound by HBM2 bandwidth (`mclk` 1,000 MHz) rather than peak core clock, capping PPT to 120W keeps `mclk` at 1,000 MHz while lowering junction temperature and fan noise:

```bash
# Edit the PCI BDF inside if needed
sudo cp configs/99-mi50-power-cap.rules /etc/udev/rules.d/
sudo udevadm control --reload-rules && sudo udevadm trigger -s hwmon
```

| PPT Cap | Sustained GPU Power | Junction Temp | Duct Fan (`SYS_FAN4`) | Observed MTP Decode |
| :--- | :---: | :---: | :---: | :---: |
| 190 W (card default) | 180–198 W | 82–86 C | 3,500–3,760 RPM | 80–103 tok/s |
| 120 W (`udev`) | 115–120 W | 71–76 C | 2,200–2,600 RPM | 76–101 tok/s |
| 100 W | ~100 W | < 70 C | 1,666–2,068 RPM | Occasional `mclk` dip |

### VRAM & Host RAM Allocation (16GB VRAM + 64GB RAM)

- **NVMe Engram streaming (`--ple-io direct`)**: streams the 10.7 GiB per-layer embedding shard (`00002-of-00002.gguf`) directly from NVMe (~1.4% non-MTP decode impact), leaving >20 GiB free host RAM on a 64GB machine.
- **CPU vision encoder (`strata-vision` on AVX2)**: runs `mmproj-BF16.gguf` (861 MiB) on CPU (~900 MiB RAM, 0 VRAM, ~9.7 s on an HD screenshot), keeping all 16 GiB HBM2 available for ~5,000 resident hot experts (~9.2 GiB) and KV cache.

---

## 3. Multi-Slot Concurrency Notes (`--batch 2` vs `--batch 4`)

Across 120 logged coding-agent turns (9.23M prompt tokens, 96.3% prefix reuse, 76.9% MTP acceptance), single-slot MTP decode averaged 76.1 tok/s. Under `--batch 4` with four concurrent tool-calling agents, per-stream average decode dropped to 10–12.5 tok/s even though instantaneous single-step decode remained ~54 tok/s.

Main causes on non-matrix-core GPUs:
1. **Mid-session cold prefills**: 4-slot eviction plus GDN linear-attention prefix resets on non-strict history edits ([`Niko1221/Strata#7966`](https://github.com/Niko1221/Strata/issues/7966)) trigger 35K–40K cold prefills mid-task, blocking decode for several seconds per chunk.
2. **Decode duty-cycle budget**: with default `STRATA_BATCH_DECODE_SHARE=0.5`, active decode slots get `0.5 * T_chunk` between prefill chunks, capping decode wall-time share at `1/3` during sustained prefill.
3. **Temporary expert-slot borrowing**: prefill borrows VRAM expert cache slots as scratch space, pushing more decode expert lookups to DDR5 CPU threads.
4. **No MTP in multi-slot batch steps**: concurrent active slots fall back to 1 token/step without MTP drafting.

For daily use on a single MI50 16GB, `--batch 2` with `--conversation-cache-mib 3072` and `--kv-resident 40960` keeps most turns on the solo MTP path (`--prefill 4096` for faster cold TTFT, or `1024` for smoother 2-slot interleaving).

---

## 4. Layout & Usage

```text
qwen4-35b-a3b-mi50/
├── configs/
│   ├── 99-mi50-power-cap.rules                # udev 120W PPT limit
│   ├── fancontrol.example                     # PWM curve with 3-sample moving average
│   ├── gfx906-rocblas-5.5.0.cd957402309.txt   # 77-row f16o rocBLAS tuning table
│   └── run-qwen4-16gb.sh                      # 256K ctx + NVMe Engram launch script
├── patches/
│   ├── 0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch
│   └── 0002-wave1-7-gfx906-full-reference.patch
└── tools/
    ├── elf-audit-gfx906.py                    # AMDHSA fatbin VGPR & spill checker
    └── thermal-guard.py                       # sysfs thermal / fan / RAM watchdog
```

- `patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch`: standalone patch against upstream `Niko1221/Strata` `main` (`209be8e6`) adding `gfx906` `STRATA_ROCBLAS_TUNING`, 128-bit FP16/BF16 helpers, small-N BF16 kernel, and the 77-row `f16o` table.
  ```bash
  git -C /path/to/Strata apply --check patches/0001-upstream-main-209be8e6-gfx906-prefill-gemm-rocblas.patch
  ```
- `patches/0002-wave1-7-gfx906-full-reference.patch`: full `gfx906` engine diff against upstream `Niko1221/Strata` commit `d1c3a351` (adds K-quant Tile-8 `i8_expert.cuh`, Wave64 `k8v4` `fdot2` `qsa_decode_attn.cu`, single-pass `dot2` `qsa_prompt_attn.cu`, 6-path `f16_io`, Wave64 0-spill MMVQ/GDN/router kernels, and `.cpp` `STRATA_HIP_GFX906` guards).
- `configs/run-qwen4-16gb.sh`: launch script template (`KV_TYPE=int8` can be set in place of `k8v4` for lossless KV).
- `tools/elf-audit-gfx906.py` & `tools/thermal-guard.py`:
  ```bash
  python3 tools/elf-audit-gfx906.py --binary /path/to/build/strata --llvm-bin /opt/rocm/llvm/bin --out ./elf-audit-out
  python3 tools/thermal-guard.py --pci-bdf 0000:03:00.0 --board-hwmon nct6687 --fan-input fan6_input --out ./run-log -- ./your-cmd
  ```

## Acknowledgments & Related `gfx906` Projects

- [Niko1221/Strata](https://github.com/Niko1221/Strata) — upstream local inference engine
- [LianHe-BI/dual-mi50-strata-x99](https://github.com/LianHe-BI/dual-mi50-strata-x99) (MIT) — reference design for 6-path `f16_io` direct FP16 output and Zero-LDS Q `v_dot2_f32_f16` single-pass QSA prompt attention (adapted here for `G=8` and `k8v4`)
- [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) & [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) — Dec 7 updated MTP speculative decoding weights
- [xxDoman/strata-gfx906](https://github.com/xxDoman/strata-gfx906) — `gfx906` Docker builds
- [sixvolts/reinstinct](https://github.com/sixvolts/reinstinct) & [0c33/mi50-vllm-lab](https://github.com/0c33/mi50-vllm-lab) — custom Wave64 HIP inference kernels for MI50 / MI60
- [nlzy/vllm-gfx906](https://github.com/nlzy/vllm-gfx906) & [mixa3607/ML-gfx906](https://github.com/mixa3607/ML-gfx906) — vLLM and ROCm ML builds maintained for Vega 20
- [LaoBro/ComfyUI-GPU-Tuning](https://github.com/LaoBro/ComfyUI-GPU-Tuning) — runtime ComfyUI `gfx906` / RDNA2 kernel tuning

## License

MIT License.
