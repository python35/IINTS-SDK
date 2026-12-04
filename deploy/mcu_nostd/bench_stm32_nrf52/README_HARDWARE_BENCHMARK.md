# Physical MCU On-Target Benchmark Protocol (`STM32` & `nRF52` `ARM Cortex-M4F`)

> [!IMPORTANT]
> **Methodological Boundary (`Static Cross-Compilation != On-Silicon Proof`):**
> Static cross-compilation (`rustc --target thumbv7em-none-eabihf` and `arm-none-eabi-gcc`) proves instruction-set compatibility, zero heap dependency (`0 B` `.bss`/`.data` malloc), and static `.text`/`.rodata`/stack frame sizes **only**. It does **not** prove real-world microcontroller latency or power, which depend on Flash wait states, ST ART Accelerator / Nordic NVMC `ICACHE` line fills, and SRAM bus contention. Physical cycle counts (`DWT->CYCCNT`) remain marked **`PENDING_PHYSICAL_BOARD_MEASUREMENT`** until executed on a connected `STM32` or `nRF52` board.

## 1. Verified Static Cross-Compiled Artifacts (`Cortex-M4F`, `Cortex-M33F`, `RISC-V ESP32-C3`)

### A. Per-Model Footprint Breakdown (`thumbv7em-none-eabihf` Cortex-M4F)

| Variant | INT8 Model ROM | Persistent State SRAM (`0` Heap) | Stack Frame | Exact MACs / Pass | Physical `DWT->CYCCNT` Status |
| --- | ---: | ---: | ---: | ---: | --- |
| `iints_nano_c8_fault_kd` (`v1`) | `1,216 B` | `16 B` (`PkpdState`) | `2,656 B` | `5,792` | `PENDING_PHYSICAL_BOARD_CONNECTION` |
| `iints_micro_c12_fault_kd` (`v1`) | `1,964 B` | `16 B` (`PkpdState`) | `3,648 B` | `10,992` | `PENDING_PHYSICAL_BOARD_CONNECTION` |
| `tdd_adaptive_v2` (`v2` static, `rho_min=1.0` or `0.40`) | `3,196 B` | `32 B` (`PkpdState` + `TddExoState`) | `~3.8 KiB` | `10,992` *(clean)* / `16,784` *(fault)* | `PENDING_PHYSICAL_BOARD_CONNECTION` |
| `online_quarantined_v2` (`v2` online + pediatric `rho_min=0.40`) | `3,196 B` | **`4,140 B`** (`16 B` TDD + `1,232 B` head/CQR + `2,880 B` 20-slot ring + `12 B` counters) | `~4.1 KiB` | `10,992` + `288` *(per matured h)* | `PENDING_PHYSICAL_BOARD_CONNECTION` |

### B. Full C-ABI Static Library (`libiints_mcu_glucose_int8.a`, All Entrypoints + Benchmarks)

| Target Triple | MCU Family | `.text` (Code) | `.rodata` (Weights + Golden) | `.data` / `.bss` | Total Crate Flash | Physical Cycle Counter |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| `thumbv7em-none-eabihf` | `STM32L4/F4`, `nRF52840` (`Cortex-M4F` hard-FPU) | `13,246 B` | `4,676 B` | `0 B` / `0 B` | **`17,922 B`** (`17.50 KiB`) | `DWT->CYCCNT` (`PENDING_PHYSICAL_BOARD_CONNECTION`) |
| `thumbv8m.main-none-eabihf` | `STM32U5/H5`, `nRF5340`, `RP2350` (`Cortex-M33F` hard-FPU) | `12,802 B` | `4,676 B` | `0 B` / `0 B` | **`17,478 B`** (`17.07 KiB`) | `DWT->CYCCNT` (`PENDING_PHYSICAL_BOARD_CONNECTION`) |
| `riscv32imac-unknown-none-elf` | `ESP32-C3` / `ESP32-C6` (`RV32IMAC` soft-float) | `19,518 B` | `4,676 B` | `0 B` / `0 B` | **`24,194 B`** (`23.63 KiB`) | `rdcycle` CSR (`PENDING_PHYSICAL_BOARD_CONNECTION`) |

Safety gates enforced via compile-time static assertions: `CLINICAL_USE == false` (`0`) and `MEDICAL_DEVICE == false` (`0`).

---

## 2. Host Pre-Flash Parity Self-Test (C99 & `#![no_std]` Rust)

Before flashing a board, verify `< 1e-3 mg/dL` golden-vector parity and quantile non-crossing on the host:

```bash
# Rust #![no_std] parity & safety test suite
cargo test --release --manifest-path deploy/mcu_nostd/Cargo.toml

# Bare-metal Cortex-M4F cross-compilation check (zero std, hardware FPU)
cargo check --release --manifest-path deploy/mcu_nostd/Cargo.toml --target thumbv7em-none-eabihf

# ANSI C99 host parity self-test (GCC / Clang)
gcc -std=c99 -O3 -DIINTS_HOST_SELFTEST=1 deploy/mcu_nostd/bench_stm32_nrf52/c99_dwt_benchmark.c -lm -o bench_selftest
./bench_selftest
```

---

## 3. Flashing & Measuring on Physical Hardware

### Option A — Nordic `nRF52840-DK` (`64 MHz` `ARM Cortex-M4F`, `NVMC->ICACHECNF = 1`)

1. Connect `nRF52840-DK` (`PCA10056`) via J-Link USB (`J2`).
2. Enable `NVMC->ICACHECNF = 0x01` in board startup, call `enable_dwt_cycle_counter()`, and invoke `benchmark_micro_c12_fault_kd_on_board()` / `benchmark_nano_c8_fault_kd_on_board()` (from `rust_cortexm_dwt_bench.rs` or `c99_dwt_benchmark.c`).
3. Flash and stream RTT output with `probe-rs`:
   ```bash
   probe-rs run --chip nRF52840_xxAA target/thumbv7em-none-eabihf/release/nrf52_bench
   ```
4. Convert `DWT->CYCCNT` to wall-clock microseconds at `f_CPU = 64.0 MHz`:
   `latency_us = cycles_p50 / 64.0`.

### Option B — ST `NUCLEO-L476RG` (`80 MHz`) or `NUCLEO-F411RE` (`100 MHz` `ARM Cortex-M4F`)

1. Connect ST-LINK USB (`CN1`). Ensure `FLASH->ACR` enables `PRFTEN | ICEN | DCEN` with appropriate wait states (`LATENCY = 4WS` @ `80 MHz` on `STM32L476`).
2. Compile freestanding C99 harness with `arm-none-eabi-gcc`:
   ```bash
   arm-none-eabi-gcc -std=c99 -O3 -mcpu=cortex-m4 -mthumb -mfpu=fpv4-sp-d16 -mfloat-abi=hard \
     -ffunction-sections -fdata-sections -Wall -Wextra -Werror \
     -c deploy/mcu_nostd/bench_stm32_nrf52/c99_dwt_benchmark.c -o c99_dwt_benchmark.o
   arm-none-eabi-size c99_dwt_benchmark.o
   ```
3. Link against your CubeMX / CMSIS startup + `USART2` (`115200 8N1`) retarget, flash via `openocd` or `STM32_Programmer_CLI`, and record:
   - `cycles_min`, `cycles_p50`, `cycles_p99`, `cycles_max`
   - `stack_highwater_bytes` (`0xA5A5A5A5` sentinel scan)
   - `max_abs_parity_err_mgdl` (`must be < 1e-3 mg/dL`)
   - Active current `I_active` across `CN6 / IDD` jumper (`E_inf = V_DD * I_active * t_inf`).


### Option C — Espressif `ESP32-S3` (`240 MHz` Xtensa LX7 FPU) or `ESP32-C3` (`160 MHz` RISC-V)

1. Drop `deploy/mcu_nostd/bench_stm32_nrf52/esp32_s3_c3_cycle_benchmark.c` into an ESP-IDF project (`idf.py set-target esp32s3` or `esp32c3`, `idf.py build flash`).
2. Capture live `IINTS_MCU_BENCH_JSON:{...}` cycle frames and convert to microseconds automatically via the IINTS CLI:
   ```bash
   iints forecasting mcu-uart-benchmark --port COM4 --baud 115200 --out-json results/mcu_silicon_bench.json
   ```
   When no physical board is attached over USB, this command never fabricates latency numbers and reports `"status": "PENDING_PHYSICAL_BOARD_CONNECTION"` alongside the verified cross-compiled ELF32 section audit.
