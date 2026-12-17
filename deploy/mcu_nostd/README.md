# IINTS `<2 KB` `INT8` Multi-Horizon Glucose TCN — Bare-Metal `#![no_std]` Rust & Freestanding ANSI C99

> **IMPORTANT — PRE-CLINICAL RESEARCH ONLY (`clinical_use=false`, `medical_device=false`):**
> All models, `90%` conformal prediction intervals, and hypoglycemia probability estimates in this directory are pre-clinical research artifacts trained and evaluated on retrospective **OhioT1DM** (`N=12`, `is_synthetic=false`). Never connect these modules to insulin pumps, automated insulin delivery (AID) controllers, or clinical decision-making hardware.

## Memory & Compute Profile

| Firmware Variant | Parameters | `INT8` Weight Bytes | `FP16` Scale/Bias + Meta | Total `INT8` ROM | PK/PD State SRAM | Est. Stack Scratch | Outputs / Pass |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`micro_c12_fault_kd`** | `1,484` | `1,484 B` | `480 B` | **`1,964 B` (`1.918 KiB`)** | `16 B` (`4 × f32`) | `~3.2 KiB` | `12` (`4 horizons × [Q05, Q50, Q95]`) |
| **`nano_c8_fault_kd`** | `868` | `868 B` | `348 B` | **`1,216 B` (`1.188 KiB`)** | `16 B` (`4 × f32`) | `~2.3 KiB` | `12` (`4 horizons × [Q05, Q50, Q95]`) |
| **`symbolic_physio_shield`** (`c99/iints_symbolic_physio_shield_mcu.h`) | `11 / 61 / 133` + `2-Comp Shield` | `0` float (`Q8/Q12/Q14/Q18` `int32_t`) | `0 B` float | **`544 B` (`133p` `int32_t`)** | `12 B` (`11p/61p`), `36 B` (`133p`), `24 B` (`2-Comp Shield`) | `< 128 B` | `12` (`+5..+60m` `Q8`) + `u_cmd_q18` |

Both variants are trained via **Anchored Clean-Teacher Denoising Multi-Horizon Quantile Distillation** (`Round 8`) so that 15–30 min CGM signal dropouts (`LOCF`), AR(1) sensor noise, interstitial lag, and nocturnal **PISA compression artifacts (`-25` to `-40 mg/dL`)** are damped using causal Hovorka/Wilinska `IOB` & `COB` state channels.

## Target Microcontrollers

- **Nordic `nRF52840` / `nRF5340`** (`ARM Cortex-M4F / M33`, `thumbv7em-none-eabihf` / `thumbv8m.main-none-eabihf`)
- **STMicroelectronics `STM32L4` / `STM32WB` / `STM32U5`** (`ARM Cortex-M4F / M33`)
- **Espressif `ESP32-S3` / `ESP32-C6`** (`Xtensa LX7` / `RISC-V`, `riscv32imafc-unknown-none-elf`)

Zero heap (`no malloc`, `no alloc`), zero operating-system calls, and zero external Rust crates (`core` only).

## Verification Commands

```bash
# 1. Pure #![no_std] Rust library + golden-vector numerical parity suite
cargo test --release --manifest-path deploy/mcu_nostd/Cargo.toml

# 2. Freestanding ANSI C99 compile check (GCC / arm-none-eabi-gcc / clang)
gcc -std=c99 -O3 -Wall -Wextra -Werror -c deploy/mcu_nostd/c99/rom_check.c -o /tmp/rom_check.o
```
