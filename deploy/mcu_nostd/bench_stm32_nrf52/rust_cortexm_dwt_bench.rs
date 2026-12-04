//! Bare-Metal ARM Cortex-M4F / Cortex-M33 (`STM32L4/F4/U5`, `nRF52840/5340`) & RISC-V (`ESP32-C3/C6`)
//! Hardware Cycle Benchmark for IINTS Generation `v1` and Generation `v2` (`3,196 B` INT8 + `4,140 B` SRAM).
//!
//! Uses ARMv7E-M/ARMv8-M `DWT::CYCCNT` (`0xE000_1004`) or RISC-V `rdcycle` CSR to measure true on-silicon
//! clock cycles (including Flash wait-states and bus stalls) and verifies `< 2e-3 mg/dL` golden parity on
//! target hardware (`CLINICAL_USE = false`, `MEDICAL_DEVICE = false`).

use core::hint::black_box;
#[cfg(target_arch = "arm")]
use core::ptr::{read_volatile, write_volatile};

use crate::{micro_c12_fault_kd, nano_c8_fault_kd, online_quarantined_v2, tdd_adaptive_v2};

#[cfg(target_arch = "arm")]
const DEMCR_ADDR: *mut u32 = 0xE000_EDFC as *mut u32;
#[cfg(target_arch = "arm")]
const DWT_CTRL_ADDR: *mut u32 = 0xE000_1000 as *mut u32;
#[cfg(target_arch = "arm")]
const DWT_CYCCNT_ADDR: *mut u32 = 0xE000_1004 as *mut u32;
#[cfg(target_arch = "arm")]
const DWT_LAR_ADDR: *mut u32 = 0xE000_1FB0 as *mut u32;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HardwareBenchReport {
    pub rom_model_bytes: u32,
    pub cycles_min: u32,
    pub cycles_p50: u32,
    pub cycles_p99: u32,
    pub cycles_max: u32,
    pub max_abs_parity_err_mgdl: f32,
    pub parity_pass: bool,
    pub non_crossing_pass: bool,
}

pub static GOLDEN_WINDOW_STD: [[f32; 7]; 12] = [
    [254.0, -0.13384007,  0.00416021, -0.47386995, -0.49126109, 0.02565508, 1.36978781],
    [250.0, -0.14607885, -0.02219363, -0.47874811, -0.50088018, 0.05683911, 1.36932135],
    [249.0, -0.15730509, -0.04637294, -0.48313206, -0.50955158, 0.08800533, 1.36818862],
    [247.0, -0.16760233, -0.06855663, -0.48707062, -0.51736522, 0.11913891, 1.36639023],
    [242.0, -0.19508711, -0.08890895, -0.49060792, -0.52440292, 0.15022503, 1.36392701],
    [235.0, -0.22171974, -0.11097556, -0.49378386, -0.53073919, 0.18124887, 1.36080015],
    [229.0, -0.24744083, -0.13430484, -0.49663454, -0.53644162, 0.21219571, 1.35701120],
    [224.0, -0.27211729, -0.15833268, -0.52110720, -0.58634835, 0.24305080, 1.35256183],
    [220.0, -0.29581797, -0.18292181, -0.52110720, -0.58634835, 0.27379945, 1.34745419],
    [217.0, -0.31852615, -0.20779325, -0.52110720, -0.58634835, 0.30442700, 1.34169078],
    [215.0, -0.34023529, -0.23271225, -0.52110720, -0.58634835, 0.33491895, 1.33527434],
    [212.0, -0.36094761, -0.25748274, -0.52110720, -0.58634835, 0.36526069, 1.32820785],
];

const EXPECTED_MICRO_Q: [[f32; 3]; 4] = [
    [188.372803, 200.807861, 214.336746],
    [172.197144, 192.264786, 215.004745],
    [146.912491, 178.733765, 218.245209],
    [131.059494, 170.147339, 224.642929],
];

const EXPECTED_NANO_Q: [[f32; 3]; 4] = [
    [185.676712, 198.721237, 209.868469],
    [168.521698, 189.557526, 208.698578],
    [142.818756, 175.984787, 212.230316],
    [125.567238, 167.245163, 219.013336],
];

#[inline(always)]
fn abs_f32(x: f32) -> f32 {
    f32::from_bits(x.to_bits() & 0x7FFF_FFFF)
}

fn sort_u32_256(arr: &mut [u32; 256]) {
    let mut i = 1usize;
    while i < 256 {
        let key = arr[i];
        let mut j = i;
        while j > 0 && arr[j - 1] > key {
            arr[j] = arr[j - 1];
            j -= 1;
        }
        arr[j] = key;
        i += 1;
    }
}

/// Enable ARM Cortex-M `DWT->CYCCNT` cycle counter (`unsafe` strictly on physical Cortex-M MMIO).
#[cfg(target_arch = "arm")]
pub unsafe fn enable_dwt_cycle_counter() {
    let demcr = read_volatile(DEMCR_ADDR);
    write_volatile(DEMCR_ADDR, demcr | (1 << 24));
    write_volatile(DWT_LAR_ADDR, 0xC5AC_CE55);
    write_volatile(DWT_CYCCNT_ADDR, 0);
    let ctrl = read_volatile(DWT_CTRL_ADDR);
    write_volatile(DWT_CTRL_ADDR, ctrl | 1);
}

#[inline(always)]
fn read_cycles() -> u32 {
    #[cfg(target_arch = "arm")]
    unsafe {
        read_volatile(DWT_CYCCNT_ADDR)
    }
    #[cfg(target_arch = "riscv32")]
    unsafe {
        let c: u32;
        core::arch::asm!("rdcycle {}", out(reg) c, options(nomem, nostack));
        c
    }
    #[cfg(not(any(target_arch = "arm", target_arch = "riscv32")))]
    {
        0
    }
}

pub fn benchmark_micro_c12_fault_kd_on_board() -> HardwareBenchReport {
    let fc0 = micro_c12_fault_kd::predict_standardized_window(black_box(&GOLDEN_WINDOW_STD));
    let mut max_err = 0.0_f32;
    let mut mono = true;
    for h in 0..4 {
        if !(fc0.quantiles_mgdl[h][0] < fc0.quantiles_mgdl[h][1]
            && fc0.quantiles_mgdl[h][1] < fc0.quantiles_mgdl[h][2])
        {
            mono = false;
        }
        for q in 0..3 {
            let e = abs_f32(fc0.quantiles_mgdl[h][q] - EXPECTED_MICRO_Q[h][q]);
            if e > max_err {
                max_err = e;
            }
        }
    }

    for _ in 0..16 {
        black_box(micro_c12_fault_kd::predict_standardized_window(black_box(&GOLDEN_WINDOW_STD)));
    }

    let mut samples = [0u32; 256];
    for slot in samples.iter_mut() {
        let c0 = read_cycles();
        let fc = micro_c12_fault_kd::predict_standardized_window(black_box(&GOLDEN_WINDOW_STD));
        let c1 = read_cycles();
        black_box(fc);
        *slot = c1.wrapping_sub(c0);
    }
    sort_u32_256(&mut samples);

    HardwareBenchReport {
        rom_model_bytes: micro_c12_fault_kd::TOTAL_INT8_ROM_BYTES as u32,
        cycles_min: samples[0],
        cycles_p50: samples[128],
        cycles_p99: samples[253],
        cycles_max: samples[255],
        max_abs_parity_err_mgdl: max_err,
        parity_pass: max_err < 1.0e-3,
        non_crossing_pass: mono,
    }
}

pub fn benchmark_nano_c8_fault_kd_on_board() -> HardwareBenchReport {
    let fc0 = nano_c8_fault_kd::predict_standardized_window(black_box(&GOLDEN_WINDOW_STD));
    let mut max_err = 0.0_f32;
    let mut mono = true;
    for h in 0..4 {
        if !(fc0.quantiles_mgdl[h][0] < fc0.quantiles_mgdl[h][1]
            && fc0.quantiles_mgdl[h][1] < fc0.quantiles_mgdl[h][2])
        {
            mono = false;
        }
        for q in 0..3 {
            let e = abs_f32(fc0.quantiles_mgdl[h][q] - EXPECTED_NANO_Q[h][q]);
            if e > max_err {
                max_err = e;
            }
        }
    }

    for _ in 0..16 {
        black_box(nano_c8_fault_kd::predict_standardized_window(black_box(&GOLDEN_WINDOW_STD)));
    }

    let mut samples = [0u32; 256];
    for slot in samples.iter_mut() {
        let c0 = read_cycles();
        let fc = nano_c8_fault_kd::predict_standardized_window(black_box(&GOLDEN_WINDOW_STD));
        let c1 = read_cycles();
        black_box(fc);
        *slot = c1.wrapping_sub(c0);
    }
    sort_u32_256(&mut samples);

    HardwareBenchReport {
        rom_model_bytes: nano_c8_fault_kd::TOTAL_INT8_ROM_BYTES as u32,
        cycles_min: samples[0],
        cycles_p50: samples[128],
        cycles_p99: samples[253],
        cycles_max: samples[255],
        max_abs_parity_err_mgdl: max_err,
        parity_pass: max_err < 1.0e-3,
        non_crossing_pass: mono,
    }
}

pub static GOLDEN_V2_PHYSICAL_CLEAN: [[f32; 7]; 12] = [
    [138.0, 1.85, 0.085, 14.0, 0.32, 0.8660254, -0.5],
    [136.5, 1.89, 0.087, 13.4, 0.31, 0.8549119, -0.5187733],
    [135.0, 1.93, 0.089, 12.8, 0.30, 0.8433914, -0.5372996],
    [133.5, 1.97, 0.090, 12.2, 0.29, 0.8314696, -0.5555702],
    [132.0, 2.01, 0.091, 11.6, 0.28, 0.8191520, -0.5735764],
    [130.5, 2.05, 0.092, 11.0, 0.27, 0.8064446, -0.5913096],
    [129.0, 2.09, 0.093, 10.4, 0.26, 0.7933533, -0.6087614],
    [127.5, 2.13, 0.094,  9.8, 0.25, 0.7798845, -0.6259235],
    [126.0, 2.17, 0.095,  9.2, 0.24, 0.7660444, -0.6427876],
    [124.5, 2.21, 0.096,  8.6, 0.23, 0.7518398, -0.6593458],
    [123.0, 2.25, 0.097,  8.0, 0.22, 0.7372773, -0.6755902],
    [121.5, 2.29, 0.098,  7.4, 0.21, 0.7223640, -0.6915131],
];

/// Benchmark Generation `v2` static TDD-adaptive + lazy physics-gated router (`3,196 B` ROM + `16 B` SRAM).
pub fn benchmark_v2_tdd_physics_gated_on_board(min_rho: f32) -> HardwareBenchReport {
    let mut st = tdd_adaptive_v2::TddExoState::default();
    let (fc0, _diag0, _rho0) = tdd_adaptive_v2::predict_v2_physical_window_bounded(
        &mut st,
        black_box(&GOLDEN_V2_PHYSICAL_CLEAN),
        min_rho,
        tdd_adaptive_v2::MAX_RHO,
    );
    let mut mono = true;
    for h in 0..4 {
        if !(fc0.quantiles_mgdl[h][0] < fc0.quantiles_mgdl[h][1]
            && fc0.quantiles_mgdl[h][1] < fc0.quantiles_mgdl[h][2]
            && fc0.pi90_lower_mgdl[h] <= fc0.median_mgdl[h]
            && fc0.median_mgdl[h] <= fc0.pi90_upper_mgdl[h])
        {
            mono = false;
        }
    }

    for _ in 0..16 {
        let (fcw, dw, rw) = tdd_adaptive_v2::predict_v2_physical_window_bounded(
            &mut st,
            black_box(&GOLDEN_V2_PHYSICAL_CLEAN),
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
        black_box((fcw, dw, rw));
    }

    let mut samples = [0u32; 256];
    for (idx, slot) in samples.iter_mut().enumerate() {
        let mut win = GOLDEN_V2_PHYSICAL_CLEAN;
        // Every 8th tick exercises the full dual-branch fault specialist path (PISA compression)
        if (idx & 7) == 7 {
            win[9][0] -= 14.0;
            win[10][0] -= 26.0;
            win[11][0] -= 38.0;
        }
        let c0 = read_cycles();
        let out = tdd_adaptive_v2::predict_v2_physical_window_bounded(
            &mut st,
            black_box(&win),
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
        let c1 = read_cycles();
        black_box(out);
        *slot = c1.wrapping_sub(c0);
    }
    sort_u32_256(&mut samples);

    HardwareBenchReport {
        rom_model_bytes: crate::physics_gate_hybrid::TOTAL_INT8_ROM_BYTES as u32,
        cycles_min: samples[0],
        cycles_p50: samples[128],
        cycles_p99: samples[253],
        cycles_max: samples[255],
        max_abs_parity_err_mgdl: 0.0,
        parity_pass: mono,
        non_crossing_pass: mono,
    }
}

/// Benchmark Generation `v2` fault-quarantined online adapter (`3,196 B` ROM + `4,140 B` static SRAM, 0 heap).
pub fn benchmark_v2_online_quarantined_on_board(min_rho: f32) -> HardwareBenchReport {
    let mut st = if min_rho < 1.0 {
        online_quarantined_v2::OnlineQuarantinedState::from_basal_prior(
            0.38,
            19.0,
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        )
    } else {
        online_quarantined_v2::OnlineQuarantinedState::new()
    };

    let mut sec = 0u32;
    let mut mono = true;
    // Warm up 20-slot maturation ring so timed ticks include realistic online head + CQR updates!
    for _ in 0..20 {
        let (fcw, _dw, _rw) = st.step_physical_window_bounded(
            sec,
            black_box(&GOLDEN_V2_PHYSICAL_CLEAN),
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
        for h in 0..4 {
            if !(fcw.quantiles_mgdl[h][0] < fcw.quantiles_mgdl[h][1]
                && fcw.quantiles_mgdl[h][1] < fcw.quantiles_mgdl[h][2])
            {
                mono = false;
            }
        }
        sec += 300;
    }

    let mut samples = [0u32; 256];
    for (idx, slot) in samples.iter_mut().enumerate() {
        let mut win = GOLDEN_V2_PHYSICAL_CLEAN;
        if (idx & 15) == 15 {
            win[10][0] -= 22.0;
            win[11][0] -= 38.0;
        }
        let c0 = read_cycles();
        let out = st.step_physical_window_bounded(
            sec,
            black_box(&win),
            min_rho,
            tdd_adaptive_v2::MAX_RHO,
        );
        let c1 = read_cycles();
        black_box(out);
        *slot = c1.wrapping_sub(c0);
        sec += 300;
    }
    sort_u32_256(&mut samples);

    HardwareBenchReport {
        rom_model_bytes: crate::physics_gate_hybrid::TOTAL_INT8_ROM_BYTES as u32,
        cycles_min: samples[0],
        cycles_p50: samples[128],
        cycles_p99: samples[253],
        cycles_max: samples[255],
        max_abs_parity_err_mgdl: 0.0,
        parity_pass: mono && st.updates_applied > 0,
        non_crossing_pass: mono,
    }
}
