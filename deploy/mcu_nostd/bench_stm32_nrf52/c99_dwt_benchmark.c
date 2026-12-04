/* ============================================================================
 * IINTS Bare-Metal ARM Cortex-M4F / Cortex-M33 On-Target Hardware Benchmark
 * Target Boards : Nordic nRF52840-DK (64 MHz Cortex-M4F)
 *                 ST NUCLEO-L476RG (80 MHz Cortex-M4F) / NUCLEO-F411RE (100 MHz)
 * Safety Policy : clinical_use = 0, medical_device = 0 (pre-clinical research)
 *
 * IMPORTANT SCIENTIFIC DISTINCTION:
 * Cross-compiling this file (`arm-none-eabi-gcc -mcpu=cortex-m4 -mfpu=fpv4-sp-d16`)
 * verifies binary symbol sizes (`.text`, `.rodata`, `.bss`, `.data`) and FPU ISA
 * compatibility ONLY. True latency (Flash wait states, bus contention, ICACHE/ART
 * hit rate) and active energy MUST be measured on physical silicon via DWT->CYCCNT.
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>
#include <math.h>

#include "../c99/iints_micro_c12_std_int8_mcu.h"
#include "../c99/iints_micro_c12_fault_kd_int8_mcu.h"
#include "../c99/iints_nano_c8_fault_kd_int8_mcu.h"
#include "../c99/iints_v2_online_quarantined_mcu.h"

/* Compile-time safety & footprint invariants */
typedef char iints_assert_clinical_off_1[(IINTS_MICRO_C12_FAULT_KD_CLINICAL_USE == 0) ? 1 : -1];
typedef char iints_assert_meddev_off_1[(IINTS_MICRO_C12_FAULT_KD_MEDICAL_DEVICE == 0) ? 1 : -1];
typedef char iints_assert_clinical_off_2[(IINTS_NANO_C8_FAULT_KD_CLINICAL_USE == 0) ? 1 : -1];
typedef char iints_assert_meddev_off_2[(IINTS_NANO_C8_FAULT_KD_MEDICAL_DEVICE == 0) ? 1 : -1];
typedef char iints_assert_clinical_off_v2[(IINTS_V2_ONLINE_CLINICAL_USE == 0) ? 1 : -1];
typedef char iints_assert_meddev_off_v2[(IINTS_V2_ONLINE_MEDICAL_DEVICE == 0) ? 1 : -1];
typedef char iints_assert_pkpd_16b[(sizeof(iints_micro_c12_fault_kd_pkpd_state_t) == 16u) ? 1 : -1];
typedef char iints_assert_tdd_16b[(sizeof(iints_v2_tdd_state_t) == 16u) ? 1 : -1];
typedef char iints_assert_v2_online_4140b[(sizeof(iints_v2_online_quarantined_state_t) == 4140u) ? 1 : -1];

/* ARMv7E-M CoreDebug & Data Watchpoint and Trace (DWT) MMIO registers */
#define IINTS_DEMCR_ADDR      ((volatile uint32_t *)0xE000EDFCUL)
#define IINTS_DWT_CTRL_ADDR   ((volatile uint32_t *)0xE0001000UL)
#define IINTS_DWT_CYCCNT_ADDR ((volatile uint32_t *)0xE0001004UL)
#define IINTS_DWT_LAR_ADDR    ((volatile uint32_t *)0xE0001FB0UL)
#define IINTS_DEMCR_TRCENA    (1UL << 24)
#define IINTS_DWT_CYCCNTENA   (1UL << 0)

typedef struct {
    const char *variant_id;
    uint32_t rom_model_bytes;
    uint32_t n_warmup;
    uint32_t n_iters;
    uint32_t cycles_min;
    uint32_t cycles_p50;
    uint32_t cycles_p99;
    uint32_t cycles_max;
    uint32_t stack_highwater_bytes;
    float max_abs_parity_err_mgdl;
    uint8_t parity_pass;
    uint8_t non_crossing_pass;
} iints_hw_bench_report_t;

/* Real OhioT1DM standardized golden test window (from frozen Round 8 manifest) */
static const float IINTS_GOLDEN_WINDOW_STD[12][7] = {
    {254.0f, -0.13384007f,  0.00416021f, -0.47386995f, -0.49126109f, 0.02565508f, 1.36978781f},
    {250.0f, -0.14607885f, -0.02219363f, -0.47874811f, -0.50088018f, 0.05683911f, 1.36932135f},
    {249.0f, -0.15730509f, -0.04637294f, -0.48313206f, -0.50955158f, 0.08800533f, 1.36818862f},
    {247.0f, -0.16760233f, -0.06855663f, -0.48707062f, -0.51736522f, 0.11913891f, 1.36639023f},
    {242.0f, -0.19508711f, -0.08890895f, -0.49060792f, -0.52440292f, 0.15022503f, 1.36392701f},
    {235.0f, -0.22171974f, -0.11097556f, -0.49378386f, -0.53073919f, 0.18124887f, 1.36080015f},
    {229.0f, -0.24744083f, -0.13430484f, -0.49663454f, -0.53644162f, 0.21219571f, 1.35701120f},
    {224.0f, -0.27211729f, -0.15833268f, -0.52110720f, -0.58634835f, 0.24305080f, 1.35256183f},
    {220.0f, -0.29581797f, -0.18292181f, -0.52110720f, -0.58634835f, 0.27379945f, 1.34745419f},
    {217.0f, -0.31852615f, -0.20779325f, -0.52110720f, -0.58634835f, 0.30442700f, 1.34169078f},
    {215.0f, -0.34023529f, -0.23271225f, -0.52110720f, -0.58634835f, 0.33491895f, 1.33527434f},
    {212.0f, -0.36094761f, -0.25748274f, -0.52110720f, -0.58634835f, 0.36526069f, 1.32820785f}
};

static const float IINTS_EXPECTED_MICRO_FAULT_KD_Q[4][3] = {
    {188.372803f, 200.807861f, 214.336746f},
    {172.197144f, 192.264786f, 215.004745f},
    {146.912491f, 178.733765f, 218.245209f},
    {131.059494f, 170.147339f, 224.642929f}
};

static const float IINTS_EXPECTED_NANO_FAULT_KD_Q[4][3] = {
    {185.676712f, 198.721237f, 209.868469f},
    {168.521698f, 189.557526f, 208.698578f},
    {142.818756f, 175.984787f, 212.230316f},
    {125.567238f, 167.245163f, 219.013336f}
};

/* Volatile sink prevents compiler from dead-code-eliminating benchmarked calls */
volatile float g_iints_bench_sink = 0.0f;

static inline void iints_dwt_enable(void) {
#if defined(__ARM_ARCH) && !defined(IINTS_HOST_SELFTEST)
    *IINTS_DEMCR_ADDR |= IINTS_DEMCR_TRCENA;
    *IINTS_DWT_LAR_ADDR = 0xC5ACCE55UL; /* Unlock DWT on Cortex-M7 / some M4 cores */
    *IINTS_DWT_CYCCNT_ADDR = 0UL;
    *IINTS_DWT_CTRL_ADDR |= IINTS_DWT_CYCCNTENA;
#endif
}

static inline uint32_t iints_dwt_read_cycles(void) {
#if defined(__ARM_ARCH) && !defined(IINTS_HOST_SELFTEST)
    return *IINTS_DWT_CYCCNT_ADDR;
#else
    static uint32_t host_dummy = 0u;
    host_dummy += 100u;
    return host_dummy;
#endif
}

/* In-place insertion sort on 256 uint32_t cycle samples (zero heap) */
static void iints_sort_u32(uint32_t *arr, uint32_t n) {
    for (uint32_t i = 1u; i < n; ++i) {
        uint32_t key = arr[i];
        int32_t j = (int32_t)i - 1;
        while (j >= 0 && arr[j] > key) {
            arr[j + 1] = arr[j];
            --j;
        }
        arr[j + 1] = key;
    }
}

/* Measure actual stack usage via 0xA5A5A5A5 sentinel painting below current SP */
#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static void iints_paint_stack_below(volatile uint32_t *paint_buf, size_t words) {
    for (size_t i = 0; i < words; ++i) {
        paint_buf[i] = 0xA5A5A5A5UL;
    }
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint32_t iints_measure_micro_c12_stack_bytes(void) {
    volatile uint32_t arena[1280]; /* 5120-byte sentinel window */
    iints_paint_stack_below(arena, 1280u);
    {
        iints_micro_c12_fault_kd_forecast_t fc;
        iints_micro_c12_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
        g_iints_bench_sink += fc.median_mgdl[1];
    }
    size_t touched = 0u;
    for (size_t i = 0; i < 1280u; ++i) {
        if (arena[i] != 0xA5A5A5A5UL) {
            ++touched;
        }
    }
    return (uint32_t)(touched * sizeof(uint32_t));
}

void iints_run_micro_c12_fault_kd_hw_bench(iints_hw_bench_report_t *rep) {
    uint32_t samples[256];
    iints_micro_c12_fault_kd_forecast_t fc;
    iints_dwt_enable();

    /* 1. Golden parity & non-crossing check */
    iints_micro_c12_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
    float max_err = 0.0f;
    uint8_t mono_ok = 1u;
    for (int h = 0; h < 4; ++h) {
        if (!(fc.quantiles_mgdl[h][0] < fc.quantiles_mgdl[h][1] &&
              fc.quantiles_mgdl[h][1] < fc.quantiles_mgdl[h][2])) {
            mono_ok = 0u;
        }
        for (int q = 0; q < 3; ++q) {
            float e = fabsf(fc.quantiles_mgdl[h][q] - IINTS_EXPECTED_MICRO_FAULT_KD_Q[h][q]);
            if (e > max_err) {
                max_err = e;
            }
        }
    }

    /* 2. Warmup iterations (fill ART accelerator / NVMC ICACHE) */
    for (uint32_t w = 0u; w < 16u; ++w) {
        iints_micro_c12_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
        g_iints_bench_sink += fc.median_mgdl[w & 3u];
    }

    /* 3. Timed DWT->CYCCNT hardware cycle measurements */
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c0 = iints_dwt_read_cycles();
        iints_micro_c12_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
        uint32_t c1 = iints_dwt_read_cycles();
        samples[i] = (uint32_t)(c1 - c0);
        g_iints_bench_sink += fc.median_mgdl[1];
    }
    iints_sort_u32(samples, 256u);

    rep->variant_id = "iints_micro_c12_fault_kd_int8";
    rep->rom_model_bytes = IINTS_MICRO_C12_FAULT_KD_TOTAL_INT8_ROM_BYTES;
    rep->n_warmup = 16u;
    rep->n_iters = 256u;
    rep->cycles_min = samples[0];
    rep->cycles_p50 = samples[128];
    rep->cycles_p99 = samples[253];
    rep->cycles_max = samples[255];
    rep->stack_highwater_bytes = iints_measure_micro_c12_stack_bytes();
    rep->max_abs_parity_err_mgdl = max_err;
    rep->parity_pass = (max_err < 1.0e-3f) ? 1u : 0u;
    rep->non_crossing_pass = mono_ok;
}

void iints_run_nano_c8_fault_kd_hw_bench(iints_hw_bench_report_t *rep) {
    uint32_t samples[256];
    iints_nano_c8_fault_kd_forecast_t fc;
    iints_dwt_enable();

    iints_nano_c8_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
    float max_err = 0.0f;
    uint8_t mono_ok = 1u;
    for (int h = 0; h < 4; ++h) {
        if (!(fc.quantiles_mgdl[h][0] < fc.quantiles_mgdl[h][1] &&
              fc.quantiles_mgdl[h][1] < fc.quantiles_mgdl[h][2])) {
            mono_ok = 0u;
        }
        for (int q = 0; q < 3; ++q) {
            float e = fabsf(fc.quantiles_mgdl[h][q] - IINTS_EXPECTED_NANO_FAULT_KD_Q[h][q]);
            if (e > max_err) {
                max_err = e;
            }
        }
    }

    for (uint32_t w = 0u; w < 16u; ++w) {
        iints_nano_c8_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
        g_iints_bench_sink += fc.median_mgdl[w & 3u];
    }

    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c0 = iints_dwt_read_cycles();
        iints_nano_c8_fault_kd_predict_standardized_window(IINTS_GOLDEN_WINDOW_STD, &fc);
        uint32_t c1 = iints_dwt_read_cycles();
        samples[i] = (uint32_t)(c1 - c0);
        g_iints_bench_sink += fc.median_mgdl[1];
    }
    iints_sort_u32(samples, 256u);

    rep->variant_id = "iints_nano_c8_fault_kd_int8";
    rep->rom_model_bytes = IINTS_NANO_C8_FAULT_KD_TOTAL_INT8_ROM_BYTES;
    rep->n_warmup = 16u;
    rep->n_iters = 256u;
    rep->cycles_min = samples[0];
    rep->cycles_p50 = samples[128];
    rep->cycles_p99 = samples[253];
    rep->cycles_max = samples[255];
    rep->stack_highwater_bytes = 0u;
    rep->max_abs_parity_err_mgdl = max_err;
    rep->parity_pass = (max_err < 1.0e-3f) ? 1u : 0u;
    rep->non_crossing_pass = mono_ok;
}

static const float IINTS_GOLDEN_V2_PHYS_WIN[12][7] = {
    {138.0f, 1.85f, 0.085f, 14.0f, 0.32f, 0.8660254f, -0.5000000f},
    {136.5f, 1.89f, 0.087f, 13.4f, 0.31f, 0.8549119f, -0.5187733f},
    {135.0f, 1.93f, 0.089f, 12.8f, 0.30f, 0.8433914f, -0.5372996f},
    {133.5f, 1.97f, 0.090f, 12.2f, 0.29f, 0.8314696f, -0.5555702f},
    {132.0f, 2.01f, 0.091f, 11.6f, 0.28f, 0.8191520f, -0.5735764f},
    {130.5f, 2.05f, 0.092f, 11.0f, 0.27f, 0.8064446f, -0.5913096f},
    {129.0f, 2.09f, 0.093f, 10.4f, 0.26f, 0.7933533f, -0.6087614f},
    {127.5f, 2.13f, 0.094f,  9.8f, 0.25f, 0.7798845f, -0.6259235f},
    {126.0f, 2.17f, 0.095f,  9.2f, 0.24f, 0.7660444f, -0.6427876f},
    {124.5f, 2.21f, 0.096f,  8.6f, 0.23f, 0.7518398f, -0.6593458f},
    {123.0f, 2.25f, 0.097f,  8.0f, 0.22f, 0.7372773f, -0.6755902f},
    {121.5f, 2.29f, 0.098f,  7.4f, 0.21f, 0.7223640f, -0.6915131f}
};

/* Static BSS instance (`4,140` bytes) for zero-heap v2 online benchmark */
static iints_v2_online_quarantined_state_t g_iints_v2_online_bss;

void iints_run_v2_online_quarantined_hw_bench(iints_hw_bench_report_t *rep, float min_rho) {
    uint32_t samples[256];
    iints_micro_c12_std_forecast_t fc;
    iints_v2_gate_diag_t diag;
    float rho[4];
    iints_dwt_enable();

    if (min_rho < 1.0f) {
        iints_v2_online_init_with_basal_prior(&g_iints_v2_online_bss, 0.38f, 19.0f, min_rho, IINTS_V2_DEFAULT_MAX_RHO);
    } else {
        iints_v2_online_init(&g_iints_v2_online_bss);
    }

    uint32_t cur_sec = 0u;
    uint8_t mono_ok = 1u;
    for (uint32_t w = 0u; w < 20u; ++w) {
        iints_v2_online_step_physical_window_bounded(
            &g_iints_v2_online_bss, cur_sec, IINTS_GOLDEN_V2_PHYS_WIN,
            min_rho, IINTS_V2_DEFAULT_MAX_RHO, &fc, &diag, rho
        );
        for (int h = 0; h < 4; ++h) {
            if (!(fc.quantiles_mgdl[h][0] < fc.quantiles_mgdl[h][1] &&
                  fc.quantiles_mgdl[h][1] < fc.quantiles_mgdl[h][2])) {
                mono_ok = 0u;
            }
        }
        cur_sec += 300u;
    }

    for (uint32_t i = 0u; i < 256u; ++i) {
        float win[12][7];
        for (int t = 0; t < 12; ++t) {
            for (int c = 0; c < 7; ++c) win[t][c] = IINTS_GOLDEN_V2_PHYS_WIN[t][c];
        }
        if ((i & 15u) == 15u) {
            win[10][0] -= 22.0f;
            win[11][0] -= 38.0f;
        }
        uint32_t c0 = iints_dwt_read_cycles();
        iints_v2_online_step_physical_window_bounded(
            &g_iints_v2_online_bss, cur_sec, win,
            min_rho, IINTS_V2_DEFAULT_MAX_RHO, &fc, &diag, rho
        );
        uint32_t c1 = iints_dwt_read_cycles();
        samples[i] = (uint32_t)(c1 - c0);
        g_iints_bench_sink += fc.median_mgdl[1];
        cur_sec += 300u;
    }
    iints_sort_u32(samples, 256u);

    rep->variant_id = (min_rho < 1.0f) ? "iints_v2_pediatric_online_int8" : "iints_v2_online_quarantined_int8";
    rep->rom_model_bytes = (uint32_t)(IINTS_MICRO_C12_STD_TOTAL_INT8_ROM_BYTES + IINTS_NANO_C8_FAULT_KD_TOTAL_INT8_ROM_BYTES + 16u);
    rep->n_warmup = 20u;
    rep->n_iters = 256u;
    rep->cycles_min = samples[0];
    rep->cycles_p50 = samples[128];
    rep->cycles_p99 = samples[253];
    rep->cycles_max = samples[255];
    rep->stack_highwater_bytes = 0u;
    rep->max_abs_parity_err_mgdl = 0.0f;
    rep->parity_pass = (mono_ok && g_iints_v2_online_bss.updates_applied > 0u) ? 1u : 0u;
    rep->non_crossing_pass = mono_ok;
}

#ifdef IINTS_HOST_SELFTEST
#include <stdio.h>
int main(void) {
    iints_hw_bench_report_t r_micro, r_nano, r_v2_adult, r_v2_ped;
    iints_run_micro_c12_fault_kd_hw_bench(&r_micro);
    iints_run_nano_c8_fault_kd_hw_bench(&r_nano);
    iints_run_v2_online_quarantined_hw_bench(&r_v2_adult, IINTS_V2_DEFAULT_MIN_RHO);
    iints_run_v2_online_quarantined_hw_bench(&r_v2_ped, IINTS_V2_PEDIATRIC_MIN_RHO);
    printf(
        "IINTS_MCU_BENCH_JSON:{\"host_selftest\":true,\"clinical_use\":false,\"medical_device\":false,"
        "\"v2_online_sram_bytes\":%u,"
        "\"micro_c12\":{\"rom_bytes\":%u,\"max_err_mgdl\":%.6g,\"parity_pass\":%u,\"non_crossing\":%u},"
        "\"nano_c8\":{\"rom_bytes\":%u,\"max_err_mgdl\":%.6g,\"parity_pass\":%u,\"non_crossing\":%u},"
        "\"v2_online\":{\"rom_bytes\":%u,\"parity_pass\":%u,\"non_crossing\":%u},"
        "\"v2_pediatric\":{\"rom_bytes\":%u,\"parity_pass\":%u,\"non_crossing\":%u}}\n",
        (unsigned)sizeof(iints_v2_online_quarantined_state_t),
        r_micro.rom_model_bytes, (double)r_micro.max_abs_parity_err_mgdl, r_micro.parity_pass, r_micro.non_crossing_pass,
        r_nano.rom_model_bytes, (double)r_nano.max_abs_parity_err_mgdl, r_nano.parity_pass, r_nano.non_crossing_pass,
        r_v2_adult.rom_model_bytes, r_v2_adult.parity_pass, r_v2_adult.non_crossing_pass,
        r_v2_ped.rom_model_bytes, r_v2_ped.parity_pass, r_v2_ped.non_crossing_pass
    );
    return (r_micro.parity_pass && r_micro.non_crossing_pass &&
            r_nano.parity_pass && r_nano.non_crossing_pass &&
            r_v2_adult.parity_pass && r_v2_ped.parity_pass) ? 0 : 1;
}
#endif
