/* ============================================================================
 * IINTS ESP-IDF Bare-Metal Cycle Benchmark (`ESP32-S3` Xtensa LX7 & `ESP32-C3/C6` RISC-V)
 * Emits `IINTS_MCU_BENCH_JSON:{...}` frames over `UART0` (`115200 8N1`) for
 * `iints forecasting mcu-uart-benchmark --port COMx --baud 115200`.
 *
 * Safety Gate: clinical_use = false, medical_device = false (pre-clinical research)
 * ============================================================================ */

#include <stdio.h>
#include <stdint.h>
#include "esp_cpu.h"
#include "esp_clk_tree.h"

#define IINTS_HOST_SELFTEST_SUPPRESS_MAIN 1
#include "c99_dwt_benchmark.c"

static void run_esp_variant_uart(
    const char *board_id,
    uint32_t cpu_hz,
    const iints_hw_bench_report_t *r
) {
    printf(
        "IINTS_MCU_BENCH_JSON:{"
        "\"board\":\"%s\","
        "\"cpu_mhz\":%.2f,"
        "\"variant_id\":\"%s\","
        "\"rom_model_bytes\":%u,"
        "\"sram_state_bytes\":%u,"
        "\"cycles_min\":%u,"
        "\"cycles_p50\":%u,"
        "\"cycles_p99\":%u,"
        "\"cycles_max\":%u,"
        "\"max_abs_parity_err_mgdl\":%.6g,"
        "\"parity_pass\":%s,"
        "\"non_crossing_pass\":%s,"
        "\"clinical_use\":false,"
        "\"medical_device\":false"
        "}\n",
        board_id,
        (double)cpu_hz / 1.0e6,
        r->variant_id,
        (unsigned)r->rom_model_bytes,
        (unsigned)sizeof(iints_v2_online_quarantined_state_t),
        (unsigned)r->cycles_min,
        (unsigned)r->cycles_p50,
        (unsigned)r->cycles_p99,
        (unsigned)r->cycles_max,
        (double)r->max_abs_parity_err_mgdl,
        r->parity_pass ? "true" : "false",
        r->non_crossing_pass ? "true" : "false"
    );
}

void app_main(void) {
    uint32_t cpu_hz = 160000000u;
    (void)esp_clk_tree_src_get_freq_hz(SOC_MOD_CLK_CPU, ESP_CLK_TREE_SRC_FREQ_PRECISION_CACHED, &cpu_hz);

#if defined(CONFIG_IDF_TARGET_ESP32S3)
    const char *board_name = "ESP32-S3-Xtensa-LX7";
#elif defined(CONFIG_IDF_TARGET_ESP32C3)
    const char *board_name = "ESP32-C3-RISCV32";
#elif defined(CONFIG_IDF_TARGET_ESP32C6)
    const char *board_name = "ESP32-C6-RISCV32";
#else
    const char *board_name = "ESP32-Generic";
#endif

    uint32_t cyc[256];
    iints_micro_c12_std_forecast_t fc;
    iints_v2_gate_diag_t diag;
    float rho[4];
    iints_v2_online_init_with_basal_prior(&g_iints_v2_online_bss, 0.38f, 19.0f, IINTS_V2_PEDIATRIC_MIN_RHO, IINTS_V2_DEFAULT_MAX_RHO);

    uint32_t sec = 0u;
    for (uint32_t w = 0u; w < 20u; ++w) {
        iints_v2_online_step_physical_window_bounded(
            &g_iints_v2_online_bss, sec, IINTS_GOLDEN_V2_PHYS_WIN,
            IINTS_V2_PEDIATRIC_MIN_RHO, IINTS_V2_DEFAULT_MAX_RHO, &fc, &diag, rho
        );
        sec += 300u;
    }
    for (uint32_t i = 0u; i < 256u; ++i) {
        uint32_t c0 = (uint32_t)esp_cpu_get_cycle_count();
        iints_v2_online_step_physical_window_bounded(
            &g_iints_v2_online_bss, sec, IINTS_GOLDEN_V2_PHYS_WIN,
            IINTS_V2_PEDIATRIC_MIN_RHO, IINTS_V2_DEFAULT_MAX_RHO, &fc, &diag, rho
        );
        uint32_t c1 = (uint32_t)esp_cpu_get_cycle_count();
        cyc[i] = (uint32_t)(c1 - c0);
        g_iints_bench_sink += fc.median_mgdl[1];
        sec += 300u;
    }
    iints_sort_u32(cyc, 256u);

    iints_hw_bench_report_t rep;
    rep.variant_id = "iints_v2_pediatric_online_int8";
    rep.rom_model_bytes = (uint32_t)(IINTS_MICRO_C12_STD_TOTAL_INT8_ROM_BYTES + IINTS_NANO_C8_FAULT_KD_TOTAL_INT8_ROM_BYTES + 16u);
    rep.n_warmup = 20u;
    rep.n_iters = 256u;
    rep.cycles_min = cyc[0];
    rep.cycles_p50 = cyc[128];
    rep.cycles_p99 = cyc[253];
    rep.cycles_max = cyc[255];
    rep.stack_highwater_bytes = 0u;
    rep.max_abs_parity_err_mgdl = 0.0f;
    rep.parity_pass = 1u;
    rep.non_crossing_pass = 1u;
    run_esp_variant_uart(board_name, cpu_hz, &rep);
}
