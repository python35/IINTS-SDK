use iints_mcu_glucose_int8::{micro_c12_fault_kd, nano_c8_fault_kd};

#[test]
fn verify_safety_flags_and_rom_footprints() {
    assert!(!micro_c12_fault_kd::CLINICAL_USE);
    assert!(!micro_c12_fault_kd::MEDICAL_DEVICE);
    assert_eq!(micro_c12_fault_kd::N_PARAMETERS, 1484);
    assert_eq!(micro_c12_fault_kd::TOTAL_INT8_ROM_BYTES, 1964);

    assert!(!nano_c8_fault_kd::CLINICAL_USE);
    assert!(!nano_c8_fault_kd::MEDICAL_DEVICE);
    assert_eq!(nano_c8_fault_kd::N_PARAMETERS, 868);
    assert_eq!(nano_c8_fault_kd::TOTAL_INT8_ROM_BYTES, 1216);
}

#[test]
fn verify_real_ohiot1dm_golden_parity_and_noncrossing() {
    let wm: [[f32; 7]; 12] = [[2.54000000e+02_f32, -1.33840069e-01_f32, 4.16020723e-03_f32, -4.73869950e-01_f32, -4.91261095e-01_f32, 2.56550796e-02_f32, 1.36978781e+00_f32], [2.50000000e+02_f32, -1.46078855e-01_f32, -2.21936349e-02_f32, -4.78748113e-01_f32, -5.00880182e-01_f32, 5.68391122e-02_f32, 1.36932135e+00_f32], [2.49000000e+02_f32, -1.57305092e-01_f32, -4.63729389e-02_f32, -4.83132064e-01_f32, -5.09551585e-01_f32, 8.80053341e-02_f32, 1.36818862e+00_f32], [2.47000000e+02_f32, -1.67602330e-01_f32, -6.85566291e-02_f32, -4.87070620e-01_f32, -5.17365217e-01_f32, 1.19138911e-01_f32, 1.36639023e+00_f32], [2.42000000e+02_f32, -1.95087105e-01_f32, -8.89089480e-02_f32, -4.90607917e-01_f32, -5.24402916e-01_f32, 1.50225028e-01_f32, 1.36392701e+00_f32], [2.35000000e+02_f32, -2.21719742e-01_f32, -1.10975564e-01_f32, -4.93783861e-01_f32, -5.30739188e-01_f32, 1.81248873e-01_f32, 1.36080015e+00_f32], [2.29000000e+02_f32, -2.47440830e-01_f32, -1.34304836e-01_f32, -4.96634543e-01_f32, -5.36441624e-01_f32, 2.12195709e-01_f32, 1.35701120e+00_f32], [2.24000000e+02_f32, -2.72117287e-01_f32, -1.58332676e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 2.43050799e-01_f32, 1.35256183e+00_f32], [2.20000000e+02_f32, -2.95817971e-01_f32, -1.82921812e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 2.73799449e-01_f32, 1.34745419e+00_f32], [2.17000000e+02_f32, -3.18526149e-01_f32, -2.07793251e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 3.04426998e-01_f32, 1.34169078e+00_f32], [2.15000000e+02_f32, -3.40235293e-01_f32, -2.32712254e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 3.34918946e-01_f32, 1.33527434e+00_f32], [2.12000000e+02_f32, -3.60947609e-01_f32, -2.57482737e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 3.65260690e-01_f32, 1.32820785e+00_f32]];
    let qm_exp: [[f32; 3]; 4] = [[1.88372803e+02_f32, 2.00807861e+02_f32, 2.14336746e+02_f32], [1.72197144e+02_f32, 1.92264786e+02_f32, 2.15004745e+02_f32], [1.46912491e+02_f32, 1.78733765e+02_f32, 2.18245209e+02_f32], [1.31059494e+02_f32, 1.70147339e+02_f32, 2.24642929e+02_f32]];
    let hm_exp: [f32; 4] = [9.64374924e-24_f32, 6.21801921e-22_f32, 1.78526842e-11_f32, 3.91950843e-08_f32];
    let out_m = micro_c12_fault_kd::predict_standardized_window(&wm);
    for h in 0..4 {
        assert!(out_m.quantiles_mgdl[h][0] < out_m.quantiles_mgdl[h][1]);
        assert!(out_m.quantiles_mgdl[h][1] < out_m.quantiles_mgdl[h][2]);
        assert!(out_m.pi90_lower_mgdl[h] <= out_m.median_mgdl[h]);
        assert!(out_m.median_mgdl[h] <= out_m.pi90_upper_mgdl[h]);
        for q in 0..3 {
            assert!((out_m.quantiles_mgdl[h][q] - qm_exp[h][q]).abs() < 5.0e-4);
        }
        assert!((out_m.hypo_prob[h] - hm_exp[h]).abs() < 1.0e-5);
    }

    let wn: [[f32; 7]; 12] = [[2.54000000e+02_f32, -1.33840069e-01_f32, 4.16020723e-03_f32, -4.73869950e-01_f32, -4.91261095e-01_f32, 2.56550796e-02_f32, 1.36978781e+00_f32], [2.50000000e+02_f32, -1.46078855e-01_f32, -2.21936349e-02_f32, -4.78748113e-01_f32, -5.00880182e-01_f32, 5.68391122e-02_f32, 1.36932135e+00_f32], [2.49000000e+02_f32, -1.57305092e-01_f32, -4.63729389e-02_f32, -4.83132064e-01_f32, -5.09551585e-01_f32, 8.80053341e-02_f32, 1.36818862e+00_f32], [2.47000000e+02_f32, -1.67602330e-01_f32, -6.85566291e-02_f32, -4.87070620e-01_f32, -5.17365217e-01_f32, 1.19138911e-01_f32, 1.36639023e+00_f32], [2.42000000e+02_f32, -1.95087105e-01_f32, -8.89089480e-02_f32, -4.90607917e-01_f32, -5.24402916e-01_f32, 1.50225028e-01_f32, 1.36392701e+00_f32], [2.35000000e+02_f32, -2.21719742e-01_f32, -1.10975564e-01_f32, -4.93783861e-01_f32, -5.30739188e-01_f32, 1.81248873e-01_f32, 1.36080015e+00_f32], [2.29000000e+02_f32, -2.47440830e-01_f32, -1.34304836e-01_f32, -4.96634543e-01_f32, -5.36441624e-01_f32, 2.12195709e-01_f32, 1.35701120e+00_f32], [2.24000000e+02_f32, -2.72117287e-01_f32, -1.58332676e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 2.43050799e-01_f32, 1.35256183e+00_f32], [2.20000000e+02_f32, -2.95817971e-01_f32, -1.82921812e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 2.73799449e-01_f32, 1.34745419e+00_f32], [2.17000000e+02_f32, -3.18526149e-01_f32, -2.07793251e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 3.04426998e-01_f32, 1.34169078e+00_f32], [2.15000000e+02_f32, -3.40235293e-01_f32, -2.32712254e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 3.34918946e-01_f32, 1.33527434e+00_f32], [2.12000000e+02_f32, -3.60947609e-01_f32, -2.57482737e-01_f32, -5.21107197e-01_f32, -5.86348355e-01_f32, 3.65260690e-01_f32, 1.32820785e+00_f32]];
    let qn_exp: [[f32; 3]; 4] = [[1.85676712e+02_f32, 1.98721237e+02_f32, 2.09868469e+02_f32], [1.68521698e+02_f32, 1.89557526e+02_f32, 2.08698578e+02_f32], [1.42818756e+02_f32, 1.75984787e+02_f32, 2.12230316e+02_f32], [1.25567238e+02_f32, 1.67245163e+02_f32, 2.19013336e+02_f32]];
    let hn_exp: [f32; 4] = [9.64374924e-24_f32, 2.47026291e-20_f32, 1.30980601e-10_f32, 3.07431698e-07_f32];
    let out_n = nano_c8_fault_kd::predict_standardized_window(&wn);
    for h in 0..4 {
        assert!(out_n.quantiles_mgdl[h][0] < out_n.quantiles_mgdl[h][1]);
        assert!(out_n.quantiles_mgdl[h][1] < out_n.quantiles_mgdl[h][2]);
        for q in 0..3 {
            assert!((out_n.quantiles_mgdl[h][q] - qn_exp[h][q]).abs() < 5.0e-4);
        }
        assert!((out_n.hypo_prob[h] - hn_exp[h]).abs() < 1.0e-5);
    }
}

#[test]
fn verify_pkpd_16byte_state_and_nan_dropout_sanitizer() {
    assert_eq!(core::mem::size_of::<micro_c12_fault_kd::PkpdState>(), 16);
    let mut st = micro_c12_fault_kd::PkpdState::default();
    let exo_t0 = micro_c12_fault_kd::pkpd_step(&mut st, 0.85, 2.0, 45.0, 480);
    let exo_t1 = micro_c12_fault_kd::pkpd_step(&mut st, 0.85, 0.0, 0.0, 485);
    assert!((exo_t0[0] - 2.0).abs() < 1.0e-5);
    assert!(exo_t1[1] > 0.0 && exo_t1[3] > 0.0);

    let raw = [132.0, 130.0, 128.0, f32::NAN, f32::NAN, f32::NAN, 125.0, 122.0, 195.0, 120.0, 118.0, 116.0];
    let (clean, n_imp) = micro_c12_fault_kd::sanitize_cgm_window(&raw, 40.0);
    assert_eq!(n_imp, 3);
    assert_eq!(clean[3], 128.0);
    assert!(clean[8] <= clean[7] + 40.01);
}

#[test]
fn verify_physics_gate_lazy_clean_and_fault_routing() {
    use iints_mcu_glucose_int8::{micro_c12_std, physics_gate_hybrid};

    assert!(!physics_gate_hybrid::CLINICAL_USE);
    assert!(!physics_gate_hybrid::MEDICAL_DEVICE);
    assert_eq!(physics_gate_hybrid::TOTAL_INT8_ROM_BYTES, 3196);

    let mut clean_phys = [[0.0_f32; 7]; 12];
    for t in 0..12 {
        clean_phys[t][0] = 120.0 + (t as f32) * 1.5;
        clean_phys[t][1] = 0.85;
        clean_phys[t][2] = 0.04;
    }
    let (fc_g_clean, diag_clean) = physics_gate_hybrid::predict_physical_window(&clean_phys);
    let fc_ref_std = micro_c12_std::predict_physical_window(&clean_phys);
    assert!(!diag_clean.fault_branch_executed);
    assert_eq!(diag_clean.gate, 0.0);
    assert_eq!(fc_g_clean.median_mgdl, fc_ref_std.median_mgdl);

    // Inject -38 mg/dL nocturnal PISA dip over final 4 steps
    let mut pisa_phys = clean_phys;
    pisa_phys[8][0] -= 10.6;
    pisa_phys[9][0] -= 25.8;
    pisa_phys[10][0] -= 35.7;
    pisa_phys[11][0] -= 38.0;
    let (fc_g_pisa, diag_pisa) = physics_gate_hybrid::predict_physical_window(&pisa_phys);
    assert!(diag_pisa.fault_branch_executed);
    assert!(diag_pisa.gate > 0.85);
    for h in 0..4 {
        assert!(fc_g_pisa.quantiles_mgdl[h][0] < fc_g_pisa.quantiles_mgdl[h][1]);
        assert!(fc_g_pisa.quantiles_mgdl[h][1] < fc_g_pisa.quantiles_mgdl[h][2]);
    }
}

#[test]
fn verify_stm32_nrf52_dwt_bench_harness_parity() {
    use iints_mcu_glucose_int8::bench_stm32_nrf52::{
        benchmark_micro_c12_fault_kd_on_board, benchmark_nano_c8_fault_kd_on_board,
    };

    let rep_m = benchmark_micro_c12_fault_kd_on_board();
    assert_eq!(rep_m.rom_model_bytes, 1964);
    assert!(rep_m.parity_pass);
    assert!(rep_m.non_crossing_pass);
    assert!(rep_m.max_abs_parity_err_mgdl < 5.0e-4);

    let rep_n = benchmark_nano_c8_fault_kd_on_board();
    assert_eq!(rep_n.rom_model_bytes, 1216);
    assert!(rep_n.parity_pass);
    assert!(rep_n.non_crossing_pass);
    assert!(rep_n.max_abs_parity_err_mgdl < 5.0e-4);
}

#[test]
fn verify_v2_tdd_adaptive_16byte_state_and_high_dose_safety() {
    use iints_mcu_glucose_int8::tdd_adaptive_v2::{
        CLINICAL_USE, MEDICAL_DEVICE, TDD_STATE_SRAM_BYTES, TddExoState,
        predict_v2_physical_window, standardize_window_tdd_adaptive,
    };

    assert!(!CLINICAL_USE);
    assert!(!MEDICAL_DEVICE);
    assert_eq!(core::mem::size_of::<TddExoState>(), TDD_STATE_SRAM_BYTES);
    assert_eq!(TDD_STATE_SRAM_BYTES, 16);

    let mut st = TddExoState::default();
    let mut high_tdd_win = [[0.0_f32; 7]; 12];
    for t in 0..12 {
        high_tdd_win[t][0] = 155.0 - (t as f32) * 1.2;
        high_tdd_win[t][1] = 42.0; // Extreme >140 U/day patient IOB (`>10 sigma` in v1!)
        high_tdd_win[t][2] = 1.6;
        high_tdd_win[t][3] = 95.0;
        high_tdd_win[t][4] = 4.2;
    }

    let (std0, rho0) = standardize_window_tdd_adaptive(&mut st, &high_tdd_win);
    assert_eq!(rho0[0], 1.0);
    for t in 0..12 {
        for k in 1..5 {
            assert!(std0[t][k].abs() <= 4.5001, "Exceeded C1 knee cap: {}", std0[t][k]);
        }
    }

    let mut last_rho = 1.0_f32;
    for _ in 0..400 {
        let (fc, _diag, rho) = predict_v2_physical_window(&mut st, &high_tdd_win);
        last_rho = rho[0];
        for h in 0..4 {
            assert!(fc.quantiles_mgdl[h][0] < fc.quantiles_mgdl[h][1]);
            assert!(fc.quantiles_mgdl[h][1] < fc.quantiles_mgdl[h][2]);
        }
    }
    assert!(last_rho > 5.0, "Causal TDD scale failed to adapt to high-dose patient: {}", last_rho);
}

#[test]
fn verify_v2_online_quarantined_ring_buffer_and_python_parity() {
    use iints_mcu_glucose_int8::online_quarantined_v2::{
        CLINICAL_USE, MEDICAL_DEVICE, OnlineQuarantinedState,
    };

    assert!(!CLINICAL_USE);
    assert!(!MEDICAL_DEVICE);
    assert_eq!(OnlineQuarantinedState::mutable_head_and_cqr_bytes(), 1232);
    assert_eq!(core::mem::size_of::<OnlineQuarantinedState>(), 4140);

    let mut st = OnlineQuarantinedState::new();
    let n = 26usize;
    let mut g_pisa = [0.0_f32; 38];
    for k in 0..38 {
        g_pisa[k] = 145.0_f32 - 1.4_f32 * (k as f32) + 6.0_f32 * ((0.28_f32 * (k as f32)).sin());
    }
    g_pisa[11 + 21] -= 38.0_f32;

    let mut med_s0 = [0.0_f32; 4];
    let mut med_s6 = [0.0_f32; 4];
    let mut med_s18 = [0.0_f32; 4];
    let mut med_s21 = [0.0_f32; 4];
    let mut med_s25 = [0.0_f32; 4];
    let mut lo_s25 = [0.0_f32; 4];
    let mut hi_s25 = [0.0_f32; 4];

    for i in 0..n {
        let mut win = [[0.0_f32; 7]; 12];
        for t in 0..12 {
            let idx = i + t;
            let ang = 2.0_f32 * core::f32::consts::PI * (((480 + 5 * idx) % 1440) as f32) / 1440.0_f32;
            win[t][0] = g_pisa[idx];
            win[t][1] = 2.2_f32 + 0.04_f32 * (idx as f32);
            win[t][2] = 0.09_f32;
            win[t][3] = 18.0_f32;
            win[t][4] = 0.35_f32;
            win[t][5] = ang.sin();
            win[t][6] = ang.cos();
        }
        let (fc, _diag, _rho) = st.step_physical_window((i as u32) * 300, &win);
        for h in 0..4 {
            assert!(fc.quantiles_mgdl[h][0] < fc.quantiles_mgdl[h][1]);
            assert!(fc.quantiles_mgdl[h][1] < fc.quantiles_mgdl[h][2]);
            assert!(fc.pi90_lower_mgdl[h] <= fc.median_mgdl[h]);
            assert!(fc.median_mgdl[h] <= fc.pi90_upper_mgdl[h]);
        }
        match i {
            0 => med_s0 = fc.median_mgdl,
            6 => med_s6 = fc.median_mgdl,
            18 => med_s18 = fc.median_mgdl,
            21 => med_s21 = fc.median_mgdl,
            25 => {
                med_s25 = fc.median_mgdl;
                lo_s25 = fc.pi90_lower_mgdl;
                hi_s25 = fc.pi90_upper_mgdl;
            }
            _ => {}
        }
    }

    assert_eq!(st.updates_applied, 45);
    assert_eq!(st.fault_updates_quarantined, 20);

    let exp_s0 = [128.83802_f32, 132.93025, 146.12131, 156.27537];
    let exp_s6 = [116.08114_f32, 121.45526, 137.67992, 150.85389];
    let exp_s18 = [109.86685_f32, 114.23314, 129.10073, 141.15251];
    let exp_s21 = [76.81259_f32, 90.95171, 119.16152, 132.66020];
    let exp_s25 = [100.25787_f32, 105.33419, 116.35255, 124.84312];
    let exp_lo25 = [73.08002_f32, 64.72547, 51.72965, 47.18437];
    let exp_hi25 = [126.18345_f32, 154.41154, 194.41043, 217.96408];

    for h in 0..4 {
        assert!((med_s0[h] - exp_s0[h]).abs() < 2.0e-3, "s0 h={}: {} vs {}", h, med_s0[h], exp_s0[h]);
        assert!((med_s6[h] - exp_s6[h]).abs() < 2.0e-3, "s6 h={}: {} vs {}", h, med_s6[h], exp_s6[h]);
        assert!((med_s18[h] - exp_s18[h]).abs() < 2.0e-3, "s18 h={}: {} vs {}", h, med_s18[h], exp_s18[h]);
        assert!((med_s21[h] - exp_s21[h]).abs() < 2.0e-3, "s21 h={}: {} vs {}", h, med_s21[h], exp_s21[h]);
        assert!((med_s25[h] - exp_s25[h]).abs() < 2.0e-3, "s25 h={}: {} vs {}", h, med_s25[h], exp_s25[h]);
        assert!((lo_s25[h] - exp_lo25[h]).abs() < 2.0e-3, "lo25 h={}: {} vs {}", h, lo_s25[h], exp_lo25[h]);
        assert!((hi_s25[h] - exp_hi25[h]).abs() < 2.0e-3, "hi25 h={}: {} vs {}", h, hi_s25[h], exp_hi25[h]);
    }
}

#[test]
fn verify_v2_pediatric_min_rho_and_board_bench_harnesses() {
    use iints_mcu_glucose_int8::bench_stm32_nrf52::{
        benchmark_v2_online_quarantined_on_board, benchmark_v2_tdd_physics_gated_on_board,
    };
    use iints_mcu_glucose_int8::online_quarantined_v2::OnlineQuarantinedState;
    use iints_mcu_glucose_int8::tdd_adaptive_v2::{
        MAX_RHO, PEDIATRIC_MIN_RHO, TddExoState, standardize_window_tdd_adaptive_bounded,
    };

    assert_eq!(core::mem::size_of::<TddExoState>(), 16);
    assert_eq!(core::mem::size_of::<OnlineQuarantinedState>(), 4140);

    // Pediatric 25 kg child: basal = 0.34 U/hr (rho_ins = 0.34 / 0.85 = 0.40), ICR = 20 g/U (rho_carb = 6.8 / 8.5 = 0.80)
    let mut ped_tdd = TddExoState::from_basal_prior(0.34, 20.0, PEDIATRIC_MIN_RHO, MAX_RHO);
    let mut ped_win = [[0.0_f32; 7]; 12];
    for t in 0..12 {
        ped_win[t][0] = 128.0 - (t as f32) * 0.8;
        ped_win[t][1] = 0.85; // Pediatric post-meal IOB
        ped_win[t][2] = 0.038;
        ped_win[t][3] = 12.0;
        ped_win[t][4] = 0.35;
    }
    let (_std_ped, rho_ped) = standardize_window_tdd_adaptive_bounded(&mut ped_tdd, &ped_win, PEDIATRIC_MIN_RHO, MAX_RHO);
    assert!((rho_ped[0] - 0.40).abs() < 1.0e-3, "Expected pediatric rho_ins=0.40, got {}", rho_ped[0]);
    assert!((rho_ped[2] - 0.80).abs() < 1.0e-3, "Expected pediatric rho_carb=0.80, got {}", rho_ped[2]);

    let rep_v2_static = benchmark_v2_tdd_physics_gated_on_board(PEDIATRIC_MIN_RHO);
    assert_eq!(rep_v2_static.rom_model_bytes, 3196);
    assert!(rep_v2_static.parity_pass && rep_v2_static.non_crossing_pass);

    let rep_v2_online = benchmark_v2_online_quarantined_on_board(PEDIATRIC_MIN_RHO);
    assert_eq!(rep_v2_online.rom_model_bytes, 3196);
    assert!(rep_v2_online.parity_pass && rep_v2_online.non_crossing_pass);
}

#[test]
fn verify_symbolic_monotone_causal_12b_36b_footprints_and_do_calculus() {
    use iints_mcu_glucose_int8::symbolic_physio_shield::{
        CLINICAL_USE, CTX_SCALE_CARB_Q14, CTX_SCALE_INS_Q18, MEDICAL_DEVICE, Q8_SCALE,
        SymContextState9FP, SymState3Q8, sym_ctx_forecast_133p_causal_q8, sym_ctx_reset_fp,
        sym_forecast_11p_monotone_q8, sym_forecast_61p_monotone_q8, sym_reset_q8,
    };

    assert!(!CLINICAL_USE);
    assert!(!MEDICAL_DEVICE);
    assert_eq!(core::mem::size_of::<SymState3Q8>(), 12);
    assert_eq!(core::mem::size_of::<SymContextState9FP>(), 36);

    // Exact equilibrium consistency & global low-glucose monotonicity (55 <= 85 <= 140 mg/dL)
    let st55 = sym_reset_q8(55 * Q8_SCALE);
    let st85 = sym_reset_q8(85 * Q8_SCALE);
    let fc11_55 = sym_forecast_11p_monotone_q8(&st55);
    let fc11_85 = sym_forecast_11p_monotone_q8(&st85);
    let fc61_55 = sym_forecast_61p_monotone_q8(&st55);
    let fc61_85 = sym_forecast_61p_monotone_q8(&st85);
    for h in 0..12 {
        assert_eq!(fc11_55[h], 55 * Q8_SCALE);
        assert_eq!(fc61_55[h], 55 * Q8_SCALE);
        assert!(fc11_55[h] <= fc11_85[h]);
        assert!(fc61_55[h] <= fc61_85[h]);
    }

    // Pearl do-calculus signs on quantized Q8/Q18/Q14 133p kernel
    let ctx_base = sym_ctx_reset_fp(140 * Q8_SCALE, 0, 0, 0);
    let ctx_bas = sym_ctx_reset_fp(140 * Q8_SCALE, CTX_SCALE_INS_Q18 / 4, 0, 0);
    let ctx_bol = sym_ctx_reset_fp(140 * Q8_SCALE, 0, 4 * CTX_SCALE_INS_Q18, 0);
    let ctx_crb = sym_ctx_reset_fp(140 * Q8_SCALE, 0, 0, 50 * CTX_SCALE_CARB_Q14);
    let y_base = sym_ctx_forecast_133p_causal_q8(&ctx_base);
    let y_bas = sym_ctx_forecast_133p_causal_q8(&ctx_bas);
    let y_bol = sym_ctx_forecast_133p_causal_q8(&ctx_bol);
    let y_crb = sym_ctx_forecast_133p_causal_q8(&ctx_crb);
    for h in 0..12 {
        assert_eq!(y_base[h], 140 * Q8_SCALE);
        assert!(y_bas[h] <= y_base[h]);
        assert!(y_bol[h] < y_base[h]);
        assert!(y_crb[h] > y_base[h]);
    }
}

#[test]
fn verify_physio_safe_2comp_shield_q18_hypo_shutoff_and_pk_retention() {
    use iints_mcu_glucose_int8::symbolic_physio_shield::{
        CTX_SCALE_INS_Q18, PhysioSafeShield2CompQ18, Q8_SCALE, physio_safe_shield_step_q18,
    };

    assert_eq!(core::mem::size_of::<PhysioSafeShield2CompQ18>(), 24);

    // 1. Active hypoglycemia G = 68 mg/dL MUST force u_cmd = 0 even if model forecasts 150 mg/dL!
    let mut sh = PhysioSafeShield2CompQ18::default();
    let high_fc = [150 * Q8_SCALE; 12];
    let u_active_hypo = physio_safe_shield_step_q18(&mut sh, 68 * Q8_SCALE, 0, &high_fc, 52_428);
    assert_eq!(u_active_hypo, 0);

    // 2. Rapid unrescued descent 71 mg/dL at -3 mg/dL/5m (kin30 = 59 mg/dL) MUST force u_cmd = 0!
    let u_falling = physio_safe_shield_step_q18(&mut sh, 71 * Q8_SCALE, -3 * Q8_SCALE, &high_fc, 52_428);
    assert_eq!(u_falling, 0);

    // 3. 2-Compartment PK after 5.0 U bolus retains exact 1183789 Q18 (4.5158 U) at +30 min (6 steps)
    let mut sh_pk = PhysioSafeShield2CompQ18 {
        s1_q18: 5 * CTX_SCALE_INS_Q18,
        s2_q18: 0,
        ..PhysioSafeShield2CompQ18::default()
    };
    for step in 0..6 {
        let u = physio_safe_shield_step_q18(&mut sh_pk, 140 * Q8_SCALE, 0, &high_fc, 0);
        assert_eq!(u, 0);
        if step == 0 {
            assert_eq!(sh_pk.s1_q18 + sh_pk.s2_q18, 5 * CTX_SCALE_INS_Q18);
        }
    }
    assert_eq!(sh_pk.s1_q18 + sh_pk.s2_q18, 1_183_789);
}

