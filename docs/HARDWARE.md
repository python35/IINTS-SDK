# Hardware & Edge Hub

Use this hub to pick the right bench-only device workflow once you know how to run the SDK locally.

<div class="doc-notice">
  <strong>Bench-only hardware boundary:</strong> All hardware workflows below are for disconnected simulation, telemetry, latency benchmarking, and education. Never connect bench hardware to a person, animal, insulin reservoir, or infusion set.
</div>

## Choose by Target Device

| Need | Target Hardware | Start Here |
| --- | --- | --- |
| Remote GPU forecasting &amp; endurance sweeps from the desktop app | **NVIDIA Jetson Orin Nano** (Tailscale SSH + TensorRT FP16) | [Remote Jetson in Tauri (NL)](REMOTE_JETSON_TAURI_NL.md) · [Orin Nano Setup](neural_forecasting/JETSON_ORIN_NANO_SETUP.md) |
| Long-duration 24h–7d stress tests &amp; AutoML sweeps | **NVIDIA Jetson** | [Jetson Endurance Mode](JETSON_ENDURANCE.md) · [Theory Stress Lab](THEORY_STRESS_LAB.md) |
| Live virtual-patient kiosk / booth demo | **Raspberry Pi** | [Raspberry Pi Digital Patient](DIGITAL_PATIENT_PI.md) · [Maker Faire Pi Mode](MAKERFAIRE_PI.md) |
| Non-actuating USB-serial pump-safety bench target | **Raspberry Pi Pico** | [Raspberry Pi Pico Pump Lab](PICO_PUMP_LAB.md) |
| Visible hardware feedback via a compact MCU bridge | **Arduino UNO Q** | [Arduino UNO Q](ARDUINO_UNO_Q.md) |
| Deterministic hardware-logic safety-core verification | **FPGA** (or mock FPGA mode) | [FPGA Mode](FPGA_MODE.md) |

## Hardware Guides

<div class="doc-dir">
  <a class="doc-dir__item" href="../EDGE_HARDWARE/">
    <span class="doc-dir__title">Edge Hardware Matrix</span>
    <span class="doc-dir__desc">Compare supported boards, required Python extras, transport protocols, and bench limits.</span>
  </a>
  <a class="doc-dir__item" href="../JETSON_ENDURANCE/">
    <span class="doc-dir__title">NVIDIA Jetson Endurance &amp; Remote Server</span>
    <span class="doc-dir__desc">Run accelerated or real-time 24h wall-clock studies and manage Tailscale SSH compute nodes.</span>
  </a>
  <a class="doc-dir__item" href="../DIGITAL_PATIENT_PI/">
    <span class="doc-dir__title">Raspberry Pi Digital Patient</span>
    <span class="doc-dir__desc">Deploy a self-contained virtual-patient kiosk with live sensor telemetry and Maker Faire watchdog.</span>
  </a>
  <a class="doc-dir__item" href="../PICO_PUMP_LAB/">
    <span class="doc-dir__title">Raspberry Pi Pico Pump Lab</span>
    <span class="doc-dir__desc">Compile, hash-verify, and bench-test locked non-actuating firmware over USB serial.</span>
  </a>
  <a class="doc-dir__item" href="../ARDUINO_UNO_Q/">
    <span class="doc-dir__title">Arduino UNO Q Bridge</span>
    <span class="doc-dir__desc">Upload the starter bridge sketch and stream real-time virtual-patient states on UNO Q.</span>
  </a>
  <a class="doc-dir__item" href="../FPGA_MODE/">
    <span class="doc-dir__title">FPGA Safety-Core Mode</span>
    <span class="doc-dir__desc">Benchmark deterministic hardware safety checks against the Python SDK reference.</span>
  </a>
</div>

## Fastest Safe Commands

=== "NVIDIA Jetson"

    ```bash
    iints jetson doctor
    iints jetson endurance start --duration 1d --profile normal --wall-clock --output-dir results/jetson_research_day
    ```

=== "Raspberry Pi"

    ```bash
    iints edge doctor
    iints edge quickstart --board raspberry_pi --output-dir iints_pi_demo
    ```

=== "Raspberry Pi Pico"

    ```bash
    iints pump init --output-dir iints_pico_pump_lab
    ```

=== "Arduino UNO Q"

    ```bash
    iints edge quickstart --board uno_q
    ```

=== "FPGA Safety Core"

    ```bash
    iints fpga doctor
    iints fpga setup --output-dir iints_fpga_lab
    iints fpga demo --output-dir results/fpga_demo
    ```

See [Remote Deploy & Pi Connect](EDGE_REMOTE_DEPLOY.md) for SSH deployment workflows and [Medtronic CareLink Live Bridge](MEDTRONIC_CARELINK_LIVE_BRIDGE.md) for read-only telemetry research bridges.
