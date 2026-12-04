"""ONNX / TensorRT export & NVIDIA Jetson Orin Nano edge worker for `iints.forecasting`."""

from iints.forecasting.deployment.edge_worker import (
    TegrastatsMonitor,
    benchmark_edge_inference,
    create_jetson_worker_app,
    parse_tegrastats_line,
)
from iints.forecasting.deployment.mcu_export import (
    export_mini_tcn_to_mcu,
    extract_int8_mcu_packed_weights,
    render_c99_int8_header,
    render_rust_nostd_int8_module,
)
from iints.forecasting.deployment.mcu_uart_collector import (
    audit_compiled_mcu_targets,
    collect_mcu_uart_benchmark,
    inspect_rlib_elf32_sections,
    parse_mcu_uart_bench_stream,
    probe_connected_mcu_ports,
)
from iints.forecasting.deployment.onnx_export import (
    ONNX_AVAILABLE,
    ORT_AVAILABLE,
    EdgeInferenceArtifact,
    build_tensorrt_command,
    convert_onnx_to_tensorrt,
    export_model_for_edge,
    load_edge_artifact,
    verify_numerical_parity,
)

__all__ = [
    "ONNX_AVAILABLE",
    "ORT_AVAILABLE",
    "EdgeInferenceArtifact",
    "export_model_for_edge",
    "load_edge_artifact",
    "verify_numerical_parity",
    "build_tensorrt_command",
    "convert_onnx_to_tensorrt",
    "parse_tegrastats_line",
    "TegrastatsMonitor",
    "benchmark_edge_inference",
    "create_jetson_worker_app",
    "extract_int8_mcu_packed_weights",
    "render_c99_int8_header",
    "render_rust_nostd_int8_module",
    "export_mini_tcn_to_mcu",
    "probe_connected_mcu_ports",
    "parse_mcu_uart_bench_stream",
    "collect_mcu_uart_benchmark",
    "inspect_rlib_elf32_sections",
    "audit_compiled_mcu_targets",
]
