"""Bare-Metal MCU Hardware UART Collector & Multi-Target ELF32 `.rlib` Footprint Auditor.

Scientific Integrity Policy:
- Cross-compilation (`thumbv7em-none-eabihf`, `thumbv8m.main-none-eabihf`, `riscv32imac-unknown-none-elf`)
  verifies exact machine-code `.text`, `.rodata`, `.data`, and `.bss` byte footprints and ISA compatibility ONLY.
- True physical silicon latency (`DWT->CYCCNT` on STM32/nRF52, `CCOUNT`/`mcycle` on ESP32-S3/C3) is NEVER
  inferred from host execution or cross-compilation; when no physical board is attached over USB/UART,
  `status` is explicitly reported as ``"PENDING_PHYSICAL_BOARD_CONNECTION"``.
- Strictly pre-clinical research: ``CLINICAL_USE = False``, ``MEDICAL_DEVICE = False``.
"""

from __future__ import annotations

import glob
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any, Dict, Iterable, List, Optional, Sequence

__all__ = [
    "CLINICAL_USE",
    "MEDICAL_DEVICE",
    "UART_FRAME_PREFIX",
    "probe_connected_mcu_ports",
    "parse_mcu_uart_bench_stream",
    "collect_mcu_uart_benchmark",
    "inspect_rlib_elf32_sections",
    "audit_compiled_mcu_targets",
]

CLINICAL_USE: bool = False
MEDICAL_DEVICE: bool = False
UART_FRAME_PREFIX: str = "IINTS_MCU_BENCH_JSON:"


def probe_connected_mcu_ports() -> List[Dict[str, str]]:
    """Detect physically connected USB-UART / J-Link CDC / ST-Link VCP / ESP32 serial ports."""
    ports: List[Dict[str, str]] = []
    try:
        import serial.tools.list_ports  # type: ignore[import-untyped]

        for p in serial.tools.list_ports.comports():
            ports.append(
                {
                    "device": str(p.device),
                    "description": str(p.description or ""),
                    "hwid": str(p.hwid or ""),
                }
            )
        return ports
    except Exception:
        pass

    if sys.platform.startswith("win"):
        try:
            proc = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-Command",
                    "Get-CimInstance Win32_SerialPort -ErrorAction SilentlyContinue | "
                    "Select-Object DeviceID, Description, PNPDeviceID | ConvertTo-Json -Compress",
                ],
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            raw = (proc.stdout or "").strip()
            if raw:
                parsed = json.loads(raw)
                items = parsed if isinstance(parsed, list) else [parsed]
                for item in items:
                    if isinstance(item, dict) and item.get("DeviceID"):
                        ports.append(
                            {
                                "device": str(item.get("DeviceID", "")),
                                "description": str(item.get("Description", "")),
                                "hwid": str(item.get("PNPDeviceID", "")),
                            }
                        )
        except Exception:
            pass
    else:
        for pattern in ("/dev/ttyACM*", "/dev/ttyUSB*", "/dev/cu.usbmodem*", "/dev/cu.usbserial*"):
            for dev in sorted(glob.glob(pattern)):
                ports.append({"device": dev, "description": "POSIX USB-UART", "hwid": ""})
    return ports


def parse_mcu_uart_bench_stream(
    lines: Iterable[str],
    *,
    default_cpu_mhz: Optional[float] = None,
) -> Dict[str, Any]:
    """Parse `IINTS_MCU_BENCH_JSON:{...}` UART frames into validated cycle and microsecond latency metrics."""
    records: List[Dict[str, Any]] = []
    malformed: int = 0
    for raw_line in lines:
        line = str(raw_line).strip()
        if not line:
            continue
        idx = line.find(UART_FRAME_PREFIX)
        if idx >= 0:
            payload_str = line[idx + len(UART_FRAME_PREFIX) :].strip()
        elif line.startswith("{") and line.endswith("}") and ("cycles_p50" in line or "micro_c12" in line):
            payload_str = line
        else:
            continue

        try:
            obj = json.loads(payload_str)
        except json.JSONDecodeError:
            malformed += 1
            continue

        if bool(obj.get("clinical_use", False)) or bool(obj.get("medical_device", False)):
            raise ValueError("Safety boundary violation: MCU frame reported clinical_use or medical_device = true.")

        cpu_mhz = float(obj.get("cpu_mhz") or default_cpu_mhz or 0.0)
        is_host_selftest = bool(obj.get("host_selftest", False))
        entry: Dict[str, Any] = dict(obj)
        if not is_host_selftest and cpu_mhz > 0.0 and "cycles_p50" in obj:
            entry["latency_min_us"] = round(float(obj["cycles_min"]) / cpu_mhz, 3)
            entry["latency_p50_us"] = round(float(obj["cycles_p50"]) / cpu_mhz, 3)
            entry["latency_p99_us"] = round(float(obj["cycles_p99"]) / cpu_mhz, 3)
            entry["latency_max_us"] = round(float(obj["cycles_max"]) / cpu_mhz, 3)
            entry["hardware_verified"] = True
        else:
            entry["hardware_verified"] = False
        records.append(entry)

    hw_records = [r for r in records if r.get("hardware_verified")]
    status = (
        "PHYSICAL_SILICON_VERIFIED"
        if hw_records
        else ("HOST_SELFTEST_PARITY_ONLY" if records else "NO_VALID_FRAMES")
    )
    return {
        "status": status,
        "clinical_use": False,
        "medical_device": False,
        "n_frames_parsed": len(records),
        "n_hardware_verified": len(hw_records),
        "malformed_frames": malformed,
        "records": records,
    }


def collect_mcu_uart_benchmark(
    *,
    port: Optional[str] = None,
    baud: int = 115200,
    timeout_sec: float = 8.0,
    max_frames: int = 4,
    cpu_mhz: Optional[float] = None,
    parse_log_path: Optional[Path] = None,
    output_json_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Collect live MCU UART benchmark frames or honestly report `PENDING_PHYSICAL_BOARD_CONNECTION`."""
    if parse_log_path is not None:
        text_lines = Path(parse_log_path).read_text(encoding="utf-8-sig").splitlines()
        report = parse_mcu_uart_bench_stream(text_lines, default_cpu_mhz=cpu_mhz)
        report["source"] = f"log_file:{Path(parse_log_path)}"
    else:
        detected = probe_connected_mcu_ports()
        chosen_port = port or (detected[0]["device"] if len(detected) == 1 else None)
        if not chosen_port:
            report = {
                "status": "PENDING_PHYSICAL_BOARD_CONNECTION",
                "hardware_verified": False,
                "clinical_use": False,
                "medical_device": False,
                "detected_ports": detected,
                "scientific_note": (
                    "No physical STM32 / nRF52 / ESP32 microcontroller board is currently connected over USB/UART. "
                    "Cross-compiled ELF32/.rlib section sizes and host bit-parity are verified separately; physical "
                    "DWT->CYCCNT / mcycle latency requires connecting a physical board and running with --port COMx."
                ),
                "records": [],
            }
            if output_json_path is not None:
                Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
                Path(output_json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
            return report

        try:
            import serial  # type: ignore[import-untyped]
        except ImportError as exc:
            raise RuntimeError(
                "pyserial is required for live COM/UART capture (`pip install pyserial`)."
            ) from exc

        captured: List[str] = []
        deadline = time.monotonic() + max(0.5, float(timeout_sec))
        with serial.Serial(chosen_port, baudrate=int(baud), timeout=0.5) as ser:
            while time.monotonic() < deadline:
                raw = ser.readline()
                if not raw:
                    continue
                decoded = raw.decode("utf-8", errors="replace").strip()
                if decoded:
                    captured.append(decoded)
                if sum(1 for ln in captured if UART_FRAME_PREFIX in ln) >= max_frames:
                    break
        report = parse_mcu_uart_bench_stream(captured, default_cpu_mhz=cpu_mhz)
        report["source"] = f"serial:{chosen_port}@{baud}"

    if output_json_path is not None:
        Path(output_json_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_json_path).write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


def _parse_elf32_le_sections(elf_bytes: bytes) -> Dict[str, int]:
    """Extract `.text`, `.rodata`, `.data`, and `.bss` byte sums from a 32-bit little-endian ELF `.o` member."""
    totals = {"text_bytes": 0, "rodata_bytes": 0, "data_bytes": 0, "bss_bytes": 0}
    if len(elf_bytes) < 52 or elf_bytes[:4] != b"\x7fELF":
        return totals
    ei_class = elf_bytes[4]
    ei_data = elf_bytes[5]
    if ei_class != 1 or ei_data != 1:  # ELFCLASS32, ELFDATA2LSB
        return totals

    e_shoff, _flags, _ehsize, _phentsize, _phnum, e_shentsize, e_shnum, e_shstrndx = struct.unpack_from(
        "<IIHHHHHH", elf_bytes, 32
    )
    if e_shoff == 0 or e_shentsize < 40 or e_shnum == 0:
        return totals
    if e_shoff + e_shentsize * e_shnum > len(elf_bytes) or e_shstrndx >= e_shnum:
        return totals

    str_hdr_off = e_shoff + e_shstrndx * e_shentsize
    _, _, _, _, shstr_off, shstr_size, _, _, _, _ = struct.unpack_from("<IIIIIIIIII", elf_bytes, str_hdr_off)
    shstrtab = elf_bytes[shstr_off : shstr_off + shstr_size]

    SHF_ALLOC = 0x2
    SHT_NOBITS = 8

    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh_name, sh_type, sh_flags, _addr, _foff, sh_size, _, _, _, _ = struct.unpack_from("<IIIIIIIIII", elf_bytes, off)
        if not (sh_flags & SHF_ALLOC) or sh_size == 0:
            continue
        end = shstrtab.find(b"\x00", sh_name)
        sec_name = shstrtab[sh_name : (end if end >= 0 else len(shstrtab))].decode("ascii", errors="ignore")
        if sec_name.startswith(".text"):
            totals["text_bytes"] += int(sh_size)
        elif sec_name.startswith(".rodata"):
            totals["rodata_bytes"] += int(sh_size)
        elif sec_name.startswith(".bss") or sh_type == SHT_NOBITS:
            totals["bss_bytes"] += int(sh_size)
        elif sec_name.startswith(".data") or sec_name.startswith(".sdata"):
            totals["data_bytes"] += int(sh_size)
    return totals


def inspect_rlib_elf32_sections(rlib_path: Path) -> Dict[str, Any]:
    """Parse an embedded Rust `.a`/`.rlib` (`ar` archive of ELF32 `.o` objects) and report crate-specific & archive totals."""
    data = Path(rlib_path).read_bytes()
    if not data.startswith(b"!<arch>\n"):
        raise ValueError(f"{rlib_path} is not a valid GNU/BSD ar archive (.rlib/.a).")

    totals = {"text_bytes": 0, "rodata_bytes": 0, "data_bytes": 0, "bss_bytes": 0}
    crate_totals = {"text_bytes": 0, "rodata_bytes": 0, "data_bytes": 0, "bss_bytes": 0}
    n_elf_objects = 0
    n_crate_objects = 0
    gnu_strtab = b""
    pos = 8
    n_len = len(data)
    while pos + 60 <= n_len:
        hdr = data[pos : pos + 60]
        name_field = hdr[0:16].decode("ascii", errors="ignore").strip()
        size_str = hdr[48:58].decode("ascii", errors="ignore").strip()
        if not size_str.isdigit():
            break
        member_size = int(size_str)
        body_start = pos + 60
        body_end = min(n_len, body_start + member_size)
        member_bytes = data[body_start:body_end]
        resolved_name = name_field

        if name_field == "//":
            gnu_strtab = member_bytes
        elif name_field.startswith("/") and name_field[1:].isdigit() and gnu_strtab:
            off = int(name_field[1:])
            end = gnu_strtab.find(b"\n", off)
            resolved_name = gnu_strtab[off : (end if end >= 0 else len(gnu_strtab))].decode("ascii", errors="ignore").rstrip("/")
        elif name_field.startswith("#1/") and name_field[3:].isdigit():
            ext_len = int(name_field[3:])
            resolved_name = member_bytes[:ext_len].rstrip(b"\x00").decode("ascii", errors="ignore")
            member_bytes = member_bytes[ext_len:]

        if member_bytes.startswith(b"\x7fELF"):
            sec = _parse_elf32_le_sections(member_bytes)
            for k in totals:
                totals[k] += sec[k]
            n_elf_objects += 1
            if "iints_mcu_glucose_int8" in resolved_name:
                for k in crate_totals:
                    crate_totals[k] += sec[k]
                n_crate_objects += 1
        pos = body_start + member_size
        if pos % 2 == 1:
            pos += 1

    use = crate_totals if n_crate_objects > 0 else totals
    return {
        "rlib_path": str(Path(rlib_path)),
        "rlib_archive_bytes": len(data),
        "n_elf32_objects": n_elf_objects,
        "n_crate_objects": n_crate_objects,
        "text_bytes": use["text_bytes"],
        "rodata_bytes": use["rodata_bytes"],
        "data_bytes": use["data_bytes"],
        "bss_bytes": use["bss_bytes"],
        "flash_total_bytes": use["text_bytes"] + use["rodata_bytes"] + use["data_bytes"],
        "static_sram_bytes": use["data_bytes"] + use["bss_bytes"],
        "unstripped_archive_with_libcore_flash_bytes": (
            totals["text_bytes"] + totals["rodata_bytes"] + totals["data_bytes"]
        ),
    }


def inspect_elf32_object_file(obj_path: Path) -> Dict[str, Any]:
    """Parse a standalone bare-metal ELF32 `.o` object file and report exact `.text`, `.rodata`, `.data`, `.bss` bytes."""
    raw = Path(obj_path).read_bytes()
    sec = _parse_elf32_le_sections(raw)
    return {
        "object_path": str(Path(obj_path)),
        "object_file_bytes": len(raw),
        **sec,
        "flash_total_bytes": sec["text_bytes"] + sec["rodata_bytes"] + sec["data_bytes"],
        "static_sram_bytes": sec["data_bytes"] + sec["bss_bytes"],
    }


def audit_compiled_mcu_targets(
    mcu_crate_dir: Path,
    targets: Sequence[str] = (
        "thumbv7em-none-eabihf",
        "thumbv8m.main-none-eabihf",
        "riscv32imac-unknown-none-elf",
    ),
) -> Dict[str, Any]:
    """Inspect compiled `#![no_std]` release ELF32 `.o` / `.rlib` section footprints across Cortex-M4F, Cortex-M33, and RISC-V."""
    crate_root = Path(mcu_crate_dir)
    target_reports: Dict[str, Any] = {}
    for triple in targets:
        rel_dir = crate_root / "target" / triple / "release"
        staticlib = rel_dir / "libiints_mcu_glucose_int8.a"
        rlib = rel_dir / "libiints_mcu_glucose_int8.rlib"
        if staticlib.exists():
            rep = inspect_rlib_elf32_sections(staticlib)
            rep["staticlib_path"] = rep.pop("rlib_path")
            rep["staticlib_archive_bytes"] = rep.pop("rlib_archive_bytes")
            if rlib.exists():
                rep["rlib_archive_bytes"] = rlib.stat().st_size
            target_reports[triple] = rep
        elif rlib.exists():
            target_reports[triple] = inspect_rlib_elf32_sections(rlib)
        else:
            target_reports[triple] = {"status": "NOT_BUILT", "expected_path": str(staticlib)}
    return {
        "crate_dir": str(crate_root),
        "cross_compiled_footprint_only": True,
        "physical_silicon_latency_status": (
            "PENDING_PHYSICAL_BOARD_CONNECTION" if not probe_connected_mcu_ports() else "PORT_DETECTED_RUN_BENCHMARK"
        ),
        "clinical_use": False,
        "medical_device": False,
        "targets": target_reports,
    }
