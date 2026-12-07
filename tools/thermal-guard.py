#!/usr/bin/env python3
"""Run one bounded GPU workload, logging amdgpu sysfs telemetry and aborting on thermal/RAM anomalies."""
import argparse
import json
import os
import pathlib
import signal
import subprocess
import time


def read_int(path: pathlib.Path) -> int:
    return int(path.read_text().strip())


def find_devices(pci_bdf: str | None, board_hwmon: str | None):
    gpu = board = None
    for p in sorted(pathlib.Path('/sys/class/hwmon').glob('hwmon*')):
        try:
            name = (p / 'name').read_text().strip()
        except OSError:
            continue
        if name == 'amdgpu':
            dev = str((p / 'device').resolve()) if (p / 'device').exists() else ''
            if pci_bdf is None or pci_bdf in dev:
                if gpu is None:
                    gpu = p
        if board_hwmon and name == board_hwmon and board is None:
            board = p
    if gpu is None:
        raise RuntimeError(f'amdgpu hwmon device not found (pci_bdf={pci_bdf!r})')
    labels = {}
    for i in (1, 2, 3):
        lbl = gpu / f'temp{i}_label'
        inp = gpu / f'temp{i}_input'
        if lbl.exists() and inp.exists():
            labels[lbl.read_text().strip()] = inp
    if not {'junction', 'edge', 'mem'}.issubset(labels):
        raise RuntimeError(f'incomplete amdgpu temperature labels: {sorted(labels)}')
    return gpu, board, labels


def main() -> int:
    ap = argparse.ArgumentParser(description='Thermal watchdog wrapper for passive-cooled AMD GPUs (e.g., MI50).')
    ap.add_argument('--seconds', type=int, default=300, help='Hard runtime limit in seconds')
    ap.add_argument('--out', required=True, help='Directory for telemetry.jsonl, plan.json, and result.json')
    ap.add_argument('--pci-bdf', default=None, help='Optional PCI BDF filter (e.g. 0000:03:00.0)')
    ap.add_argument('--board-hwmon', default=None, help='Optional motherboard hwmon name (e.g. nct6687) for fan RPM check')
    ap.add_argument('--fan-input', default='fan6_input', help='Fan input file under board hwmon')
    ap.add_argument('--min-fan-rpm', type=int, default=800, help='Abort if monitored board fan drops below this RPM')
    ap.add_argument('--max-start-hotspot', type=float, default=55.0, help='Max allowed starting junction temp (C)')
    ap.add_argument('--max-hotspot', type=float, default=85.0, help='Abort threshold for junction temp (C)')
    ap.add_argument('--max-edge', type=float, default=75.0, help='Abort threshold for edge temp (C)')
    ap.add_argument('--max-hbm', type=float, default=75.0, help='Abort threshold for HBM temp (C)')
    ap.add_argument('--min-ram-gib', type=float, default=3.0, help='Abort if MemAvailable drops below this GiB')
    ap.add_argument('command', nargs=argparse.REMAINDER)
    a = ap.parse_args()

    command = a.command[1:] if a.command[:1] == ['--'] else a.command
    if not command:
        raise SystemExit('command required (pass after --)')

    out = pathlib.Path(a.out)
    out.mkdir(parents=True, exist_ok=True, mode=0o700)
    gpu, board, labels = find_devices(a.pci_bdf, a.board_hwmon)
    limits = {'junction': a.max_hotspot, 'edge': a.max_edge, 'mem': a.max_hbm}
    if not (50 <= limits['junction'] <= 92 and 45 <= limits['edge'] <= 82 and 45 <= limits['mem'] <= 82):
        raise RuntimeError('thermal limits outside safe operating bounds')

    power_file = gpu / 'power1_average' if (gpu / 'power1_average').exists() else gpu / 'power1_input'

    def snapshot():
        temps = {k: read_int(labels[k]) / 1000.0 for k in limits}
        if any(v < 0 or v > 120 for v in temps.values()):
            raise RuntimeError('invalid temperature reading')
        mem = {}
        for line in pathlib.Path('/proc/meminfo').read_text().splitlines():
            if line.startswith(('MemAvailable:', 'SwapFree:')):
                k, v, _ = line.split()
                mem[k.rstrip(':')] = int(v) * 1024
        snap = {
            'temperature_c': temps,
            'gpu_watts': read_int(power_file) / 1e6 if power_file.exists() else None,
            'vram_used_bytes': read_int(gpu / 'device' / 'mem_info_vram_used'),
            **mem,
        }
        if board is not None and (board / a.fan_input).exists():
            snap['board_fan_rpm'] = read_int(board / a.fan_input)
        return snap

    initial = snapshot()
    if initial['temperature_c']['junction'] > a.max_start_hotspot:
        raise RuntimeError(f"GPU junction too warm to start: {initial['temperature_c']['junction']} C")
    if 'board_fan_rpm' in initial and initial['board_fan_rpm'] < a.min_fan_rpm:
        raise RuntimeError(f"board fan RPM below floor: {initial['board_fan_rpm']}")

    started = time.monotonic()
    result = {'command': command, 'initial': initial, 'limits_c': limits}
    (out / 'plan.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')

    proc = None
    stop_requested = False

    def stop_signal(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)

    reason = None
    samples = []
    min_ram_bytes = int(a.min_ram_gib * (1024 ** 3))
    try:
        with (out / 'stdout.log').open('w') as stdout, \
             (out / 'stderr.log').open('w') as stderr, \
             (out / 'telemetry.jsonl').open('w', buffering=1) as telemetry:
            proc = subprocess.Popen(
                command,
                stdout=stdout,
                stderr=stderr,
                start_new_session=True,
                env={**os.environ, 'MI50_THERMAL_GUARD_ACTIVE': '1'},
            )
            while True:
                elapsed = time.monotonic() - started
                try:
                    sample = snapshot()
                    sample['elapsed_s'] = round(elapsed, 3)
                    samples.append(sample)
                    telemetry.write(json.dumps(sample) + '\n')
                    if any(sample['temperature_c'][k] >= v for k, v in limits.items()):
                        reason = 'temperature_limit'
                    elif 'board_fan_rpm' in sample and sample['board_fan_rpm'] < a.min_fan_rpm:
                        reason = 'fan_feedback_lost'
                    elif sample.get('MemAvailable', min_ram_bytes) < min_ram_bytes:
                        reason = 'low_available_ram'
                except Exception as exc:
                    reason = f'telemetry_failure: {exc}'
                if stop_requested:
                    reason = 'operator_or_service_stop'
                if elapsed >= a.seconds:
                    reason = 'time_limit'
                if reason or proc.poll() is not None:
                    break
                time.sleep(0.5)
    finally:
        if proc and proc.poll() is None:
            os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)
        watts = [s['gpu_watts'] for s in samples if s.get('gpu_watts') is not None]
        result.update({
            'stop_reason': reason,
            'returncode': proc.returncode if proc else None,
            'elapsed_s': round(time.monotonic() - started, 3),
            'peak_temperature_c': {
                k: max((s['temperature_c'][k] for s in samples), default=None) for k in limits
            },
            'peak_gpu_watts': max(watts, default=None),
        })
        (out / 'result.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
        print(json.dumps(result, ensure_ascii=False), flush=True)

    return 0 if reason is None and proc and proc.returncode == 0 else 1


if __name__ == '__main__':
    raise SystemExit(main())
