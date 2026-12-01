#!/usr/bin/env python3
"""Bound a cloud command, preserve its logs, and sample whole-device resources.

This tool stops processes, never the provider's billing instance.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import threading
import time
from resource_budget import BudgetSession, resolve_reference

def utc_now():
    return datetime.now(timezone.utc).isoformat()

def write_json(path, payload):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
    os.replace(temporary, path)

def gpu_sample():
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu",
             "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=3)
        if result.returncode:
            return {"available": False, "reason": "nvidia-smi returned nonzero"}
        devices = []
        for line in result.stdout.strip().splitlines():
            index, name, used, total, util = [v.strip() for v in line.split(",")]
            devices.append(dict(index=int(index), name=name, memory_used_mib=float(used),
                                memory_total_mib=float(total), utilization_percent=float(util)))
        return {"available": bool(devices), "devices": devices}
    except (OSError, subprocess.TimeoutExpired, ValueError):
        return {"available": False, "reason": "nvidia-smi unavailable or timed out"}

def process_tree_rss(pid):
    try:
        import psutil
        process = psutil.Process(pid)
        processes = [process, *process.children(recursive=True)]
        rss = 0
        for p in processes:
            try:
                rss += p.memory_info().rss
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return {"available": True, "tree_rss_mib": rss / 2**20}
    except Exception as exc:
        return {"available": False, "reason": type(exc).__name__}

def stop_group(process, grace_seconds=10):
    # A parent may exit on SIGINT while its workers remain alive in the group.
    # Always address the original group, not only process.poll().
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            return
        if sig == signal.SIGKILL:
            break
        deadline = time.monotonic() + grace_seconds
        while time.monotonic() < deadline:
            process.poll()  # reap the direct child if it exited
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                return
            time.sleep(min(.05,max(.001,deadline-time.monotonic())))
    try:
        process.wait(timeout=max(.1,grace_seconds))
    except subprocess.TimeoutExpired:
        pass

def run_job(command, output, timeout_hours=8, *, grace_seconds=10, budget_config=None):
    if not command or not math.isfinite(timeout_hours) or timeout_hours <= 0:
        raise ValueError("A command and positive finite timeout-hours are required")
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=False)
    budget = None
    if budget_config is not None:
        try:
            reference = resolve_reference(command, budget_config.get('reference_path'))
            budget = BudgetSession(budget_config['root'], limits=budget_config['limits'],
                rate=budget_config['rate'], command=command, output=output,
                reference=reference, require_interactions=budget_config.get('require_interactions', False))
        except BaseException as exc:
            status = dict(state='failed', exitcode=125, child_exitcode=None,
                budget_admission_refused=True, error=repr(exc), provider_poweroff_performed=False,
                next_action='POWER_OFF_REQUIRED: verify provider state and billing separately.')
            write_json(output/'status.json', status)
            (output/'exitcode.txt').write_text('125\n')
            print(json.dumps(status), flush=True)
            return 125
    versions = {}
    for package in ("torch", "torchvision", "transformers", "lerobot", "hf_libero",
                    "mujoco", "robosuite", "numpy", "psutil"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    metadata = dict(argv=list(command), cwd=str(Path.cwd()), python=sys.version,
                    platform=platform.platform(), packages=versions, started_at=utc_now(),
                    timeout_hours=timeout_hours,
                    environment={k: os.environ.get(k) for k in
                        ("CUDA_VISIBLE_DEVICES", "MUJOCO_GL", "PYOPENGL_PLATFORM",
                         "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "LIBERO_CONFIG_PATH")},
                    provider_poweroff_performed=False)
    if budget is not None:
        metadata['resource_budget'] = budget.reference()
    write_json(output / "job.json", metadata)
    write_json(output / "status.json", {"state": "running", "started_at": metadata["started_at"]})
    started = time.monotonic()
    process = None
    reader = None
    timed_out = interrupted = False
    error = None
    budget_reason = {}
    watchdog = None
    live_write = gate_write = None
    watch_log = None
    child_released = False
    with (output/"console.log").open("w", buffering=1) as console, (output/"resources.jsonl").open("w", buffering=1) as resources:
        def relay():
            try:
                for line in process.stdout:
                    console.write(line)
                    print(line, end="", flush=True)
            except Exception as exc:
                console.write(f"\n[log relay error] {type(exc).__name__}\n")
        try:
            child_env = dict(os.environ)
            launch_command = command
            pass_fds = ()
            if budget is not None:
                budget.guard.check()
                child_env['SIMOVLA_BUDGET_TICKET'] = str(output/'budget-ticket.json')
                gate_read, gate_write = os.pipe()
                launch_command = [sys.executable, str(Path(__file__).with_name('budget_child.py')), str(gate_read), *command]
                pass_fds = (gate_read,)
            try:
                process = subprocess.Popen(launch_command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, errors="replace", bufsize=1,
                                       start_new_session=True, env=child_env, pass_fds=pass_fds)
            finally:
                if pass_fds:
                    os.close(pass_fds[0])
            if budget is not None:
                live_read, live_write = os.pipe()
                remaining = budget.guard.remaining()
                watch_log = (output/'budget-watchdog.log').open('w')
                try:
                    watchdog = subprocess.Popen([sys.executable, str(Path(__file__).with_name('budget_watchdog.py')),
                        '--parent-fd', str(live_read), '--pgid', str(process.pid),
                        '--deadline', str(time.monotonic()+max(0., remaining['training_s'])),
                        '--reason', remaining['reason'], '--grace', str(grace_seconds),
                        '--stop-file', str(output/'budget-stop.json'),
                        '--ready-file', str(output/'budget-watchdog-ready.json')], pass_fds=(live_read,),
                        start_new_session=True, stdout=watch_log, stderr=subprocess.STDOUT)
                finally:
                    os.close(live_read)
                write_json(output/'budget-watchdog.json', dict(pid=watchdog.pid, supervised_pgid=process.pid))
                ready_deadline = time.monotonic()+5
                while not (output/'budget-watchdog-ready.json').is_file():
                    if watchdog.poll() is not None or time.monotonic() >= ready_deadline:
                        raise RuntimeError('Independent budget watchdog did not become ready')
                    budget.guard.check()
                    time.sleep(.01)
                budget.guard.check()
                os.write(gate_write, b'G')
                os.close(gate_write)
                gate_write = None
            child_released = True
            reader = threading.Thread(target=relay, daemon=True)
            reader.start()
            deadline = started + timeout_hours*3600
            last_resource_sample = started-1
            while process.poll() is None:
                now = time.monotonic()
                if now-last_resource_sample >= 1:
                    resources.write(json.dumps(dict(timestamp=utc_now(), elapsed_s=now-started,
                                                   gpu=gpu_sample(), cpu=process_tree_rss(process.pid)))+"\n")
                    last_resource_sample = now
                if watchdog is not None and watchdog.poll() is not None:
                    if (output/'budget-stop.json').is_file():
                        break
                    raise RuntimeError('Independent budget watchdog exited unexpectedly')
                if time.monotonic() >= deadline:
                    timed_out = True
                    stop_group(process, grace_seconds)
                    break
                time.sleep(min(.05 if budget is not None else 1, max(.01, deadline-time.monotonic())))
            process.wait()
        except KeyboardInterrupt:
            interrupted = True
            if process:
                stop_group(process, grace_seconds)
        except BaseException as exc:
            error = repr(exc)
            if process:
                stop_group(process, grace_seconds)
        finally:
            if gate_write is not None:
                os.close(gate_write)
            if budget is not None and process is not None:
                stop_group(process, grace_seconds)
            if live_write is not None:
                try:
                    os.write(live_write, b'D')
                except OSError:
                    pass
                os.close(live_write)
            if watchdog:
                try:
                    watchdog.wait(timeout=3*grace_seconds+2)
                except subprocess.TimeoutExpired:
                    watchdog.kill()
                    watchdog.wait()
            if watch_log:
                watch_log.close()
            if reader:
                reader.join(timeout=5)
    child_code = process.returncode if process else None
    stop_file = output/'budget-stop.json'
    if budget is not None and stop_file.is_file():
        try:
            budget_reason['reason'] = json.loads(stop_file.read_text())['reason']
        except (ValueError, KeyError):
            error = error or 'Invalid child budget-stop report'
    code = 125 if budget_reason else 124 if timed_out else 130 if interrupted else 126 if error else (
        child_code if child_code is not None and child_code >= 0 else 128 + abs(child_code or 0))
    if budget is not None:
        try:
            state = budget.finish(child_code=child_code, stop_reason=budget_reason.get('reason'),
                child_started=child_released, defer_seal=True)
            report = dict(resource_budget=budget.reference(),
                cumulative_wall_s=sum(s['wall_s'] for s in state['segments']),
                estimated_compute_cny=sum(s['estimated_compute_cny'] for s in state['segments']),
                charged_wall_s=sum(s['charged_wall_s'] for s in state['segments']),
                charged_compute_cny=sum(s['charged_compute_cny'] for s in state['segments']),
                limits=state['limits'], unknown_consumption=state['unknown_consumption'],
                basis='Explicit per-segment rate estimate; excludes provider boot/idle/storage/unsettled charges',
                provider_bill_verified=False, provider_poweroff_performed=False)
            write_json(output/'budget-report.json', report)
            if state['unknown_consumption']:
                code = 125
                budget_reason['reason'] = budget_reason.get('reason') or 'unknown_consumption'
        except BaseException as exc:
            error = repr(exc)
            code = 126
    status = dict(state="complete" if code == 0 else "failed", ended_at=utc_now(),
                  elapsed_s=time.monotonic()-started, child_exitcode=child_code, exitcode=code,
                  timed_out=timed_out, interrupted=interrupted, error=error,
                  budget_stop_reason=budget_reason.get('reason'),
                  provider_poweroff_performed=False,
                  next_action="POWER_OFF_REQUIRED: stop the instance in the provider console and verify billing.")
    write_json(output/"status.json", status)
    (output/"exitcode.txt").write_text(str(code)+"\n")
    if budget is not None:
        try:
            budget.finalize()
        except BaseException as exc:
            code = 126
            status.update(state='failed', exitcode=code, error=repr(exc), budget_stop_reason='unsealed_budget')
            write_json(output/'status.json', status)
            (output/'exitcode.txt').write_text(str(code)+'\n')
        finally:
            budget.close()
    print(json.dumps(status, ensure_ascii=False), flush=True)
    return code

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--timeout-hours", type=float, default=8)
    parser.add_argument('--budget-root', type=Path)
    parser.add_argument('--budget-session', type=Path, help='Existing job budget-session.json; not a fresh allowance')
    parser.add_argument('--budget-hours', type=float, default=8)
    parser.add_argument('--budget-cny', type=float, default=50)
    parser.add_argument('--budget-rate-cny-hour', type=float, default=None,
                        help='Explicit current compute rate; 0 only for unbilled local execution')
    parser.add_argument('--budget-max-groups', type=int, default=300)
    parser.add_argument('--budget-max-episodes', type=int, default=1200)
    parser.add_argument('--budget-max-steps', type=int, default=336000)
    parser.add_argument('--budget-reserve-seconds', type=float, default=35)
    parser.add_argument('--require-interaction-accounting', action='store_true')
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    config = None
    if args.budget_root is not None:
        config = dict(root=args.budget_root, reference_path=args.budget_session,
            rate=args.budget_rate_cny_hour, require_interactions=args.require_interaction_accounting,
            limits=dict(max_wall_s=args.budget_hours*3600, max_cost_cny=args.budget_cny,
                max_groups=args.budget_max_groups, max_episodes=args.budget_max_episodes,
                max_steps=args.budget_max_steps, reserve_s=args.budget_reserve_seconds))
    elif args.budget_session is not None:
        parser.error('--budget-session requires --budget-root')
    raise SystemExit(run_job(command, args.output, args.timeout_hours, budget_config=config))

if __name__ == "__main__":
    main()
