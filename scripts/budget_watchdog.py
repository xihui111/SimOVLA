#!/usr/bin/env python3
"""Independent CPU watchdog: deadline or parent-pipe EOF stops the job group."""
import argparse
import os
import select
import signal
import time
from resource_budget import durable_json


def stop(pgid, grace):
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except ProcessLookupError:
            return
        if sig == signal.SIGKILL:
            return
        deadline = time.monotonic()+grace
        while time.monotonic() < deadline:
            try:
                os.killpg(pgid, 0)
            except ProcessLookupError:
                return
            time.sleep(.01)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent-fd', type=int, required=True)
    parser.add_argument('--pgid', type=int, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    parser.add_argument('--reason', required=True)
    parser.add_argument('--grace', type=float, required=True)
    parser.add_argument('--stop-file', required=True)
    parser.add_argument('--ready-file', required=True)
    args = parser.parse_args()
    if args.pgid <= 1 or args.pgid == os.getpgrp() or args.grace < 0:
        raise ValueError('Invalid watchdog process group/grace')
    durable_json(args.ready_file, dict(watchdog_pid=os.getpid(), supervised_pgid=args.pgid))
    while True:
        remaining = args.deadline-time.monotonic()
        if remaining <= 0:
            reason = args.reason
            break
        ready, _, _ = select.select([args.parent_fd], [], [], min(.05, remaining))
        if ready:
            message = os.read(args.parent_fd, 1)
            if message == b'D':
                return
            if message == b'':
                reason = 'supervisor_lost'
                break
    # Termination must not depend on a writable/healthy log filesystem.
    stop(args.pgid, args.grace)
    durable_json(args.stop_file, dict(reason=reason, watchdog_pid=os.getpid()))


if __name__ == '__main__':
    main()
