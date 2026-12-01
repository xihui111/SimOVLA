#!/usr/bin/env python3
"""Hold exec until the independent budget watchdog has been launched."""
import os
import sys

gate = int(sys.argv[1])
command = sys.argv[2:]
try:
    admitted = os.read(gate, 1) == b'G'
finally:
    os.close(gate)
if not admitted or not command:
    raise SystemExit(125)
os.execvpe(command[0], command, os.environ)
