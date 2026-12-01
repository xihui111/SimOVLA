#!/usr/bin/env python3
"""Read policy-interaction accounting without importing Torch or a simulator."""
import argparse
import importlib.util
import json
from pathlib import Path

# Package __init__ imports Torch; this reader deliberately loads only the
# stdlib accounting module so /usr/bin/python3 can inspect a journal offline.
source = Path(__file__).resolve().parents[1]/'src/flowvla_rl/interaction_accounting.py'
spec = importlib.util.spec_from_file_location('_interaction_reader', source)
accounting = importlib.util.module_from_spec(spec)
spec.loader.exec_module(accounting)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('journal', help='The logical-run interaction JSONL journal')
    args = parser.parse_args()
    print(json.dumps(accounting.summarize_interactions(args.journal), indent=2))

if __name__ == '__main__':
    main()
