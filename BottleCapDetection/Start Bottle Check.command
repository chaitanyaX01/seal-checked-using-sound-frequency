#!/bin/bash
cd "$(dirname "$0")"
source .venv/bin/activate
python run_bottle_check.py ${1:-0}
