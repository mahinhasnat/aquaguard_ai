#!/usr/bin/env bash
# Full pipeline: features -> train. Add --demo to generate synthetic data first (testing only).
set -e; cd "$(dirname "$0")/src"
[ "$1" = "--demo" ] && python generate_demo_data.py
python features.py && python train.py
echo "Done. Launch dashboard: cd .. && streamlit run app.py"
