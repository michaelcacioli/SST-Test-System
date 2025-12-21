#!/usr/bin/env python3
import subprocess
import sys
import os

# default paths
SOURCE_DIR = "iwslt_dataset/2/acl_6060/dev/segmented_wavs/gold"
AGENT = "sst_agent_asr_only.py"
OUTPUT_DIR = "./results"

def main():
    # check if source directory exists
    if not os.path.exists(SOURCE_DIR):
        print(f"error: source directory not found: {SOURCE_DIR}")
        print("make sure dataset is extracted")
        sys.exit(1)
    
    # check if agent exists
    if not os.path.exists(AGENT):
        print(f"error: agent file not found: {AGENT}")
        sys.exit(1)
    
    # create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # run simuleval using python module
    print(f"running evaluation...")
    print(f"source: {SOURCE_DIR}")
    print(f"agent: {AGENT}")
    print(f"output: {OUTPUT_DIR}")
    
    # use python -m simuleval.cli since simuleval command might not be in path
    cmd = [
        sys.executable, "-m", "simuleval.cli",
        "--source", SOURCE_DIR,
        "--agent", AGENT,
        "--output", OUTPUT_DIR
    ]
    
    result = subprocess.run(cmd, check=False)
    
    if result.returncode == 0:
        print(f"\nevaluation complete! results in: {OUTPUT_DIR}")
    else:
        print("evaluation failed")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()

