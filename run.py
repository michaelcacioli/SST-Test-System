#!/usr/bin/env python3
import subprocess
import sys
import os

# add simuleval to path if it exists locally
if os.path.exists("SimulEval"):
    sys.path.insert(0, os.path.abspath("SimulEval"))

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
    
    # check if simuleval is installed
    try:
        import simuleval
    except ImportError:
        print("error: simuleval not installed")
        print("install it with: cd SimulEval && pip install -e .")
        sys.exit(1)
    
    # check gpu
    try:
        import torch
        if torch.cuda.is_available():
            print(f"gpu available: {torch.cuda.get_device_name(0)}")
            print(f"gpu memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        else:
            print("warning: no gpu detected, will be very slow")
    except:
        pass
    
    # run simuleval
    print(f"\nrunning evaluation...")
    print(f"source: {SOURCE_DIR}")
    print(f"agent: {AGENT}")
    print(f"output: {OUTPUT_DIR}")
    print("note: model loading may take 2-5 minutes on first run\n")
    
    # try simuleval command, fallback to python module
    cmd = ["simuleval", "--source", SOURCE_DIR, "--agent", AGENT, "--output", OUTPUT_DIR]
    result = subprocess.run(cmd, check=False)
    
    if result.returncode != 0:
        # fallback to python module
        cmd = [sys.executable, "-m", "simuleval.cli", "--source", SOURCE_DIR, "--agent", AGENT, "--output", OUTPUT_DIR]
        result = subprocess.run(cmd, check=False)
    
    if result.returncode == 0:
        print(f"\nevaluation complete! results in: {OUTPUT_DIR}")
    else:
        print("evaluation failed")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()

