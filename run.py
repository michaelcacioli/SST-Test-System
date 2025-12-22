#!/usr/bin/env python3
import subprocess
import sys
import os

# add simuleval to path if it exists locally
if os.path.exists("SimulEval"):
    sys.path.insert(0, os.path.abspath("SimulEval"))

# default paths
SOURCE_FILE = "iwslt_source_list.txt"  # file listing audio files
AGENT = "sst_agent.py"  # full sst agent with asr + translation
OUTPUT_DIR = "./results"

def main():
    # check if source file exists, create it if needed
    if not os.path.exists(SOURCE_FILE):
        print(f"creating source file list: {SOURCE_FILE}")
        source_dir = "iwslt_dataset/2/acl_6060/dev/segmented_wavs/gold"
        if not os.path.exists(source_dir):
            print(f"error: source directory not found: {source_dir}")
            print("make sure dataset is extracted")
            sys.exit(1)
        # create file listing all wav files
        import subprocess as sp
        result = sp.run(
            ["find", source_dir, "-name", "*.wav"],
            capture_output=True,
            text=True
        )
        if result.returncode != 0:
            print("error: failed to find audio files")
            sys.exit(1)
        wav_files = sorted(result.stdout.strip().split('\n'))
        with open(SOURCE_FILE, 'w') as f:
            f.write('\n'.join(wav_files))
        print(f"created {SOURCE_FILE} with {len(wav_files)} audio files")
    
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
    
        # use existing target list if present; otherwise create it from French refs
    target_file = "iwslt_target_list.txt"
    french_text_file = "iwslt_dataset/2/acl_6060/dev/text/txt/ACL.6060.dev.en-xx.fr.txt"

    if not os.path.exists(target_file):
        if os.path.exists(french_text_file):
            with open(french_text_file, "r") as f:
                french_lines = [line.strip() for line in f.readlines()]
            with open(SOURCE_FILE, "r") as f:
                source_lines = [line.strip() for line in f.readlines()]
            n = len(source_lines)
            if len(french_lines) < n:
                french_lines = french_lines + [""] * (n - len(french_lines))
            else:
                french_lines = french_lines[:n]
            with open(target_file, "w") as f:
                f.write("\n".join(french_lines))
            print(f"created {target_file} from french references ({n} lines)")
        else:
            with open(SOURCE_FILE, "r") as f:
                num_files = len(f.readlines())
            with open(target_file, "w") as f:
                f.write("\n".join([""] * num_files))
            print(f"note: no french reference file found, created empty target file (quality metrics will be skipped)")
    else:
        print(f"using existing target file: {target_file}")


        
    if os.path.exists(french_text_file):
        # create target list file from french text
        with open(french_text_file, 'r') as f:
            french_lines = [line.strip() for line in f.readlines()]
        with open(target_file, 'w') as f:
            f.write('\n'.join(french_lines))
        print(f"found french reference file, created: {target_file}")
    else:
        # create empty target file (simuleval requires it, but we'll skip quality metrics)
        with open(SOURCE_FILE, 'r') as f:
            num_files = len(f.readlines())
        with open(target_file, 'w') as f:
            f.write('\n'.join([''] * num_files))
        print(f"note: no french reference file found, created empty target file (quality metrics will be skipped)")
    
    # run simuleval
    print(f"\nrunning evaluation...")
    print(f"source: {SOURCE_FILE}")
    print(f"target: {target_file}")
    print(f"agent: {AGENT}")
    print(f"output: {OUTPUT_DIR}")
    print("note: model loading may take 2-5 minutes on first run\n")
    
    # try simuleval command, fallback to python module
    cmd = ["simuleval", "--source", SOURCE_FILE, "--target", target_file, "--agent", AGENT, "--output", OUTPUT_DIR]
    result = subprocess.run(cmd, check=False)
    
    if result.returncode != 0:
        # fallback to python module
        cmd = [sys.executable, "-m", "simuleval.cli", "--source", SOURCE_FILE, "--target", target_file, "--agent", AGENT, "--output", OUTPUT_DIR]
        result = subprocess.run(cmd, check=False)
    
    if result.returncode == 0:
        print(f"\nevaluation complete! results in: {OUTPUT_DIR}")
    else:
        print("evaluation failed")
        sys.exit(result.returncode)

if __name__ == "__main__":
    main()

