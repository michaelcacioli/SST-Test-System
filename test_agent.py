#!/usr/bin/env python3
# quick test to see if model loads
import torch
import nemo.collections.asr as nemo_asr
import sys

print("testing model loading...")
print(f"pytorch version: {torch.__version__}")
print(f"cuda available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"gpu: {torch.cuda.get_device_name(0)}")
    print(f"gpu memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

print("\nloading parakeet model (this may take 2-5 minutes on first run)...")
print("if this hangs, the model is downloading...")

try:
    model = nemo_asr.models.EncDecCTCModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
    print("model downloaded successfully")
    
    model.eval()
    if torch.cuda.is_available():
        model = model.cuda()
        print("model moved to gpu")
        try:
            model = model.half()
            print("using fp16")
        except:
            print("using fp32")
    
    print("\nmodel loaded successfully!")
    print("you can now run the evaluation")
    
except Exception as e:
    print(f"\nerror: {e}")
    print("\ntrying smaller model...")
    try:
        # try a smaller model
        model = nemo_asr.models.EncDecCTCModel.from_pretrained("nvidia/stt_en_conformer_ctc_small")
        print("smaller model loaded successfully")
    except Exception as e2:
        print(f"smaller model also failed: {e2}")
        sys.exit(1)

