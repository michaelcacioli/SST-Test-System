# Setup for Google Colab GPU

## Quick Start

1. Go to https://colab.research.google.com/
2. Create new notebook
3. Enable GPU: Runtime → Change runtime type → GPU (T4 or better)
4. Run these cells:

```python
# Cell 1: Install dependencies
!git clone https://github.com/facebookresearch/SimulEval.git
!cd SimulEval && pip install -e .
!pip install torch torchaudio transformers nemo-toolkit[asr] soundfile numpy pandas pyyaml sacrebleu tornado tqdm matplotlib

# Cell 2: Upload your project files
# Use Colab's file upload or git clone your repo
# Upload: sst_agent.py, run.py, requirements.txt, iwslt_source_list.txt, iwslt_target_list.txt

# Cell 3: Upload dataset (or download it)
# Option A: Upload the extracted iwslt_dataset folder
# Option B: Download and extract:
# !wget https://aclanthology.org/attachments/2023.iwslt-1.2.dataset.zip
# !unzip 2023.iwslt-1.2.dataset.zip
# !mv 2 iwslt_dataset/2

# Cell 4: Run evaluation
!python run.py
```

## Notes
- Colab gives you ~15GB RAM and T4 GPU (16GB VRAM) - should be enough
- Free tier has time limits (~12 hours max session)
- Models will download automatically on first run

