# SST-Test-System

simultaneous speech-to-text translation system

## setup

```powershell
# install dependencies
pip install -r requirements.txt

# install simuleval
git clone https://github.com/facebookresearch/SimulEval.git
cd SimulEval
pip install -e .
cd ..
```

## run

```powershell
python run.py
```

this runs full sst evaluation (asr + translation) on the iwslt dataset (english -> french). results go to `./results`

## files

- `sst_agent.py` - agent with asr + translation
- `sst_agent_asr_only.py` - agent with asr only (no translation)
- `run.py` - simple wrapper to run evaluation
- `requirements.txt` - dependencies
