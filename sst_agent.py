import torch
import torchaudio
from simuleval.agents import SpeechToTextAgent
from simuleval.agents.agent import AgentStates
from simuleval.agents.actions import WriteAction, ReadAction
from simuleval.utils import entrypoint
from transformers import AutoModelForCausalLM, AutoTokenizer
import nemo.collections.asr as nemo_asr
import numpy as np


@entrypoint
class SSTAgent(SpeechToTextAgent):
    def __init__(self, args):
        super().__init__(args)
        
        # load asr model - nvidia parakeet for english speech recognition
        print("loading asr model (this may take a few minutes on first run)...")
        print("downloading/loading nvidia/parakeet-tdt-0.6b-v2...")
        
        try:
            import sys
            sys.stdout.flush()
            
            self.asr_model = nemo_asr.models.EncDecCTCModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
            sys.stdout.flush()
            print("asr model downloaded, initializing...")
            self.asr_model.eval()
            sys.stdout.flush()
            
            # move to gpu if available, use half precision to save memory
            if torch.cuda.is_available():
                print(f"using gpu: {torch.cuda.get_device_name(0)}")
                self.asr_model = self.asr_model.cuda()
                # try half precision for faster inference and less memory
                try:
                    self.asr_model = self.asr_model.half()
                    print("using fp16 precision for asr")
                except:
                    print("using fp32 precision for asr")
            else:
                print("using cpu (will be slow)")
            
            print("asr model loaded successfully")
        except Exception as e:
            print(f"error loading asr model: {e}")
            print("this might be due to:")
            print("  - slow internet (model downloading)")
            print("  - insufficient gpu memory")
            print("  - missing dependencies")
            raise
        
        # load mt model - qwen3 for english to french (no italian or spanish) translation
        print("loading mt model...")
        print("downloading/loading Qwen/Qwen3-0.6B...")
        mt_model_name = "Qwen/Qwen3-0.6B"
        try:
            import sys
            sys.stdout.flush()
            self.mt_tokenizer = AutoTokenizer.from_pretrained(mt_model_name)
            sys.stdout.flush()
            self.mt_model = AutoModelForCausalLM.from_pretrained(mt_model_name)
            sys.stdout.flush()
            print("mt model downloaded")
        except Exception as e:
            print(f"error loading mt model: {e}")
            print("this might be due to:")
            print("  - slow internet (model downloading)")
            print("  - insufficient gpu memory")
            print("  - missing dependencies")
            raise
        
        self.mt_model.eval()
        if torch.cuda.is_available():
            self.mt_model = self.mt_model.cuda()
            # try half precision for mt model too
            try:
                self.mt_model = self.mt_model.half()
                print("using fp16 precision for mt")
            except:
                print("using fp32 precision for mt")
        
        # buffer to accumulate audio chunks
        self.audio_buffer = []
        self.sample_rate = 16000
        
        print("all models loaded successfully")
    
    def reset(self):
        # clear buffer for new sentence
        self.audio_buffer = []
    
    def policy(self, states):
        # collect new audio chunks
        if len(states.source) > len(self.audio_buffer):
            # get new audio data
            new_chunks = states.source[len(self.audio_buffer):]
            for chunk in new_chunks:
                if chunk is not None:
                    if isinstance(chunk, np.ndarray):
                        self.audio_buffer.append(chunk)
                    elif isinstance(chunk, torch.Tensor):
                        self.audio_buffer.append(chunk.cpu().numpy())
        
        # decide if we should output translation
        # simple wait-k: wait for k chunks or until source finished
        k = 3  # wait for 3 chunks before first output
        should_translate = False
        
        if states.source_finished:
            # source done, translate everything
            should_translate = True
        elif len(self.audio_buffer) >= k:
            # have enough chunks, can translate
            should_translate = True
        
        if should_translate and len(self.audio_buffer) > 0:
            # combine all audio chunks
            audio_array = np.concatenate(self.audio_buffer)
            
            # make sure it's mono (single channel)
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=0)
            
            # convert to tensor
            audio_tensor = torch.from_numpy(audio_array).float()
            
            # run asr to get english text
            with torch.no_grad():
                # parakeet expects list of numpy arrays
                # ensure audio is float32 and in right range
                if audio_array.dtype != np.float32:
                    audio_array = audio_array.astype(np.float32)
                # normalize if needed
                if np.abs(audio_array).max() > 1.0:
                    audio_array = audio_array / np.abs(audio_array).max()
                
                audio_list = [audio_array]
                transcriptions = self.asr_model.transcribe(audio_list)
                
                if len(transcriptions) > 0 and transcriptions[0].strip():
                    english_text = transcriptions[0]
                    
                    # translate english to french
                    # format prompt for qwen models
                    prompt = f"Translate the following English text to French:\nEnglish: {english_text}\nFrench:"
                    inputs = self.mt_tokenizer(
                        prompt, 
                        return_tensors="pt", 
                        padding=True, 
                        truncation=True, 
                        max_length=512
                    )
                    
                    if torch.cuda.is_available():
                        inputs = {k: v.cuda() for k, v in inputs.items()}
                    
                    with torch.no_grad():
                        # use greedy decoding for faster inference (or reduce beams on gpu)
                        use_greedy = not torch.cuda.is_available()  # greedy on cpu, beams on gpu
                        if use_greedy:
                            outputs = self.mt_model.generate(
                                **inputs,
                                max_new_tokens=256,
                                do_sample=False,
                                pad_token_id=self.mt_tokenizer.eos_token_id
                            )
                        else:
                            # use fewer beams on gpu for speed
                            outputs = self.mt_model.generate(
                                **inputs,
                                max_new_tokens=256,
                                num_beams=2,  # reduced from 4 for speed
                                early_stopping=True,
                                pad_token_id=self.mt_tokenizer.eos_token_id
                            )
                    
                    # decode only the new tokens (translation part)
                    generated_text = self.mt_tokenizer.decode(outputs[0], skip_special_tokens=True)
                    # extract just the french translation part
                    if "French:" in generated_text:
                        french_text = generated_text.split("French:")[-1].strip()
                    else:
                        french_text = generated_text[len(prompt):].strip()
                    
                    # clear buffer since we processed it
                    self.audio_buffer = []
                    
                    # return write action with the translation
                    return WriteAction(
                        content=french_text,
                        finished=states.source_finished
                    )
        
        # not ready to output yet, keep reading
        return ReadAction()

