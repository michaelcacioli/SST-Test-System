import torch
import torchaudio
from simuleval.agents import SpeechToTextAgent
from simuleval.agents.agent import AgentStates
from transformers import AutoModelForCausalLM, AutoTokenizer
import nemo.collections.asr as nemo_asr
import numpy as np


class SSTAgent(SpeechToTextAgent):
    def __init__(self, args):
        super().__init__(args)
        
        # load asr model - nvidia parakeet for english speech recognition
        print("loading asr model...")
        self.asr_model = nemo_asr.models.EncDecCTCModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
        self.asr_model.eval()
        if torch.cuda.is_available():
            self.asr_model = self.asr_model.cuda()
        
        # load mt model - qwen for english to spanish translation
        print("loading mt model...")
        # try qwen3-0.6b first, fallback to qwen2.5 if not available
        mt_model_name = "Qwen/Qwen3-0.6B"
        try:
            self.mt_tokenizer = AutoTokenizer.from_pretrained(mt_model_name)
            self.mt_model = AutoModelForCausalLM.from_pretrained(mt_model_name)
        except:
            # fallback if qwen3 doesn't exist
            print(f"qwen3-0.6b not found, trying qwen2.5-0.5b...")
            mt_model_name = "Qwen/Qwen2.5-0.5B-Instruct"
            self.mt_tokenizer = AutoTokenizer.from_pretrained(mt_model_name)
            self.mt_model = AutoModelForCausalLM.from_pretrained(mt_model_name)
        
        self.mt_model.eval()
        if torch.cuda.is_available():
            self.mt_model = self.mt_model.cuda()
        
        # buffer to accumulate audio chunks
        self.audio_buffer = []
        self.sample_rate = 16000
        
        print("models loaded")
    
    def reset(self):
        # clear buffer for new sentence
        self.audio_buffer = []
        return AgentStates()
    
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
                audio_list = [audio_array]
                transcriptions = self.asr_model.transcribe(audio_list)
                
                if len(transcriptions) > 0 and transcriptions[0].strip():
                    english_text = transcriptions[0]
                    
                    # translate english to spanish
                    # format prompt for qwen models
                    prompt = f"Translate the following English text to Spanish:\nEnglish: {english_text}\nSpanish:"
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
                        outputs = self.mt_model.generate(
                            **inputs,
                            max_new_tokens=256,
                            num_beams=4,
                            early_stopping=True,
                            pad_token_id=self.mt_tokenizer.eos_token_id
                        )
                    
                    # decode only the new tokens (translation part)
                    generated_text = self.mt_tokenizer.decode(outputs[0], skip_special_tokens=True)
                    # extract just the spanish translation part
                    if "Spanish:" in generated_text:
                        spanish_text = generated_text.split("Spanish:")[-1].strip()
                    else:
                        spanish_text = generated_text[len(prompt):].strip()
                    
                    # clear buffer since we processed it
                    self.audio_buffer = []
                    
                    return spanish_text, states
        
        # not ready to output yet
        return None, states

