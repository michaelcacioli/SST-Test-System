import torch
from simuleval.agents import SpeechToTextAgent
from simuleval.agents.agent import AgentStates
import nemo.collections.asr as nemo_asr
import numpy as np


class SSTAgentASROnly(SpeechToTextAgent):
    def __init__(self, args):
        super().__init__(args)
        
        # load asr model - nvidia parakeet for english speech recognition
        print("loading asr model (this may take a few minutes on first run)...")
        print("downloading/loading nvidia/parakeet-tdt-0.6b-v2...")
        
        try:
            # flush output to see progress
            import sys
            sys.stdout.flush()
            
            self.asr_model = nemo_asr.models.EncDecCTCModel.from_pretrained("nvidia/parakeet-tdt-0.6b-v2")
            sys.stdout.flush()
            print("model downloaded, initializing...")
            self.asr_model.eval()
            sys.stdout.flush()
            
            # move to gpu if available, use half precision to save memory
            if torch.cuda.is_available():
                print(f"using gpu: {torch.cuda.get_device_name(0)}")
                self.asr_model = self.asr_model.cuda()
                # try half precision for faster inference and less memory
                try:
                    self.asr_model = self.asr_model.half()
                    print("using fp16 precision")
                except:
                    print("using fp32 precision")
            else:
                print("using cpu (will be slow)")
            
            print("asr model loaded successfully")
        except Exception as e:
            print(f"error loading model: {e}")
            print("this might be due to:")
            print("  - slow internet (model downloading)")
            print("  - insufficient gpu memory")
            print("  - missing dependencies")
            raise
        
        # buffer to accumulate audio chunks
        self.audio_buffer = []
        self.sample_rate = 16000
    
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
        
        # decide if we should output transcription
        # simple wait-k: wait for k chunks or until source finished
        k = 3  # wait for 3 chunks before first output
        should_transcribe = False
        
        if states.source_finished:
            # source done, transcribe everything
            should_transcribe = True
        elif len(self.audio_buffer) >= k:
            # have enough chunks, can transcribe
            should_transcribe = True
        
        if should_transcribe and len(self.audio_buffer) > 0:
            # combine all audio chunks
            audio_array = np.concatenate(self.audio_buffer)
            
            # make sure it's mono (single channel)
            if len(audio_array.shape) > 1:
                audio_array = audio_array.mean(axis=0)
            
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
                    
                    # clear buffer since we processed it
                    self.audio_buffer = []
                    
                    return english_text, states
        
        # not ready to output yet
        return None, states

