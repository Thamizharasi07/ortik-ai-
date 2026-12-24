import json
import queue
import sys
import threading
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import torch
from transformers import TextStreamer

from ortik import modelio
from ortik.conversation import build_prompt_ids

DEFAULT_SAMPLING = {
    "temperature": 0.8,
    "top_p": 0.9,
    "max_new_tokens": 64,
    "repetition_penalty": 1.1,
    "no_repeat_ngram_size": 2,
}


class _QueueStreamer(TextStreamer):
    def __init__(self, tokenizer, chunk_queue):
        super().__init__(tokenizer, skip_prompt=True, skip_special_tokens=True)
        self._chunk_queue = chunk_queue

    def on_finalized_text(self, text, stream_end=False):
        self._chunk_queue.put(text)


class ConversationEngine:
    def __init__(self, model_path=None, base_model=None, models_root=None, sampling=None, max_length=512):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.models_root = Path(models_root) if models_root else REPO_ROOT / "models"
        self.history = []
        self.sampling = {**DEFAULT_SAMPLING, **(sampling or {})}

        adapter_dir = None
        merged_dir = None
        if model_path is not None:
            version_dir = Path(model_path)
            if (version_dir / "merged").exists():
                merged_dir = version_dir / "merged"
            elif (version_dir / "adapter").exists():
                adapter_dir = version_dir / "adapter"
            else:
                merged_dir = version_dir
        elif base_model is None:
            version_dir = modelio.resolve_version(self.models_root, "current")
            if (version_dir / "merged").exists():
                merged_dir = version_dir / "merged"
            elif (version_dir / "adapter").exists():
                adapter_dir = version_dir / "adapter"
            else:
                merged_dir = version_dir

        cache_dir = str(self.models_root / "base")
        if merged_dir is not None:
            self.base_model_name = self._read_base_model(version_dir)
            model_source = str(merged_dir)
            tokenizer_source = str(merged_dir)
            self.model = AutoModelForCausalLM.from_pretrained(model_source, cache_dir=cache_dir)
        else:
            if adapter_dir is not None:
                record_file = version_dir / "version.json"
                record = json.loads(record_file.read_text()) if record_file.exists() else {}
                self.base_model_name = base_model or record.get("base_model")
                if not self.base_model_name:
                    raise ValueError("base_model is required when loading an adapter without version.json")
                base = AutoModelForCausalLM.from_pretrained(self.base_model_name, cache_dir=cache_dir)
                from peft import PeftModel

                self.model = PeftModel.from_pretrained(base, str(adapter_dir))
            else:
                self.base_model_name = base_model
                self.model = AutoModelForCausalLM.from_pretrained(base_model, cache_dir=cache_dir)
            tokenizer_source = str(adapter_dir) if adapter_dir is not None else base_model

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if self.device == "cuda":
            self.model.to(torch.float16)
        self.model.to(self.device)
        self.model.eval()
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, cache_dir=cache_dir)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        max_positions = getattr(self.model.config, "max_position_embeddings", 2048) or 2048
        self.max_length = max(64, min(max_length, max_positions - self.sampling["max_new_tokens"] - 8))

    @staticmethod
    def _read_base_model(version_dir):
        record_file = Path(version_dir) / "version.json"
        if record_file.exists():
            return json.loads(record_file.read_text()).get("base_model")
        return None

    def reset(self):
        self.history = []

    def _generate(self, prompt_ids, streamer=None):
        sampling = self.sampling
        inputs = torch.tensor([prompt_ids], dtype=torch.long).to(self.device)
        with torch.no_grad():
            output = self.model.generate(
                inputs,
                max_new_tokens=sampling["max_new_tokens"],
                do_sample=True,
                temperature=sampling["temperature"],
                top_p=sampling["top_p"],
                repetition_penalty=sampling["repetition_penalty"],
                no_repeat_ngram_size=sampling["no_repeat_ngram_size"],
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                streamer=streamer,
            )
        new_ids = output[0][len(prompt_ids):]
        return self.tokenizer.decode(new_ids, skip_special_tokens=True)

    def chat(self, user_message, stream=False):
        messages = self.history + [{"role": "user", "content": user_message}]
        prompt_ids = build_prompt_ids(messages, self.base_model_name, self.tokenizer, self.max_length)
        if not stream:
            response = self._generate(prompt_ids)
            self.history = messages + [{"role": "assistant", "content": response}]
            return response
        return self._chat_stream(messages, prompt_ids)

    def _chat_stream(self, messages, prompt_ids):
        chunk_queue = queue.Queue()
        streamer = _QueueStreamer(self.tokenizer, chunk_queue)

        def run():
            try:
                self._generate(prompt_ids, streamer=streamer)
            except Exception as error:
                chunk_queue.put(error)
            finally:
                chunk_queue.put(None)

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        chunks = []
        while True:
            chunk = chunk_queue.get()
            if chunk is None:
                break
            if isinstance(chunk, Exception):
                raise chunk
            chunks.append(chunk)
            yield chunk
        thread.join()
        response = "".join(chunks)
        self.history = messages + [{"role": "assistant", "content": response}]

    def chat_blocking_stream(self, user_message):
        return "".join(self.chat(user_message, stream=True))
