"""FastAPI service exposing POST /answer."""
import os
import threading
from functools import lru_cache
from typing import Callable

from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
MAX_INPUT_TOKENS = 4096
# Must match the training notebook.
SYSTEM = (
    "Answer the Amharic question using only the passage. "
    "Reply with the shortest exact phrase copied from the passage, and nothing else."
)

app = FastAPI(title="Amharic Question Answering")
_lock = threading.Lock()


class Question(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    context: str = Field(min_length=1, max_length=20000)
    question: str = Field(min_length=1, max_length=1000)


class Answer(BaseModel):
    answer: str


@lru_cache(maxsize=1)
def load_model():
    """Load once, on the first request. ADAPTER_PATH points to the saved LoRA adapter."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL)
    cuda = torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16 if cuda else torch.float32
    )
    adapter = os.getenv("ADAPTER_PATH")
    if adapter:
        if not os.path.isfile(os.path.join(adapter, "adapter_config.json")):
            raise RuntimeError(f"No adapter found at ADAPTER_PATH={adapter}")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model.to("cuda" if cuda else "cpu").eval()


def generate(context: str, question: str) -> str:
    import torch

    with _lock:
        tokenizer, model = load_model()
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"ምንባብ፦ {context}\n\nጥያቄ፦ {question}"},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        x = tokenizer(text, add_special_tokens=False, return_tensors="pt").input_ids
        if x.shape[1] > MAX_INPUT_TOKENS:
            raise HTTPException(422, "Passage and question are too long")
        x = x.to(model.device)
        with torch.no_grad():
            out = model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                max_new_tokens=64,
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id,
            )
        return tokenizer.decode(out[0, x.shape[1]:], skip_special_tokens=True).strip()


def get_generator() -> Callable[[str, str], str]:
    return generate


@app.get("/health")
def health():
    return {"status": "ok", "adapter": bool(os.getenv("ADAPTER_PATH"))}


@app.post("/answer", response_model=Answer)
def answer(body: Question, generator=Depends(get_generator)):
    return Answer(answer=generator(body.context, body.question))
