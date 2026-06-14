import argparse
import time
import uuid
from typing import Any, Dict, List, Optional

import torch
from fastapi import FastAPI
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer


class GenerateRequest(BaseModel):
    prompt: str
    max_new_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    repetition_penalty: float = 1.05
    chat: bool = True


class ChatMessage(BaseModel):
    role: str
    content: str


class ChatCompletionRequest(BaseModel):
    model: Optional[str] = None
    messages: List[ChatMessage]
    max_tokens: int = 512
    temperature: float = 0.7
    top_p: float = 0.8
    repetition_penalty: float = 1.05
    stream: bool = False


app = FastAPI()
tokenizer = None
model = None
model_name = "Qwen2.5-7B-Instruct"


def build_inputs(messages_or_prompt: Any, chat: bool) -> Dict[str, torch.Tensor]:
    if chat:
        if isinstance(messages_or_prompt, str):
            messages = [{"role": "user", "content": messages_or_prompt}]
        else:
            messages = messages_or_prompt
        text = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )
    else:
        text = messages_or_prompt
    inputs = tokenizer([text], return_tensors="pt")
    return {key: value.to(model.device) for key, value in inputs.items()}


def generate_text(inputs: Dict[str, torch.Tensor], max_new_tokens: int, temperature: float, top_p: float, repetition_penalty: float) -> str:
    do_sample = temperature > 0
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=do_sample,
            temperature=temperature if do_sample else None,
            top_p=top_p if do_sample else None,
            repetition_penalty=repetition_penalty,
            pad_token_id=tokenizer.eos_token_id,
        )
    generated_ids = output_ids[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


@app.get("/health")
def health() -> Dict[str, Any]:
    return {
        "status": "ok" if model is not None else "loading",
        "model": model_name,
        "device_map": getattr(model, "hf_device_map", None) if model is not None else None,
    }


@app.post("/generate")
def generate(request: GenerateRequest) -> Dict[str, str]:
    inputs = build_inputs(request.prompt, request.chat)
    text = generate_text(
        inputs,
        request.max_new_tokens,
        request.temperature,
        request.top_p,
        request.repetition_penalty,
    )
    return {"text": text}


@app.post("/v1/chat/completions")
def chat_completions(request: ChatCompletionRequest) -> Dict[str, Any]:
    if request.stream:
        raise ValueError("stream=true is not supported by this lightweight server")
    messages = [message.dict() for message in request.messages]
    inputs = build_inputs(messages, True)
    text = generate_text(
        inputs,
        request.max_tokens,
        request.temperature,
        request.top_p,
        request.repetition_penalty,
    )
    now = int(time.time())
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": now,
        "model": request.model or model_name,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": text},
                "finish_reason": "stop",
            }
        ],
    }


def load_model(model_path: str) -> None:
    global tokenizer, model
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.float16,
        device_map="balanced",
        max_memory={0: "20GiB", 1: "20GiB"},
        local_files_only=True,
        trust_remote_code=True,
    )
    model.eval()
    print("Loaded model with device map:", getattr(model, "hf_device_map", None), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", default="/data/shengkang/.virtualenvs/Qwen2.5-7B-Instruct")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()

    load_model(args.model_path)

    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port)
