"""Small local SLM server. Install torch, transformers, bitsandbytes, FastAPI, uvicorn.
Requires an available GPU and enough VRAM alongside MiroThinker.
"""
import os
import threading
import time
from typing import Literal
import json
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

MODEL = os.getenv('MIRO_SLM_HF_MODEL', 'Qwen/Qwen2.5-1.5B-Instruct')
ID = os.getenv('MIRO_ASYNC_SLM_MODEL', 'local-slm-1.5b')
DEVICE = os.getenv('MIRO_SLM_DEVICE', 'cuda:0')

tokenizer = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(
    MODEL, device_map={'': DEVICE},
    quantization_config=BitsAndBytesConfig(load_in_4bit=True),
    torch_dtype=torch.float16,
).eval()
lock = threading.Lock()
app = FastAPI()

class Msg(BaseModel):
    role: str
    content: str
class Completion(BaseModel):
    model: str
    messages: list[Msg]
    max_tokens: int = Field(default=384, ge=1, le=1024)
    temperature: float = 0
    stream: Literal[False] = False
    response_format: dict | None = None
    structured_outputs: dict | None = None
    guided_json: dict | None = None

@app.get('/v1/models')
def models():
    return {'object':'list','data':[{'id':ID,'object':'model'}]}

@app.post('/v1/chat/completions')
def completions(req: Completion):
    if req.model != ID:
        raise HTTPException(404, 'Unknown model')
    prepared = [{'role':x.role,'content':x.content} for x in req.messages]
    prompt = tokenizer.apply_chat_template(prepared, tokenize=False, add_generation_prompt=True)
    tokens = tokenizer(prompt, return_tensors='pt').to(model.device)
    # Reject ambiguous contracts rather than pretending to enforce them.
    formats = [
        req.response_format is not None,
        req.structured_outputs is not None,
        req.guided_json is not None,
    ]
    if sum(formats) > 1:
        raise HTTPException(422, 'Specify only one structured-output interface')

    schema = None
    if req.response_format is not None:
        fmt = req.response_format
        if fmt.get('type') != 'json_schema':
            raise HTTPException(422, 'Only response_format.type=json_schema is supported')
        schema = (fmt.get('json_schema') or {}).get('schema')
    elif req.structured_outputs is not None:
        schema = req.structured_outputs.get('json')
    elif req.guided_json is not None:
        schema = req.guided_json

    generation_kwargs = {}
    if schema is not None:
        if not isinstance(schema, dict):
            raise HTTPException(422, 'JSON schema must be an object')
        # The server runs plain transformers, not vLLM. Constrain allowed
        # tokens at every decoding step using LM Format Enforcer.
        try:
            from lmformatenforcer import JsonSchemaParser
            from lmformatenforcer.integrations.transformers import (
                build_transformers_prefix_allowed_tokens_fn,
            )
            import jsonschema
            jsonschema.Draft7Validator.check_schema(schema)
            generation_kwargs['prefix_allowed_tokens_fn'] = (
                build_transformers_prefix_allowed_tokens_fn(
                    tokenizer, JsonSchemaParser(schema)
                )
            )
        except ImportError as exc:
            raise HTTPException(
                503,
                'Structured generation requires lm-format-enforcer and jsonschema'
            ) from exc
        except Exception as exc:
            raise HTTPException(422, f'Invalid structured-output schema: {exc}') from exc
    elif any(formats):
        raise HTTPException(422, 'Missing JSON schema in structured-output request')

    with lock, torch.inference_mode():
        generated = model.generate(**tokens, max_new_tokens=req.max_tokens,
            do_sample=False, pad_token_id=tokenizer.eos_token_id,
            **generation_kwargs)
    completion = generated[0][tokens['input_ids'].shape[-1]:]
    text = tokenizer.decode(completion, skip_special_tokens=True)
    finish = 'length' if len(completion) >= req.max_tokens else 'stop'
    if schema is not None:
        if finish == 'length':
            raise HTTPException(422, 'Structured generation reached max_tokens')
        try:
            jsonschema.validate(json.loads(text), schema)
        except (ValueError, json.JSONDecodeError, jsonschema.ValidationError) as exc:
            raise HTTPException(
                422, f'Structured generation did not satisfy schema: {exc}'
            ) from exc
    return {'id':'slm-'+str(int(time.time()*1000)), 'object':'chat.completion',
        'model':ID, 'choices':[{'index':0, 'finish_reason':finish,
                                'message':{'role':'assistant','content':text}}],
        'usage':{'prompt_tokens':int(tokens['input_ids'].shape[-1]),
                 'completion_tokens':int(len(completion)),
                 'total_tokens':int(tokens['input_ids'].shape[-1]+len(completion))}}

if __name__=='__main__':
    import uvicorn
    uvicorn.run(app,host='127.0.0.1',port=int(os.getenv('MIRO_SLM_PORT','61003')))
