import uvicorn
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from typing import List, Optional

import os
import torch

from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

os.environ['CUDA_VISIBLE_DEVICES'] = "0,1,2,3,4,5,6,7,8"

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

if not os.path.exists("frontend"):
    os.makedirs("frontend")

app.mount("/static", StaticFiles(directory="frontend"), name="static")

@app.get("/")
async def root():
    return FileResponse("frontend/index.html")


class Query(BaseModel):
    text: str
    images: Optional[List[str]] = None
    videos: Optional[List[str]] = None


model_path = "/data7/chenhuangwei/checkpoints/Qwen/Qwen2.5-VL-32B-Instruct"

model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
    model_path,
    torch_dtype="auto",
    device_map="auto",
)
processor = AutoProcessor.from_pretrained(model_path)


@app.post("/chat/")
async def chat(query: Query):
    content = []
    if query.images:
        for url in query.images:
            content.append({"type": "image", "image": url})
    if query.videos:
        for url in query.videos:
            content.append({"type": "video", "video": url})
    content.append({"type": "text", "text": query.text})

    messages = [{"role": "user", "content": content}]

    chat_text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs = process_vision_info(messages)

    inputs = processor(
        text=[chat_text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    generated_ids = model.generate(
        **inputs,
        do_sample=False,
        temperature=0.1,
        repetition_penalty=1.0,
        max_new_tokens=1024,
    )

    generated_ids_trimmed = [
        out_ids[len(in_ids):] for in_ids, out_ids in zip(inputs["input_ids"], generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False
    )

    return {"result": output_text[0] if output_text else ""}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
