# api_server.py — FastAPI-сервер для дообученной модели (Qwen/Qwen2 + LoRA, Siamese)
import gc
import torch
from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

# ────────────────────────────────────────────────────────────────
# 1. Параметры модели
# ────────────────────────────────────────────────────────────────
BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_PATH  = "../lab2/lora_adapter_siamese"
MAX_NEW    = 200

INSTRUCTION_FORMAT = "### Instruction:\n{prompt}\n\n### Response:\n"

# ────────────────────────────────────────────────────────────────
# 2. Глобальная загрузка модели (выполняется один раз при старте)
# ────────────────────────────────────────────────────────────────
print("[INFO] Загрузка токенизатора …")
bnb_cfg = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print("[INFO] Загрузка базовой модели (4-bit) …")
_base = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=bnb_cfg,
    device_map="auto",
    trust_remote_code=True,
)

print("[INFO] Применение LoRA-адаптера …")
model = PeftModel.from_pretrained(_base, LORA_PATH)
for name, p in model.named_parameters():
    if "lora" in name.lower() and p.dtype == torch.float32:
        p.data = p.data.to(torch.float16)
model.eval()
print("[INFO] Модель успешно загружена и готова к запросам.")

# ────────────────────────────────────────────────────────────────
# 3. Инициализация FastAPI
# ────────────────────────────────────────────────────────────────
app = FastAPI(title="AI Ethics Chat API", version="1.0")
app.mount("/static", StaticFiles(directory="static"), name="static")

# ────────────────────────────────────────────────────────────────
# 4. Pydantic-модели (валидация JSON)
# ────────────────────────────────────────────────────────────────
class ChatMessage(BaseModel):
    user: str
    bot: str

class ChatRequest(BaseModel):
    message: str
    history: list[ChatMessage] = []

class ChatResponse(BaseModel):
    response: str

# ────────────────────────────────────────────────────────────────
# 5. Вспомогательные функции
# ────────────────────────────────────────────────────────────────
def build_prompt(message: str, history: list[ChatMessage]) -> str:
    parts = []
    for turn in history[-5:]:
        parts.append(f"### Instruction:\n{turn.user}\n\n### Response:\n{turn.bot}")
    parts.append(INSTRUCTION_FORMAT.format(prompt=message))
    return "\n\n".join(parts)

# ────────────────────────────────────────────────────────────────
# 6. Маршруты
# ────────────────────────────────────────────────────────────────
@app.get("/")
async def read_root():
    return FileResponse("static/index.html")

@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    try:
        prompt = build_prompt(request.message, request.history)
        inputs = tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=900,
        ).to("cuda")

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                max_new_tokens=MAX_NEW,
                do_sample=True,
                temperature=0.3,
                top_p=0.85,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                pad_token_id=tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        new_tokens = outputs[0][inputs["input_ids"].shape[1]:]
        response = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        if not response:
            response = "[Модель не смогла сформулировать ответ]"

        return ChatResponse(response=response)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Ошибка инференса: {str(e)}")

# ────────────────────────────────────────────────────────────────
# 7. Точка входа
# ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
