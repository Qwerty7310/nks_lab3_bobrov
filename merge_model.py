# merge_model.py — Слияние LoRA-адаптера с базовой моделью для oobabooga
# Запускать один раз: python merge_model.py
# Результат: папка ./my_finetuned_model_lab3/ — готовая модель для oobabooga
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

BASE_MODEL  = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_PATH   = "../lab2/lora_adapter_siamese"
OUTPUT_PATH = "./my_finetuned_model_lab3"

print(f"[1/4] Загрузка токенизатора ({BASE_MODEL}) …")
tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
tokenizer.pad_token = tokenizer.eos_token

print(f"[2/4] Загрузка базовой модели в float16 …")
base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    torch_dtype=torch.float16,
    device_map="cpu",           # CPU, чтобы влезло в RAM при слиянии
    trust_remote_code=True,
)

print(f"[3/4] Загрузка LoRA-адаптера ({LORA_PATH}) и слияние …")
peft_model = PeftModel.from_pretrained(base_model, LORA_PATH)
merged_model = peft_model.merge_and_unload()

print(f"[4/4] Сохранение объединённой модели в '{OUTPUT_PATH}' …")
merged_model.save_pretrained(OUTPUT_PATH, safe_serialization=True)
tokenizer.save_pretrained(OUTPUT_PATH)

print("\nГотово! Модель для oobabooga сохранена в:", OUTPUT_PATH)
print("Скопируйте папку my_finetuned_model_lab3/ в text-generation-webui/models/")
