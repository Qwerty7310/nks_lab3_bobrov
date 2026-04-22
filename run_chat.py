# run_chat.py — Консольный чат с дообученной моделью (Qwen/Qwen2 + LoRA, Siamese)
import gc
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel

BASE_MODEL  = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_PATH   = "../lab2/lora_adapter_siamese"
MAX_NEW     = 200

INSTRUCTION_FORMAT = "### Instruction:\n{prompt}\n\n### Response:\n"

def build_prompt(user_input: str, history: list[tuple[str, str]]) -> str:
    parts = []
    for usr, bot in history:
        parts.append(f"### Instruction:\n{usr}\n\n### Response:\n{bot}")
    parts.append(INSTRUCTION_FORMAT.format(prompt=user_input))
    return "\n\n".join(parts)


def load_model():
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    print("[INFO] Загрузка токенизатора …")
    tok = AutoTokenizer.from_pretrained(BASE_MODEL, trust_remote_code=True)
    tok.pad_token = tok.eos_token

    print("[INFO] Загрузка базовой модели (4-bit) …")
    base = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        quantization_config=bnb_cfg,
        device_map="auto",
        trust_remote_code=True,
    )

    print("[INFO] Применение LoRA-адаптера …")
    model = PeftModel.from_pretrained(base, LORA_PATH)
    for name, p in model.named_parameters():
        if "lora" in name.lower() and p.dtype == torch.float32:
            p.data = p.data.to(torch.float16)

    model.eval()
    print("[INFO] Модель готова. Введите 'выход' для завершения.\n")
    return model, tok


def generate(model, tok, prompt: str) -> str:
    inputs = tok(prompt, return_tensors="pt").to("cuda")
    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_new_tokens=MAX_NEW,
            do_sample=True,
            temperature=0.3,
            top_p=0.85,
            repetition_penalty=1.3,
            no_repeat_ngram_size=3,
            pad_token_id=tok.eos_token_id,
            eos_token_id=tok.eos_token_id,
        )
    new_tokens = out[0][inputs["input_ids"].shape[1]:]
    return tok.decode(new_tokens, skip_special_tokens=True).strip()


def main():
    model, tok = load_model()
    history: list[tuple[str, str]] = []

    while True:
        try:
            user_input = input("Вы: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[INFO] Завершение.")
            break

        if user_input.lower() in ("выход", "exit", "quit"):
            print("[INFO] Завершение.")
            break
        if not user_input:
            continue
        

        prompt = build_prompt(user_input, history[-5:])
        response = generate(model, tok, prompt)
        print(f"Бот: {response}\n")
        history.append((user_input, response))


if __name__ == "__main__":
    main()
