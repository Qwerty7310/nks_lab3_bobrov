# ЛР3 — Развертывание дообученной языковой модели (Siamese Networks)

**Дисциплина:** Нейрокомпьютерные системы  
**Модель:** `Qwen/Qwen2.5-0.5B-Instruct` + LoRA (`../lab2/lora_adapter_siamese`)

## Структура

```
lab3/
├── api_server.py        # FastAPI-сервер + веб-интерфейс
├── run_chat.py          # Консольный чат
├── merge_model.py       # Слияние адаптера для oobabooga
├── static/index.html
├── screenshots/         # Скриншоты работы Web UI и FastAPI
├── requirements.txt
└── .gitignore
```

## Установка

```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## Запуск

**Консольный чат:**
```bash
python run_chat.py
```

**FastAPI-сервер** (`http://localhost:8000`):
```bash
python api_server.py
```

**Oobabooga** — сначала слить адаптер:
```bash
python merge_model.py
# Результат: ./siamese_finetuned/
# Скопировать в text-generation-webui/models/
```

## Примечание

Веса базовой модели загружаются автоматически с Hugging Face. Файлы `*.safetensors` и `*.bin` исключены из Git — для хранения адаптера используйте Git LFS или укажите путь к сетевой папке кафедры в README.
