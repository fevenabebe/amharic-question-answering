# Amharic Question Answering with Qwen2.5-1.5B-Instruct

QLoRA fine-tuning for extracting answers from Amharic passages.

## Results (AmQA, 1,703 training pairs, 299 test questions)
| Model | Exact match | Token F1 |
|---|---|---|
| Base | 0.3% | 11.6% |
| QLoRA | 17.1% | 31.1% |

## Train
Open `notebooks/01_qwen25_amharic_qlora.ipynb` in Colab with a T4 GPU. The last cell downloads `qa_adapter.zip`; unzip it into `qa_adapter/`.

## API
```bash
pip install -r requirements.txt
ADAPTER_PATH=qa_adapter uvicorn src.api:app
curl -X POST localhost:8000/answer -H "Content-Type: application/json" \
  -d '{"context": "የኢትዮጵያ ዋና ከተማ አዲስ አበባ ናት።", "question": "የኢትዮጵያ ዋና ከተማ ማን ናት?"}'
```
Without `ADAPTER_PATH` the API serves the base model, which scores far lower. The first request downloads the model.

## Docker
```bash
docker build -t amharic-qa .
docker run -p 8000:8000 -e ADAPTER_PATH=/adapter -v "$PWD/qa_adapter:/adapter:ro" amharic-qa
```

## Evaluate and test
```bash
python -m src.evaluate predictions.json   # [{"prediction": "...", "answers": ["..."]}]
pytest
```

## Limitations
The fine-tuned model is still weak. Part of the gain may come from learning to answer briefly. Wikipedia data only; not validated for health use. The reported scores come from the notebook (4-bit); the API loads the model without quantisation, so its outputs may differ slightly.

## Credits
AmQA (MIT licence), Qwen2.5-1.5B-Instruct.
