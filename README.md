# Amharic Question Answering with Qwen2.5-1.5B-Instruct

QLoRA fine-tuning for extracting answers from Amharic passages.

## Results (AmQA, 1,703 training pairs, 299 test questions)
| Model | Exact match | Token F1 |
|---|---|---|
| Base | 0.3% | 11.6% |
| QLoRA | 17.1% | 31.1% |

## Run
Open `amharic_qa_qlora.ipynb` in Colab with a T4 GPU.

## Limitations
The fine-tuned model is still weak. Part of the gain may come from learning to answer briefly. Wikipedia data only; not validated for health use.

## Credits
AmQA (MIT licence), Qwen2.5-1.5B-Instruct.
