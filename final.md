# Final summary: Minutes of Meeting (MOM) Generator

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebooks and the script in this repo.

## 1. Summary

- **What it does:** Takes a meeting recording, turns the speech into text, and writes formal meeting minutes in Markdown.
- **Models:** OpenAI Whisper (`whisper-1`) for speech to text. A choice of 5 small open language models for the minutes.
- **Where it runs:** Google Colab with a GPU. The audio file is in Google Drive.
- **App:** A Gradio page: audio file path and model choice.
- **Related project:** [SmartScribe](https://github.com/AsutoshaNanda/SmartScribe) uses the same idea and adds YouTube input and translation.

## 2. Final algorithm and model

| Job | Model |
|---|---|
| Speech to text | OpenAI `whisper-1` (the first notebook also tried `gpt-4o-mini-transcribe`) |
| Minutes | 1 of: Llama 3.2 3B Instruct, Phi-4 mini Instruct, Gemma 3 270M IT, Qwen3 4B Instruct, DeepSeek-R1 Distill Qwen 1.5B |
| Memory saving | 4-bit loading with bitsandbytes |

## 3. Inputs and outputs

| | What it is |
|---|---|
| **Input** | The path to an audio file (for example an MP3 in Google Drive) and a model name. |
| **Output** | Minutes in Markdown: meeting summary, key discussion points, takeaways, and action items with owners. |

## 4. Libraries and frameworks

- Python, OpenAI SDK (Whisper), PyTorch, Hugging Face Transformers, bitsandbytes
- Gradio (web page), Google Colab and Google Drive

## 5. Pipeline

1. Send the audio file to Whisper. Get the transcript as text.
2. Build the prompt: a system prompt with the minutes format, plus the transcript.
3. Load the chosen model in 4-bit. Gemma uses only a user message (no system message).
4. Generate up to 5,000 new tokens.
5. Free the model and clear the GPU memory.
6. Show the minutes on the page.

## 6. What I tried

| What I tried | Result | What it taught me |
|---|---|---|
| `gpt-4o-mini-transcribe` and `whisper-1` | Both give a transcript | I kept `whisper-1` in the general version. |
| 5 open models from 270M to 4B size | All 5 are in the menu | Each family needs its own chat format. |
| Text output and JSON output from transcription | Both work | JSON adds structure for later steps. |
| A quality comparison of the models | Not measured | - |

## 7. Problems and fixes

| Problem | Fix |
|---|---|
| Gemma does not accept a system message. | A separate message builder and generate function for Gemma. |
| GPU memory fills up after each model. | Delete the model and clear the GPU cache after each run. |
| Transcripts hold filler words ("um", "yeah"). | The prompt tells the model to drop them. |
| The decoded output also holds the prompt text. | Not fixed. Decode only the new tokens. |

## 8. My own contribution

All commits in this repo are mine.

## 9. Impact and results

| Result | Value | Source |
|---|---|---|
| Minutes quality score | Not measured | - |

## 10. Lessons learned

- Split the job: 1 model for speech, 1 model for writing.
- Small open models can write useful minutes with a clear format in the prompt.
- Test each model family's chat format.
