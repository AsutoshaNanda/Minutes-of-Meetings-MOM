# Final summary: Minutes of Meetings (MOM)

This file explains the whole project in plain English: what it does, how it works, what I tried, and what the results are. The facts come from the notebooks and the script in this repo.

## 1. Summary

- **What it does:** Takes a meeting recording, turns the speech into text, and writes formal meeting minutes in Markdown.
- **Models:** OpenAI Whisper (`whisper-1`) for speech to text. A choice of 5 small open language models for the minutes.
- **Where it runs:** Google Colab with a GPU. The audio file is in Google Drive.
- **App:** A Gradio page: audio file path and model choice.
- **Related project:** [SmartScribe](https://github.com/AsutoshaNanda/SmartScribe) uses the same idea and adds YouTube input and translation.

## Words used in this file

| Word | Meaning |
|---|---|
| **Minutes** | A short written record of a meeting: summary, main points, decisions, and tasks. |
| **Transcript** | The spoken words of a recording, written as text. |
| **Whisper** | OpenAI's speech-to-text model. |
| **Chat format** | The special markers that each model family needs around the system and user messages. |
| **4-bit loading** | The model stores each weight with 4 bits, so it fits on a small GPU. |
| **Decode** | Turn the model's token numbers back into text. |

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

**1 real example (from the first notebook).** Input: `denver_extract.mp3`, a short extract of a meeting recording. The transcript starts: "kind of the confluence of this whole idea of a confluence week". This transcript and a system prompt ("produce minutes of meetings ... with summary, key discussion points, takeaways and action items with owners") go into Llama 3.2 3B. The saved output shows the minutes, but it starts with the full prompt text (see section 8).

## 4. Libraries and frameworks

- Python, OpenAI SDK (Whisper), PyTorch, Hugging Face Transformers, bitsandbytes
- Gradio (web page), Google Colab and Google Drive

## 5. Pipeline

1. Send the audio file to Whisper. Get the transcript as text.
2. Build the prompt: a system prompt with the minutes format, plus the transcript.
3. Load the chosen model in 4-bit. Gemma gets only a user message (no system message).
4. Generate up to 5,000 new tokens.
5. Free the model and clear the GPU memory.
6. Show the minutes on the page.

## 6. How I checked the output

- **Manual reading:** The notebook shows the transcript and the minutes, so a person can read them.
- **Error found:** The saved output starts with the prompt text and chat markers. The code decodes all tokens, not only the new ones.
- **Warning in the output:** The model run warns that the "attention mask" and the padding token are not set. This can give unexpected results.
- **Not measured:** No quality score for the transcript or the minutes, and no comparison of the 5 models.

## 7. What I tried

| What I tried | What it is | Result | What I learned |
|---|---|---|---|
| 2 speech-to-text models | `gpt-4o-mini-transcribe` and `whisper-1` | Both give a transcript | I kept `whisper-1` in the general version. |
| 5 open models | From 270M to 4B size, all in the menu | All 5 run | Each family needs its own chat format. |
| Text and JSON transcripts | 2 output formats of the speech-to-text call | Both work | JSON adds structure for later steps. |

## 8. Problems and fixes

| Problem | Fix |
|---|---|
| Gemma does not accept a system message. | A separate message builder and generate function for Gemma. |
| GPU memory fills up after each model. | Delete the model and clear the GPU cache after each run. |
| Transcripts hold filler words ("um", "yeah"). | The prompt tells the model to drop them. |
| The decoded output also holds the prompt text. | Not fixed. Decode only the new tokens. |

## 9. How to repeat the result

| Item | What the repo has |
|---|---|
| Models | Fixed model names. Up to 5,000 new tokens. No sampling settings and no seed, so 2 runs can give different minutes. |
| Library versions | Not fixed. There is no `requirements.txt` file. |
| Data | The audio file is in my Google Drive, not in the repo. |
| How to run | Open [MOM_Generalised.ipynb](MOM_Generalised.ipynb) in Colab with a GPU. Add the Colab secrets `HF_OPENAI` (the OpenAI key) and `HF_TOKEN_1` (the Hugging Face token). Then give an audio path. |

## 10. Impact and results

No measured results. This is a learning project.

## 11. Lessons learned

- Split the job: 1 model for speech, 1 model for writing.
- Small open models can write useful minutes with a clear format in the prompt.
- Test each model family's chat format.
- Decode only the new tokens, and read the warnings in the output.
