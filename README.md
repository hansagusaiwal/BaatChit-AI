# BaatChit AI — trained local NLP project

Hindi/Hinglish audio → **Sarvam speech-to-text only** → **local attention LSTM** → **local rule-based Minutes of Meeting**.

The included `models/summarizer.pt` is trained on the Hindi transcript–summary dataset you supplied. No summarization API is used. Check `MODEL_CARD.md` for measured performance and limitations; this is an academic prototype requiring human review.

## Run on Windows

Use **Python 3.11 or 3.12**. Install FFmpeg and put its `bin` folder on PATH. Open a terminal inside the extracted `baatchit-ai` folder:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
python -m streamlit run app.py
```

If PowerShell prevents activation, use `.venv\Scripts\python.exe` instead of `python`. On macOS/Linux use `source .venv/bin/activate`.

Put your Sarvam API key in `.env` (`SARVAM_API_KEY=...`) or in Streamlit secrets (`.streamlit/secrets.toml`). Get a key from [Sarvam's dashboard](https://dashboard.sarvam.ai/). **A key is required only for audio transcription.** The API key is loaded server-side and never exposed in the interface. Pasting a transcript, summarizing, extracting minutes and evaluating run locally without a key. No retraining is needed to run the included model.

## Use

1. Upload or record audio, then click **Transcribe audio**; or paste a transcript directly.
2. Correct the transcript and enter the title, optional date and participants.
3. Leave the model path as `models/summarizer.pt` and click **Generate local minutes**.
4. Review the neural summary and extracted decisions/tasks. Download Markdown, JSON or transcript text.
5. Use the NLP analysis tab for word counts and n-grams; use Evaluation for Hindi-aware ROUGE and human ratings.

Use `data/sample_transcript.txt` for a real held-out example. The model outputs Hindi according to its training targets; it does not translate English-only or Romanized Hinglish reliably. Prefer Sarvam's `codemix` mode to retain Hindi in Devanagari.

## Summary quality and fallback

The actual LSTM test F1 scores are ROUGE-1 **0.194**, ROUGE-2 **0.053**, ROUGE-L **0.141**. This is weak performance; summaries may repeat or invent facts. In the sidebar, **Original-sentence extraction** provides a separate local fallback that returns selected transcript sentences without generating new wording. It still needs review and is not claimed to be the trained neural model.

## What is included

| File | Purpose |
|---|---|
| `app.py` | Streamlit UI, audio input and downloads |
| `pipeline.py` | Sarvam transcription, text cleaning, local extraction, NLP analysis, ROUGE |
| `model.py` | Local LSTM, attention, training and inference |
| `prepare.py` | Dataset mapping, cleanup, overlap-aware splits, EDA |
| `evaluate.py` | Held-out evaluation and predictions |
| `models/summarizer.pt` | Trained model and training-only vocabulary |
| `models/summarizer.json` | Training/validation loss history |
| `data/source.csv` | Original exported sheet |
| `data/real/` | Train, validation, test and dataset audit |
| `results/real/` | Measured test metrics and per-example predictions |
| `MODEL_CARD.md` | Training details, quality and limitations |
| `tests/test_project.py` | API contract, extraction, ROUGE, split, model and UI checks |

## Dataset

Source: [your shared Google Sheet](https://docs.google.com/spreadsheets/d/1XGW8PMu0GZ6Xep0Eqc5Jb-DK4ObFrMNGrSctLuSOW8g/edit).

Columns: `id`, `meeting_transcript`, `summary`. The code renames `meeting_transcript` to `transcript`. Two missing transcripts are removed: **1,574 usable pairs**. Repeated transcripts with different reference summaries are retained in one split group. Whitespace, escaped newlines and invisible zero-width spaces are normalized; dates, negation, stopwords and word forms are preserved.

The dataset has sequential row IDs, without verified original meeting IDs. To reduce leakage, identical transcripts and excerpts sharing a 40-word passage are grouped before splitting; boilerplate appearing in more than eight records is ignored. Result: **1,102 train / 236 validation / 236 test**. There are no exact-transcript or detected-group overlaps across splits. This is a heuristic and cannot prove that different excerpts from the same original meeting never cross splits. Treat metrics as provisional until original meeting IDs are recovered. The dataset's licensing/translation provenance is not independently established by this code.

## Local model

A word embedding layer feeds an LSTM encoder. An LSTM decoder attends to encoder states using dot-product (Luong) attention and predicts Hindi summary words. Teacher forcing, Adam, masked cross-entropy, gradient clipping, length-bucketed batches and validation early stopping train the model. The best validation-loss checkpoint is included. Inference uses greedy decoding with a repeated-trigram block.

The bundled training run uses 96-dimensional embeddings, a 128-dimensional hidden state, training-only vocabulary, source limit 8,192 and target limit 320 including boundary tokens. No train or validation pairs were clipped. New transcripts above the source limit are summarized in consecutive sections; this can lose cross-section relationships.

Reproduce training:

```powershell
python prepare.py data/source.csv --output data/real
python model.py --train data/real/train.csv --valid data/real/valid.csv --output models/summarizer.pt --epochs 20 --source-length 8192 --target-length 320 --embedding 96 --hidden 128 --batch-size 8 --vocab 16000 --threads 2 --patience 4
python evaluate.py data/real/test.csv --model models/summarizer.pt --output results/real
```

Training uses CUDA automatically if available; CPU training is supported. Results can vary with library versions and hardware. `prepare.py` also accepts a `meeting_id` column; when available, verified original IDs take priority over the overlap heuristic.

## Extraction and NLP

Candidate tasks, explicit decisions and questions are extracted by local Hindi/English/Hinglish rules. Exact participant spellings are matched against task clauses. Ambiguous or missing owners remain `Not specified`. Deadlines are literal phrases, not inferred calendar dates. Evidence is the original transcript clause. Suggestions, negation and informal language can still confuse rules: review every action item. Matching evidence alone does not prove the assignment is correct.

Word counts and unigram/bigram/trigram tables need no extra models. Optional pretrained POS/lemmas and NER also run locally:

```powershell
python -m pip install -r requirements-nlp.txt
python -c "import stanza; stanza.download('hi', processors='tokenize,pos,lemma'); stanza.download('en', processors='tokenize,pos,lemma')"
```

Hindi POS/lemmas use Stanza; Hindi NER uses [AI4Bharat IndicNER](https://huggingface.co/ai4bharat/IndicNER). English NER uses [Davlan XLM-R](https://huggingface.co/Davlan/xlm-roberta-base-ner-hrl). Pretrained NER weights download on first use, then computation is local.

### Gated Model Access & `HF_TOKEN`
`ai4bharat/IndicNER` is a **gated repository** on Hugging Face. To use IndicNER:
1. Visit [ai4bharat/IndicNER on Hugging Face](https://huggingface.co/ai4bharat/IndicNER) and request/accept access for your Hugging Face account. Creating a token alone does not grant access if repository access has not been granted on Hugging Face.
2. Create an Access Token on Hugging Face and set `HF_TOKEN=your_token_here` in `.env` or Streamlit secrets (`.streamlit/secrets.toml`).

When model dependencies are missing, repository access is restricted (401/403), or network downloads fail, the app displays an accurate error message and falls back to a **local Rule-based NER** pattern extractor labeled as `"Rule-based NER"`.


ROUGE-1/2/L use a Hindi-compatible tokenizer. Compare summaries against human references in the same language. ROUGE is overlap, not factual accuracy. Human ratings should assess accuracy, readability, completeness and action-item correctness.

## Audio and privacy

Only `https://api.sarvam.ai/speech-to-text` is called. Mono 16 kHz WAV audio is sent in sequential 25-second chunks with `saaras:v3`, because the REST speech endpoint has a 30-second limit. A failed chunk stops the operation instead of silently returning an incomplete transcript. Chunk boundaries can cut speech; there is no speaker diarization. Audio input is capped at 60 minutes and Streamlit's default upload limit also applies. Install FFmpeg for compressed audio.

Audio leaves your computer only when **Transcribe audio** is clicked. Text input, summaries and extraction remain local. No chat-completion API, login or database is included. No live Sarvam request was tested because no key was supplied. See [Sarvam speech API documentation](https://docs.sarvam.ai/api-reference/speech-to-text/transcribe).

## Verification

```powershell
python -m unittest discover -s tests -v
```

Tests cover the real split, Hindi ROUGE, negated task extraction, padded attention, training/inference consistency, mocked audio chunk requests and the Streamlit generation flow. Real model quality is measured separately in `results/real/`. Large optional Stanza/NER models were not downloaded as part of core verification.

Update your report to say **Sarvam for ASR and local LSTM with attention for summarization**. Align the abstract with that architecture, describe heuristic splitting honestly, and report the measured real-data scores rather than the earlier synthetic demo results.
