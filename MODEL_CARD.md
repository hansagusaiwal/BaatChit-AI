# BaatChit AI model card

## Status

**Trained academic prototype, with limited summary quality.** The included checkpoint is trained from scratch on the supplied Hindi data; it is not a pretrained general-purpose language model. Generated samples can be repetitive, generic, factually unsupported and incomplete. Human review is required. Original-sentence extraction is an explicitly separate local fallback; it is not presented as the LSTM's output.

## Data and splitting

- Source: the shared Google Sheet exported to `data/source.csv`.
- 1,576 original rows; two missing transcripts removed; 1,574 usable pairs.
- Training: 1,102 pairs. Validation: 236. Test: 236.
- Exact duplicates and excerpts sharing a 40-token passage are kept in the same split group. Common boilerplate is ignored. There are 890 detected groups, not 890 verified meetings.
- Original meeting IDs are unavailable. Residual meeting-level leakage is possible, so test scores are provisional.
- Training vocabulary is built from the training split only. No training/validation pair was truncated.

## Training

- Architecture: local word-embedding LSTM encoder-decoder with Luong dot-product attention.
- Decoder starts with the last non-padding encoder hidden state and a zero cell state.
- Embedding dimension: 96; hidden dimension: 128; vocabulary: 13612 tokens including special tokens.
- Source/target sequence limits: 8192/320 including boundaries.
- Optimizer: Adam, learning rate 0.001; teacher forcing; masked cross-entropy; gradient clipping 1.0.
- Batch size 8, length buckets, random seed 42, CPU, two threads.
- Completed 13 epochs; early stopping after four non-improving validation epochs.
- Selected checkpoint: epoch 9, validation loss 4.9278.
- Greedy inference blocks repeated trigrams; this does not eliminate repetition or hallucination.
- Complete loss history: `models/summarizer.json`.

## Held-out evaluation

All 236 test pairs were evaluated, with zero skipped. Scores are mean per-pair **F1**, using the custom Hindi-compatible tokenizer and the included decoding routine.

| Metric | F1 |
|---|---:|
| ROUGE-1 | 0.1939 |
| ROUGE-2 | 0.0530 |
| ROUGE-L | 0.1412 |

ROUGE measures lexical overlap, not factual accuracy. These scores indicate weak summarization performance; they are not accuracy percentages. Per-example reference/prediction pairs are in `results/real/predictions.csv`. No human accuracy study, ASR word-error-rate study or automatic action-extraction benchmark was completed.

## Appropriate use and limits

Use the checkpoint to demonstrate a real trained NLP pipeline and experiment with Hindi meeting summarization. Do not use its unreviewed text as authoritative minutes. Dataset-specific language and topics dominate the model, and unfamiliar names, English-only text, Romanized Hinglish and new domains are not validated. Local rule extraction uses the original transcript rather than the generated summary, but can still mistake suggestions, negation, owners and deadlines.

For a factual fallback, select **Original-sentence extraction** in the sidebar. It ranks original sentences by content-word frequency and returns them in transcript order. It may miss context or produce long excerpts. It has not been assigned the neural model's ROUGE scores.

Sarvam handles audio transcription only. No live API request was tested without a supplied key. Optional Stanza/NER models download separately and were not covered by core verification. The six core tests passed; they verify software behavior, not model quality.

## Reproducibility

The complete project includes the checkpoint, split CSVs, source export, losses, configuration, tested dependency versions and evaluation script. `training_config.json` records dataset/split hashes. Checkpoint SHA-256:

`4bf0ea277cde71ca093ef13923f166b0c4aabf2eb7de8e30698b481306de9180`
