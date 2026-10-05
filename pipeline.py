import io
import os
import re
import unicodedata
from collections import Counter

import requests


def clean(text):
    text = unicodedata.normalize('NFC', text)
    text = text.replace('\\n', '\n').replace('\u200b', '').replace('\ufeff', '')
    return '\n'.join(re.sub(r'[ \t]+', ' ', line).strip() for line in text.splitlines() if line.strip())


def tokens(text):
    # Include Devanagari combining marks; ASCII-only ROUGE loses Hindi words.
    return re.findall(r'[\w\u0900-\u097f]+', re.sub('[।॥॰]', ' ', text.lower()))


def analyze(text):
    words = tokens(text)
    return {'words': len(words), 'vocabulary': len(set(words)),
            'sentences': len([s for s in re.split(r'[.!?।\n]+', text) if s.strip()]),
            'ngrams': {str(n): Counter(' '.join(words[i:i+n]) for i in range(len(words)-n+1)).most_common(12)
                       for n in (1, 2, 3)}}


def post(path, key, **kwargs):
    if not key.strip():
        raise ValueError('Audio transcription is disabled: Sarvam API key is missing. Set SARVAM_API_KEY in .env or Streamlit secrets.')
    try:
        response = requests.post('https://api.sarvam.ai' + path,
                                 headers={'api-subscription-key': key}, timeout=(15, 180), **kwargs)
        response.raise_for_status()
        return response.json()
    except requests.HTTPError as exc:
        raise ValueError(f'Sarvam returned HTTP {response.status_code}. Check your key, credits and model access.') from exc
    except (requests.RequestException, ValueError) as exc:
        raise ValueError('Sarvam request failed or returned invalid JSON. Try again.') from exc


def transcribe(data, filename, key, language='unknown', mode='codemix', progress=None):
    from pydub import AudioSegment
    try:
        audio = AudioSegment.from_file(io.BytesIO(data), format=filename.rsplit('.', 1)[-1].lower())
    except Exception as exc:
        raise ValueError('Cannot decode audio. Install FFmpeg and check the recording.') from exc
    if not len(audio) or len(audio) > 3_600_000:
        raise ValueError('Upload a non-empty recording of at most 60 minutes.')
    audio = audio.set_frame_rate(16000).set_channels(1).set_sample_width(2)
    segments = []
    for start in range(0, len(audio), 25000):
        wav = io.BytesIO()
        audio[start:start+25000].export(wav, format='wav')
        result = post('/speech-to-text', key, files={'file': ('chunk.wav', wav.getvalue(), 'audio/wav')},
                      data={'model': os.getenv('SARVAM_STT_MODEL', 'saaras:v3'),
                            'language_code': language, 'mode': mode})
        segments.append({'start': start / 1000, 'end': min(start+25000, len(audio))/1000,
                         'text': result.get('transcript', '').strip()})
        if progress:
            progress(min(start+25000, len(audio))/len(audio))
    text = clean('\n'.join(s['text'] for s in segments))
    if not text:
        raise ValueError('No speech was detected. Try a clearer recording.')
    return text, segments


def extractive_summary(text, budget=160):
    """Frequency-ranked source sentences; no generated facts or external model."""
    sentences = [s.strip() for s in re.split(r'(?<=[.!?।])\s+|\n+', clean(text)) if s.strip()]
    stop = set('है हैं था थे थी और का की के को में से पर ने कि यह वह एक लिए भी तो हो था नहीं is the a an and to of in on for it'.split())
    words = [[w for w in tokens(s) if w not in stop] for s in sentences]
    counts = Counter(w for sentence in words for w in set(sentence))
    scores = [sum(counts[w] for w in sentence) / max(len(sentence), 1)**0.5 for sentence in words]
    selected, used = [], 0
    for i in sorted(range(len(sentences)), key=lambda i: -scores[i]):
        size = len(tokens(sentences[i]))
        if size and used + size <= budget:
            selected.append(i)
            used += size
    if not selected and sentences:
        # An unpunctuated utterance may exceed the entire budget. Preserve it rather than invent a boundary.
        selected = [min(range(len(sentences)), key=lambda i: len(tokens(sentences[i])))]
    return '\n'.join(sentences[i] for i in sorted(selected))


def minutes(text, summary, title='Meeting', date='', people='',
            method='Local LSTM with attention'):

    text = clean(text)

    if not text or not summary.strip():
        raise ValueError('Transcript and local model summary are required.')

    names = [name.strip() for name in people.split(',') if name.strip()]

    sentences = [
        s.strip()
        for s in re.split(r'(?<=[.!?।])\s+|\n+', text)
        if s.strip()
    ]

    actions = []
    decisions = []
    questions = []

    task_pattern = (
        r'will|must|shall|prepare|submit|send|complete|'
        r'करना|करेगा|करेगी|करेंगे|भेज|तैयार|जमा|'
        r'पूरा करेगा|पूरा करेगी|पूरा करेंगे|'
        r'karega|karegi|karenge|bhej|karna|banana'
    )

    decision_pattern = (
        r'decided|agreed|approved|finalized|'
        r'निर्णय|तय किया|सहमति|मंजूर|'
        r'tay kiya|final kiya'
    )

    # Correct deadline patterns
    deadline_pattern = (
        r'(?:'
        r'(?:आज|कल|परसों|सुबह|दोपहर|शाम|रात)\s+तक'
        r'|(?:सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)\s+तक'
        r'|(?:अगले|अगली)\s+\S+\s+तक'
        r'|(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday)\s+तक'
        r'|(?:today|tomorrow|morning|afternoon|evening|night)\s+(?:by|until)'
        r'|(?:by|before|until)\s+[^,.;।]+'
        r'|\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b'
        r')'
    )

    for sentence in sentences:

        # -------------------------
        # Decision extraction
        # -------------------------
        if re.search(decision_pattern, sentence, re.I):
            decisions.append(sentence)

        # -------------------------
        # Question extraction
        # -------------------------
        if '?' in sentence or re.search(r'क्या|\bkya\b', sentence, re.I):
            questions.append(sentence)

        # -------------------------
        # Action item extraction
        # -------------------------
        if (
            re.search(task_pattern, sentence, re.I)
            and not re.search(
                r"\b(?:not|never|if|nahi|nahin|agar)\b|नहीं|यदि|अगर",
                sentence,
                re.I
            )
        ):

            # Detect owner from participants
            owners = [
                n for n in names
                if re.search(
                    r'(?<!\w)' + re.escape(n) + r'(?!\w)',
                    sentence,
                    re.I
                )
            ]

            owner = owners[0] if len(owners) == 1 else 'Not specified'

            # Detect deadline
            due_match = re.search(deadline_pattern, sentence, re.I)

            deadline = (
                due_match.group().strip()
                if due_match
                else 'Not specified'
            )

            # -------------------------
            # Clean task text
            # -------------------------
            task_text = sentence

            # Remove owner from task
            if owner != 'Not specified':
                task_text = re.sub(
                    r'(?<!\w)' + re.escape(owner) + r'(?!\w)',
                    '',
                    task_text,
                    flags=re.I
                )

            # Remove deadline from task
            if due_match:
                task_text = (
                    task_text[:due_match.start()]
                    + task_text[due_match.end():]
                )

            # Cleanup punctuation/spacing
            task_text = re.sub(r'\s+', ' ', task_text)
            task_text = task_text.strip(' ,.-–—।')

            actions.append({
                'task': task_text,
                'owner': owner,
                'deadline': deadline,
                'evidence': sentence,
                'verified_evidence': True
            })

    return {
        'title': title,
        'date': date,
        'summary': summary,
        'participants': names,
        'discussions': [],
        'decisions': decisions,
        'action_items': actions,
        'open_questions': questions,
        'summarizer': method,
        'extraction': 'Local rules; all items require review'
    }

def markdown(mom):
    lines = [f"# {mom['title']}", f"Date: {mom['date'] or 'Not specified'}", '\n## Summary', mom['summary']]
    for name in ('participants', 'discussions', 'decisions', 'open_questions'):
        lines += ['\n## ' + name.replace('_', ' ').title()] + ['- ' + x for x in mom[name]]
    lines += ['\n## Action items']
    for item in mom['action_items']:
        lines += [f"- {item['task']} | Owner: {item['owner']} | Deadline: {item['deadline']}",
                  f"  Evidence: {item['evidence']} ({'matched' if item['verified_evidence'] else 'needs review'})"]
    return '\n'.join(lines)


def rouge(reference, prediction):
    from rouge_score.rouge_scorer import RougeScorer
    class HindiTokenizer:
        def tokenize(self, text):
            return tokens(text)
    if not tokens(reference) or not tokens(prediction):
        raise ValueError('Reference and generated summary must both contain words.')
    scores = RougeScorer(['rouge1', 'rouge2', 'rougeL'], tokenizer=HindiTokenizer()).score(reference, prediction)
    return {name: {'precision': value.precision, 'recall': value.recall, 'f1': value.fmeasure}
            for name, value in scores.items()}


def linguistic(text, language):
    import stanza

    try:
        # First try using an already downloaded model
        nlp = stanza.Pipeline(
            language,
            processors='tokenize,pos,lemma',
            use_gpu=False,
            download_method=None,
            verbose=False
        )

    except Exception:
        # Streamlit Cloud may not have the model yet.
        # Download it once when POS/Lemma is first requested.
        stanza.download(
            language,
            processors='tokenize,pos,lemma',
            verbose=False
        )

        nlp = stanza.Pipeline(
            language,
            processors='tokenize,pos,lemma',
            use_gpu=False,
            download_method=None,
            verbose=False
        )

    doc = nlp(text)

    return [
        {
            'word': w.text,
            'pos': w.upos,
            'lemma': w.lemma
        }
        for sentence in doc.sentences
        for w in sentence.words
    ]

def classify_ner_error(exc: Exception, model_name: str) -> str:
    err_str = str(exc)
    if isinstance(exc, (ImportError, ModuleNotFoundError)) or 'No module named' in err_str:
        return "Optional NLP dependencies ('transformers', 'torch') are not installed. Run 'pip install -r requirements-nlp.txt'."
    if any(k in err_str.lower() for k in ['401', '403', 'gated', 'restricted', 'unauthorized', 'forbidden', 'please log in', 'gatedrepoerror', 'access to model']):
        return f"Access denied to model '{model_name}' (401/403 Gated Repository). Request access on Hugging Face and set HF_TOKEN in .env or Streamlit secrets."
    if any(k in err_str.lower() for k in ['connection', 'timeout', 'maxretry', 'gaierror', 'network', 'offline', 'connectionerror']) or 'Failed to establish' in err_str:
        return f"Network or download error while loading model '{model_name}'. Check your internet connection."
    return f"Failed to load model '{model_name}': {err_str.splitlines()[0]}"


def rule_based_entities(text, language='hi', participants=None):
    """
    Concise local rule-based NER fallback.
    Identifies common entity patterns (PER, DATE, ORG, LOC, NUM) via regular expressions.
    Limitations: Uses regex pattern matching and keyword heuristics; does not perform contextual entity extraction.
    """
    rows = []
    seen = set()

    if participants:
        names = [n.strip() for n in participants.split(',') if n.strip()]
        for name in names:
            if name:
                for match in re.finditer(r'(?<!\w)' + re.escape(name) + r'(?!\w)', text, re.I):
                    key = (match.group(), 'PER', match.start())
                    if key not in seen:
                        seen.add(key)
                        rows.append({'text': match.group(), 'type': 'PER', 'score': 1.0, 'method': 'Rule-based NER'})

    person_patterns = [
        r'\b(?:Mr\.|Mrs\.|Ms\.|Dr\.|Shri|Smt\.|Sir|Prof\.)\s+[A-Za-z]+(?:\s+[A-Za-z]+)?\b',
        r'\b[A-Za-z]+\s+जी\b|\b[A-Za-z]+\s+ji\b'
    ]
    for pattern in person_patterns:
        for match in re.finditer(pattern, text):
            key = (match.group(), 'PER', match.start())
            if key not in seen:
                seen.add(key)
                rows.append({'text': match.group(), 'type': 'PER', 'score': 1.0, 'method': 'Rule-based NER'})

    date_patterns = [
        r'\b\d{1,2}[/-]\d{1,2}(?:[/-]\d{2,4})?\b',
        r'\b(?:Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\b',
        r'\b(?:today|tomorrow|yesterday|next week|this week)\b',
        r'\b(?:आज|कल|परसों|अगले|अगली|सोमवार|मंगलवार|बुधवार|गुरुवार|शुक्रवार|शनिवार|रविवार)\b'
    ]
    for pattern in date_patterns:
        for match in re.finditer(pattern, text, re.I):
            key = (match.group(), 'DATE', match.start())
            if key not in seen:
                seen.add(key)
                rows.append({'text': match.group(), 'type': 'DATE', 'score': 1.0, 'method': 'Rule-based NER'})

    org_patterns = [
        r'\b(?:Sarvam|AI4Bharat|Google|Microsoft|Apple|Amazon|IIT|IIM|Ministry|Govt|Government)\b',
        r'\b[A-Z][a-zA-Z0-9_]+\s+(?:Inc|Corp|Corporation|Ltd|Limited|Pvt|Company|Technologies|Labs)\b'
    ]
    for pattern in org_patterns:
        for match in re.finditer(pattern, text, re.I):
            key = (match.group(), 'ORG', match.start())
            if key not in seen:
                seen.add(key)
                rows.append({'text': match.group(), 'type': 'ORG', 'score': 1.0, 'method': 'Rule-based NER'})

    loc_patterns = [
        r'\b(?:India|Delhi|Mumbai|Bengaluru|Bangalore|Hyderabad|Kolkata|Chennai|Pune|Ahmedabad|भारत|दिल्ली|मुंबई)\b'
    ]
    for pattern in loc_patterns:
        for match in re.finditer(pattern, text, re.I):
            key = (match.group(), 'LOC', match.start())
            if key not in seen:
                seen.add(key)
                rows.append({'text': match.group(), 'type': 'LOC', 'score': 1.0, 'method': 'Rule-based NER'})

    num_patterns = [
        r'\b\d+(?:\.\d+)?\s*(?:%|percent|rupees|INR|USD|रुपये|लाख|करोड़)\b'
    ]
    for pattern in num_patterns:
        for match in re.finditer(pattern, text, re.I):
            key = (match.group(), 'NUM', match.start())
            if key not in seen:
                seen.add(key)
                rows.append({'text': match.group(), 'type': 'NUM', 'score': 1.0, 'method': 'Rule-based NER'})

    rows.sort(key=lambda r: text.find(r['text']))
    return rows


def entities(text, language='hi', token=None, ner_pipeline=None):
    name = 'ai4bharat/IndicNER' if language == 'hi' else 'Davlan/xlm-roberta-base-ner-hrl'
    if ner_pipeline is None:
        try:
            from transformers import pipeline
        except (ImportError, ModuleNotFoundError) as exc:
            raise RuntimeError(classify_ner_error(exc, name)) from exc

        if not token:
            token = os.getenv('HF_TOKEN')
        try:
            kwargs = {'token': token} if token else {}
            ner_pipeline = pipeline('token-classification', model=name, aggregation_strategy='simple', **kwargs)
        except Exception as exc:
            raise RuntimeError(classify_ner_error(exc, name)) from exc

    model_label = 'IndicNER' if language == 'hi' else 'Davlan XLM-R'
    rows = []
    for sentence in re.split(r'(?<=[.!?।])\s+|\n+', text):
        words = sentence.split()
        for start in range(0, len(words), 100):
            rows.extend({'text': x['word'], 'type': x['entity_group'], 'score': float(x['score']), 'method': model_label}
                        for x in ner_pipeline(' '.join(words[start:start+100])))
    return rows

