import base64
import io
import json
import os

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from dotenv import load_dotenv

from pipeline import analyze, extractive_summary, linguistic, markdown, minutes, rouge, transcribe

load_dotenv()


def get_sarvam_api_key():
    key = os.getenv('SARVAM_API_KEY', '').strip()
    if not key and hasattr(st, 'secrets'):
        try:
            key = str(st.secrets.get('SARVAM_API_KEY', '')).strip()
        except Exception:
            pass
    return key




class RecordedAudio(io.BytesIO):
    def __init__(self, initial_bytes=b'', mime_type='audio/webm', name='recording.webm'):
        super().__init__(initial_bytes)
        self.type = mime_type
        self.name = name


def fix_audio_bytes(data_bytes, mime_type):
    """Repair missing WebM duration metadata and normalize audio to clean WAV container."""
    try:
        from pydub import AudioSegment
        audio = AudioSegment.from_file(io.BytesIO(data_bytes))
        out = io.BytesIO()
        audio.export(out, format='wav')
        return out.getvalue(), 'audio/wav', 'recording.wav'
    except Exception:
        return data_bytes, mime_type, 'recording.webm'


# Declare custom browser audio recorder component
recorder_dir = os.path.join(os.path.dirname(__file__), 'components', 'audio_recorder')
audio_recorder = components.declare_component('audio_recorder', path=recorder_dir)

st.set_page_config(page_title='BaatChit AI', page_icon='🎙️', layout='wide')

st.markdown("""
<style>
    .main .block-container {
        padding-top: 1.2rem;
        padding-bottom: 2.5rem;
        max-width: 1250px;
    }
    .sidebar-title {
        font-size: 1.5rem;
        font-weight: 700;
        color: #1A202C;
        margin-bottom: 0.15rem;
    }
    .sidebar-subtitle {
        font-size: 0.85rem;
        color: #4A5568;
        margin-bottom: 1rem;
    }
    .status-pill-ok {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.8rem;
        font-weight: 500;
        color: #065F46;
        background-color: #D1FAE5;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        border: 1px solid #A7F3D0;
    }
    .status-pill-off {
        display: inline-flex;
        align-items: center;
        gap: 0.35rem;
        font-size: 0.8rem;
        font-weight: 500;
        color: #92400E;
        background-color: #FEF3C7;
        padding: 0.2rem 0.6rem;
        border-radius: 9999px;
        border: 1px solid #FDE68A;
    }

    /* OR UPLOAD AUDIO Divider with horizontal lines */
    .or-divider {
        display: flex;
        align-items: center;
        text-align: center;
        color: #64748B;
        font-size: 0.78rem;
        font-weight: 700;
        letter-spacing: 0.12em;
        margin: 2.2rem auto 1.5rem auto;
        max-width: 520px;
    }
    .or-divider::before,
    .or-divider::after {
        content: '';
        flex: 1;
        border-bottom: 1px solid #E2E8F0;
    }
    .or-divider:not(:empty)::before {
        margin-right: 1.2rem;
    }
    .or-divider:not(:empty)::after {
        margin-left: 1.2rem;
    }

    /* File Uploader Container Green Box */
    div[data-testid="stFileUploader"] {
        max-width: 600px !important;
        margin: 0 auto !important;
    }

    div[data-testid="stFileUploader"] label {
        display: none !important;
    }

    div[data-testid="stFileUploaderDropzone"] {
        background-color: #F0FDF4 !important; /* Light Green Box Fill */
        border: 2px dashed #86EFAC !important; /* Green Dashed Border */
        border-radius: 12px !important;
        padding: 1.2rem !important;
        box-shadow: 0 2px 8px rgba(15, 169, 88, 0.06) !important;
    }

    div[data-testid="stFileUploaderDropzone"]:hover {
        border-color: #0FA958 !important;
        background-color: #DCFCE7 !important;
    }

    div[data-testid="stFileUploaderDropzoneInstructions"] {
        color: #166534 !important;
    }

    div[data-testid="stFileUploaderDropzoneInstructions"] button {
        background-color: #0FA958 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 8px !important;
        padding: 0.5rem 1rem !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 6px rgba(15, 169, 88, 0.3) !important;
    }
    div[data-testid="stFileUploaderDropzoneInstructions"] button:hover {
        background-color: #0D964D !important;
    }
</style>
""", unsafe_allow_html=True)

sarvam_key = get_sarvam_api_key()

# --- Left Sidebar: Branding & Meeting History ---
with st.sidebar:
    st.markdown('<div class="sidebar-title">BaatChit AI</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-subtitle">Turn conversations into clear meeting minutes.</div>', unsafe_allow_html=True)

    if sarvam_key:
        st.markdown('<div class="status-pill-ok">● Audio transcription configured</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-pill-off">● Audio transcription unavailable</div>', unsafe_allow_html=True)
    st.markdown('<div style="margin-bottom: 1rem;"></div>', unsafe_allow_html=True)

    st.subheader('💬 Meeting History')
    if st.button('➕ New Meeting', use_container_width=True, type='primary'):
        if 'mom' in st.session_state and st.session_state.get('transcript'):
            entry = {
                'title': st.session_state.mom.get('title', 'Meeting'),
                'date': st.session_state.mom.get('date', ''),
                'transcript': st.session_state.transcript,
                'mom': st.session_state.mom,
                'source': st.session_state.get('source')
            }
            history = [h for h in st.session_state.get('history', []) if h.get('source') != entry['source']]
            st.session_state['history'] = [entry] + history
        st.session_state.pop('transcript', None)
        st.session_state.pop('mom', None)
        st.session_state.pop('source', None)
        st.session_state.pop('active_audio', None)
        st.session_state.pop('active_source_name', None)
        st.rerun()

    st.markdown('---')
    if 'history' not in st.session_state:
        st.session_state['history'] = []

    if st.session_state['history']:
        for idx, item in enumerate(st.session_state['history']):
            item_title = item.get('title', 'Untitled Meeting')
            item_date = item.get('date', '')
            label = f"📄 {item_title}" + (f" ({item_date})" if item_date else "")
            if st.button(label, key=f"hist_btn_{idx}", use_container_width=True):
                st.session_state['transcript'] = item['transcript']
                st.session_state['mom'] = item['mom']
                st.session_state['source'] = item.get('source')
                st.rerun()
    else:
        st.caption('No saved meetings yet. Completed minutes will appear here.')

# --- Main Screen ---
# 1. Collapsible Meeting Details Panel
with st.expander('📋 Meeting Details & Parameters', expanded=True):
    col1, col2 = st.columns(2)
    with col1:
        title = st.text_input('Title', 'Team meeting', key='title_input')
        date = st.text_input('Meeting date (optional)', key='date_input')
    with col2:
        people = st.text_input('Participants, comma separated', help='Use spellings exactly as they appear in the transcript to match task owners.', key='people_input')
        method = st.selectbox('Local summary method', ['Local LSTM with attention', 'Original-sentence extraction'], key='method_select')

    with st.expander('Advanced settings', expanded=False):
        acol1, acol2, acol3 = st.columns(3)
        with acol1:
            language = st.selectbox('Audio language', ['unknown', 'hi-IN', 'en-IN'], key='lang_select')
        with acol2:
            mode = st.selectbox('Transcript format', ['codemix', 'transcribe', 'translit'], key='mode_select')
        with acol3:
            checkpoint = st.text_input('Local model path', 'models/summarizer.pt', key='ckpt_input')

# Auto-save generated minutes to history when present
if 'mom' in st.session_state and st.session_state.get('transcript'):
    entry = {
        'title': st.session_state.mom.get('title', 'Meeting'),
        'date': st.session_state.mom.get('date', ''),
        'transcript': st.session_state.transcript,
        'mom': st.session_state.mom,
        'source': st.session_state.get('source')
    }
    history = [h for h in st.session_state.get('history', []) if h.get('source') != entry['source']]
    st.session_state['history'] = [entry] + history

# 2. Main Tabs
workspace, analysis = st.tabs(['Workspace', 'NLP analysis'])

with workspace:
    with st.container(border=True):
        st.markdown('### 1. Recording')

        # 1. Clean Browser Microphone Recorder Component
        rec_data = audio_recorder(key='custom_mic_recorder_widget')

        # Single Active Audio Source Logic: new recorded audio updates session_state
        if rec_data and isinstance(rec_data, dict) and 'audio_b64' in rec_data:
            ts = rec_data.get('timestamp')
            if ts != st.session_state.get('last_rec_ts'):
                try:
                    raw_bytes = base64.b64decode(rec_data['audio_b64'])
                    raw_mime = rec_data.get('mime_type', 'audio/webm')
                    audio_bytes, mime_type, fname = fix_audio_bytes(raw_bytes, raw_mime)
                    recorded_obj = RecordedAudio(audio_bytes, mime_type, fname)
                    st.session_state['active_audio'] = recorded_obj
                    st.session_state['last_rec_ts'] = ts
                    st.session_state['active_source_name'] = 'Recorded Audio'
                    st.rerun()
                except Exception as exc:
                    st.error(f"Failed to process recorded audio: {exc}")

        # 2. Compact Audio Player preview directly beneath recorder (only if audio exists)
        active_audio = st.session_state.get('active_audio')
        if active_audio:
            st.markdown('<div style="max-width: 550px; margin: 0.8rem auto 0.5rem auto;">', unsafe_allow_html=True)
            audio_bytes = active_audio.getvalue() if hasattr(active_audio, 'getvalue') else active_audio
            audio_mime = getattr(active_audio, 'type', 'audio/webm')
            st.audio(audio_bytes, format=audio_mime)
            col_info, col_reset = st.columns([3, 1])
            with col_info:
                if st.session_state.get('active_source_name'):
                    st.caption(f"Active audio preview: **{st.session_state['active_source_name']}**")
            with col_reset:
                if st.button('🔄 Record again', key='clear_rec_action', type='secondary'):
                    st.session_state.pop('active_audio', None)
                    st.session_state.pop('last_rec_ts', None)
                    st.session_state.pop('active_source_name', None)
                    st.rerun()
            st.markdown('</div>', unsafe_allow_html=True)

        # 3. "OR UPLOAD AUDIO" Divider with horizontal lines
        st.markdown('<div class="or-divider">OR UPLOAD AUDIO</div>', unsafe_allow_html=True)

        # 4. Upload Box Matching Layout
        upload = st.file_uploader(
            'Upload meeting recording',
            type=['wav', 'mp3', 'm4a', 'ogg', 'flac', 'webm'],
            label_visibility='collapsed',
            help='Supports WAV, MP3, M4A, OGG, FLAC, WEBM (up to 60 minutes)'
        )

        # Single Active Audio Source Logic: new upload replaces recording
        if upload and upload != st.session_state.get('last_upload'):
            st.session_state['active_audio'] = upload
            st.session_state['last_upload'] = upload
            st.session_state['active_source_name'] = upload.name
            st.rerun()

        # Transcribe Action
        audio_to_transcribe = st.session_state.get('active_audio')
        st.markdown('<div style="margin-top: 1.5rem; text-align: left;">', unsafe_allow_html=True)
        if sarvam_key:
            if st.button('Transcribe audio', disabled=(audio_to_transcribe is None), type='secondary'):
                try:
                    progress_bar = st.progress(0.0)
                    with st.spinner('Transcribing audio via Sarvam STT…'):
                        fname = getattr(audio_to_transcribe, 'name', 'recording.wav')
                        text, segments = transcribe(audio_to_transcribe.getvalue(), fname, sarvam_key, language, mode, progress_bar.progress)
                    st.session_state['transcript'] = text
                    st.session_state['segments'] = segments
                    st.session_state.pop('mom', None)
                    st.success('Audio transcribed successfully.')
                except Exception as exc:
                    st.error(str(exc))
        else:
            st.button('Transcribe audio', disabled=True, type='secondary')
            st.info('Audio transcription is unavailable because `SARVAM_API_KEY` is not set in `.env` or Streamlit secrets. You can still paste or edit transcripts manually below.')
        st.markdown('</div>', unsafe_allow_html=True)

    with st.container(border=True):
        st.markdown('### 2. Transcript')
        st.caption('Paste a transcript directly or edit the audio transcription below. Edits are preserved across reruns.')
        st.text_area('Transcript text', key='transcript', height=260, placeholder='Paste meeting transcript here...')

        if st.button('Generate local minutes', type='primary'):
            transcript_text = st.session_state.get('transcript', '').strip()
            if not transcript_text:
                st.error('Transcript is empty. Please upload audio, transcribe, or paste text above.')
            else:
                try:
                    with st.spinner('Generating meeting minutes locally…'):
                        if method == 'Local LSTM with attention':
                            from model import load, summarize
                            summary = summarize(transcript_text, load(checkpoint))
                        else:
                            summary = extractive_summary(transcript_text)
                        st.session_state['mom'] = minutes(transcript_text, summary, title, date, people, method)
                        st.session_state['source'] = (transcript_text, title, date, people, method, checkpoint)
                        entry = {
                            'title': title,
                            'date': date,
                            'transcript': transcript_text,
                            'mom': st.session_state.mom,
                            'source': st.session_state['source']
                        }
                        history = [h for h in st.session_state.get('history', []) if h.get('source') != entry['source']]
                        st.session_state['history'] = [entry] + history
                except Exception as exc:
                    st.error(str(exc))

    with st.container(border=True):
        st.markdown('### 3. Meeting minutes')
        if 'mom' in st.session_state:
            mom = st.session_state.mom
            current_source = (st.session_state.get('transcript', ''), title, date, people, method, checkpoint)
            if current_source != st.session_state.get('source'):
                st.warning('Transcript, meeting details, model path, or summary method changed. Click "Generate local minutes" again to update results.')

            st.caption('Review generated summary and rule-based extractions before using these minutes.')

            st.markdown('#### Summary')
            st.write(mom.get('summary') or 'Not specified')

            st.markdown('#### Decisions')
            decisions = mom.get('decisions', [])
            if decisions:
                for item in decisions:
                    st.markdown(f'- {item}')
            else:
                st.write('Not specified')

            st.markdown('#### Action Items')
            actions = mom.get('action_items', [])
            if actions:
                actions_df = pd.DataFrame([
                    {
                        'Task': item.get('task', 'Not specified'),
                        'Owner': item.get('owner', 'Not specified'),
                        'Deadline': item.get('deadline', 'Not specified'),
                        'Evidence': item.get('evidence', 'Not specified')
                    }
                    for item in actions
                ])
                st.dataframe(actions_df, hide_index=True, use_container_width=True)
            else:
                st.write('Not specified')

            st.markdown('#### Open Questions')
            questions = mom.get('open_questions', [])
            if questions:
                for q in questions:
                    st.markdown(f'- {q}')
            else:
                st.write('Not specified')

            st.markdown('---')
            st.markdown('#### Downloads')
            dcol1, dcol2, dcol3 = st.columns(3)
            with dcol1:
                st.download_button('Download minutes (.md)', markdown(mom), 'minutes.md', 'text/markdown', use_container_width=True)
            with dcol2:
                st.download_button('Download structured JSON', json.dumps(mom, ensure_ascii=False, indent=2), 'minutes.json', 'application/json', use_container_width=True)
            with dcol3:
                st.download_button('Download transcript (.txt)', st.session_state.get('transcript', ''), 'transcript.txt', 'text/plain', use_container_width=True)
        else:
            st.info('No meeting minutes generated yet. Provide audio or transcript above and click **Generate local minutes**.')

with analysis:
    st.subheader('NLP Analysis')
    text = st.session_state.get('transcript', '')
    if text:
        stats = analyze(text)
        cols = st.columns(3)
        cols[0].metric('Words', stats['words'])
        cols[1].metric('Vocabulary', stats['vocabulary'])
        cols[2].metric('Sentences', stats['sentences'])

        for n, counts in stats['ngrams'].items():
            with st.expander(f'{n}-gram frequencies', expanded=(n == '1')):
                st.dataframe(pd.DataFrame(counts, columns=['phrase', 'count']), hide_index=True, use_container_width=True)

        lang = st.selectbox('Local POS / lemma model', ['hi', 'en'])
        if st.button('Run POS and lemmatization'):
            try:
                st.dataframe(linguistic(text, lang), hide_index=True, use_container_width=True)
            except Exception as exc:
                st.error(f'{exc}. Install optional NLP dependencies and download Stanza models; see README.')


        st.caption('Keep stopwords, negation, dates and word forms in model input. Hindi models perform less reliably on Romanized Hinglish.')
    else:
        st.info('Add a transcript in the Workspace tab.')

