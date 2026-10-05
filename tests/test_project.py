import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from pydub import AudioSegment
from streamlit.testing.v1 import AppTest

from model import Summarizer
from pipeline import clean, classify_ner_error, extractive_summary, minutes, rouge, rule_based_entities, tokens, transcribe


class ProjectTests(unittest.TestCase):
    def test_hindi_rouge(self):
        text = 'नुपूर सोमवार तक रिपोर्ट तैयार करेगी'
        self.assertEqual(tokens(text)[0], 'नुपूर')
        self.assertEqual(rouge(text, text)['rougeL']['f1'], 1.)
        self.assertEqual(rouge('रिपोर्ट तैयार', 'बैठक समाप्त')['rouge1']['f1'], 0.)
        self.assertNotIn('।', tokens('रिपोर्ट।'))

    def test_real_split(self):
        import pandas as pd
        frames = [pd.read_csv(f'data/real/{name}.csv') for name in ('train', 'valid', 'test')]
        for i in range(3):
            for j in range(i+1, 3):
                self.assertFalse(set(frames[i].transcript) & set(frames[j].transcript))
                self.assertFalse(set(frames[i].split_group) & set(frames[j].split_group))
        self.assertEqual(sum(map(len, frames)), 1574)

    def test_extraction(self):
        text = 'Nupoor will send the report by Monday. Hansa will not send slides. टीम ने तय किया कि समीक्षा मंगलवार को होगी।'
        result = minutes(text, 'Report is due.', people='Nupoor,Hansa')
        self.assertEqual(len(result['action_items']), 1)
        self.assertEqual(result['action_items'][0]['owner'], 'Nupoor')
        self.assertEqual(result['action_items'][0]['deadline'], 'by Monday')
        self.assertEqual(len(result['decisions']), 1)
        self.assertEqual(clean('a  b\n\nc'), 'a b\nc')
        self.assertTrue(all(s in text for s in extractive_summary(text).splitlines()))

    def test_audio_chunk_contract(self):
        wav = io.BytesIO()
        AudioSegment.silent(duration=61000).export(wav, format='wav')
        with patch('pipeline.post', return_value={'transcript': 'रिपोर्ट तैयार'}) as request:
            _, segments = transcribe(wav.getvalue(), 'test.wav', 'fake-key')
        self.assertEqual(request.call_count, 3)
        self.assertEqual(segments[-1]['end'], 61.)
        for call in request.call_args_list:
            self.assertEqual(call.args[0], '/speech-to-text')
            chunk = AudioSegment.from_file(io.BytesIO(call.kwargs['files']['file'][1]), format='wav')
            self.assertLessEqual(len(chunk), 25000)

    def test_padding_attention(self):
        model = Summarizer(20, embedding=8, hidden=16)
        source = torch.tensor([[2, 5, 3, 0], [2, 6, 7, 3]])
        target = torch.tensor([[2, 5, 3], [2, 6, 3]])
        logits = model(source, target)
        self.assertEqual(tuple(logits.shape), (2, 2, 20))
        self.assertTrue(torch.isfinite(logits).all())
        logits.sum().backward()
        model.eval()
        encoded, state, mask = model.encode(source)
        step, _ = model.step(target[:, 0], state, encoded, mask)
        self.assertTrue(torch.allclose(step, model(source, target)[:, 0], atol=1e-5))

    def test_app(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        app.text_area[0].input('नुपूर सोमवार तक रिपोर्ट तैयार करेगा।').run()
        with patch('pipeline.post', side_effect=AssertionError('Summary must stay local')) as request:
            next(button for button in app.button if button.label == 'Generate local minutes').click().run(timeout=30)
            request.assert_not_called()
        self.assertEqual(len(app.exception), 0)
        self.assertIn('mom', app.session_state)
        next(s for s in app.selectbox if s.label == 'Local summary method').select('Original-sentence extraction').run()
        next(button for button in app.button if button.label == 'Generate local minutes').click().run(timeout=30)
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(app.session_state['mom']['summarizer'], 'Original-sentence extraction')

    def test_app_missing_key_behaviour(self):
        with patch.dict(os.environ, {'SARVAM_API_KEY': ''}, clear=False):
            with patch('streamlit.secrets', {}, create=True):
                app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                transcribe_btn = next(b for b in app.button if b.label == 'Transcribe audio')
                self.assertTrue(transcribe_btn.disabled)
                # Manual transcript still works without key
                app.text_area[0].input('टीम ने निर्णय लिया कि बैठक 5 बजे होगी।').run()
                next(button for button in app.button if button.label == 'Generate local minutes').click().run(timeout=30)
                self.assertEqual(len(app.exception), 0)
                self.assertIn('mom', app.session_state)

    def test_app_rerun_persistence_and_downloads(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / 'app.py')).run(timeout=30)
        sample = 'नुपूर रिपोर्ट भेजेगी।'
        app.text_area[0].input(sample).run()
        next(button for button in app.button if button.label == 'Generate local minutes').click().run(timeout=30)
        self.assertEqual(app.session_state['transcript'], sample)
        self.assertIn('mom', app.session_state)
        # Verify download buttons are created
        download_labels = [b.label for b in app.download_button]
        self.assertTrue(any('Download minutes' in l for l in download_labels))
        self.assertTrue(any('Download structured JSON' in l for l in download_labels))
        self.assertTrue(any('Download transcript' in l for l in download_labels))

    def test_ner_error_classification(self):
        dep_err = ModuleNotFoundError("No module named 'transformers'")
        self.assertIn("Optional NLP dependencies", classify_ner_error(dep_err, 'ai4bharat/IndicNER'))

        gated_err = OSError("You are trying to access a gated repo... 401 Client Error. Please log in.")
        self.assertIn("Access denied to model 'ai4bharat/IndicNER' (401/403 Gated Repository)", classify_ner_error(gated_err, 'ai4bharat/IndicNER'))

        net_err = OSError("Failed to establish a new connection: Connection refused")
        self.assertIn("Network or download error", classify_ner_error(net_err, 'ai4bharat/IndicNER'))

    def test_rule_based_entities(self):
        text = "Nupoor and Dr. Sharma met in Delhi on Monday with Sarvam team to discuss 500 rupees."
        res = rule_based_entities(text, 'en', participants='Nupoor')
        self.assertTrue(any(r['text'] == 'Nupoor' and r['type'] == 'PER' and r['method'] == 'Rule-based NER' for r in res))
        self.assertTrue(any(r['type'] == 'DATE' for r in res))
        self.assertTrue(any(r['type'] == 'LOC' for r in res))
        self.assertTrue(any(r['type'] == 'ORG' for r in res))


if __name__ == '__main__':
    unittest.main()
