import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from model import load, read_data, summarize
from pipeline import rouge

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('test_csv')
    parser.add_argument('--model', default='models/summarizer.pt')
    parser.add_argument('--output', default='results')
    args = parser.parse_args()
    torch.set_num_threads(2)
    loaded, rows = load(args.model), []
    for text, reference in read_data(args.test_csv).itertuples(index=False, name=None):
        try:
            prediction = summarize(text, loaded)
            scores = rouge(reference, prediction)
            rows.append({'reference': reference, 'prediction': prediction,
                         **{k: v['f1'] for k, v in scores.items()}, 'error': ''})
        except ValueError as exc:
            rows.append({'reference': reference, 'prediction': '', 'error': str(exc)})
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise ValueError('Test set has no valid pairs.')
    Path(args.output).mkdir(parents=True, exist_ok=True)
    frame.to_csv(Path(args.output)/'predictions.csv', index=False)
    result = {'total': len(rows), 'evaluated': int((frame.error == '').sum()),
              'skipped': int((frame.error != '').sum()),
              'mean_f1': {k: float(frame[k].mean()) for k in ('rouge1', 'rouge2', 'rougeL') if k in frame}}
    (Path(args.output)/'metrics.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
