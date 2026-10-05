"""Clean an already translated CSV; split by meeting, never by query-summary row."""
import argparse
import json
import random
import hashlib
from collections import defaultdict
from pathlib import Path

import pandas as pd

from pipeline import analyze, clean, tokens


def overlap_groups(texts):
    """Conservative heuristic: join duplicates and excerpts sharing 40 consecutive words."""
    parents = list(range(len(texts)))
    def root(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    def join(a, b):
        parents[root(b)] = root(a)
    shingles, exact = defaultdict(set), {}
    for i, text in enumerate(texts):
        if text in exact:
            join(i, exact[text])
        exact[text] = i
        words = tokens(text)
        for start in range(len(words)-39):
            signature = hashlib.blake2b(' '.join(words[start:start+40]).encode(), digest_size=8).digest()
            shingles[signature].add(i)
    for matches in shingles.values():
        # Extremely common boilerplate should not merge unrelated meetings.
        if 1 < len(matches) <= 8:
            matches = list(matches)
            for other in matches[1:]:
                join(matches[0], other)
    return [f'overlap-{root(i)}' for i in range(len(texts))]

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('csv', help='Columns: transcript, summary; optional meeting_id')
    parser.add_argument('--output', default='data')
    args = parser.parse_args()
    frame = pd.read_csv(args.csv).rename(columns={'meeting_transcript': 'transcript'})
    original = len(frame)
    frame = frame.dropna(subset=['transcript', 'summary'])
    for col in ('transcript', 'summary'):
        frame[col] = frame[col].map(lambda x: clean(str(x)))
    frame = frame[(frame.transcript.str.len() > 0) & (frame.summary.str.len() > 0)].drop_duplicates(['transcript', 'summary'])
    frame['group'] = frame.meeting_id.fillna(frame.transcript).astype(str) if 'meeting_id' in frame else overlap_groups(frame.transcript.tolist())
    if frame.groupby('transcript').group.nunique().max() > 1:
        raise ValueError('Identical transcripts have different meeting IDs. Correct IDs before splitting.')
    groups = sorted(frame.group.unique())
    if len(groups) < 10:
        raise ValueError('Provide at least 10 distinct meetings to create train/validation/test splits.')
    random.Random(42).shuffle(groups)
    # Allocate whole groups to approach row counts rather than group counts.
    split_groups = [[], [], []]
    sizes = [0, 0, 0]
    targets = [len(frame)*.7, len(frame)*.15, len(frame)*.15]
    counts = frame.group.value_counts()
    for group in sorted(groups, key=lambda g: -counts[g]):
        slot = max(range(3), key=lambda j: (targets[j]-sizes[j])/targets[j])
        split_groups[slot].append(group)
        sizes[slot] += int(counts[group])
    Path(args.output).mkdir(parents=True, exist_ok=True)
    for name, subset in zip(('train', 'valid', 'test'), split_groups):
        frame[frame.group.isin(subset)].rename(columns={'group': 'split_group'}).to_csv(Path(args.output)/f'{name}.csv', index=False)
    eda = {'source_rows': original, 'usable_rows': len(frame), 'groups': len(groups),
           'split_counts': dict(zip(('train', 'valid', 'test'), sizes)),
           'largest_group': int(counts.max()),
           'split_method': 'provided meeting IDs' if 'meeting_id' in frame else 'exact duplicates and shared 40-word spans',
           'limitation': 'Original meeting IDs absent: overlap grouping cannot guarantee independent meetings.' if 'meeting_id' not in frame else '',
           'transcript_words': frame.transcript.map(lambda s: analyze(s)['words']).describe().to_dict(),
           'summary_words': frame.summary.map(lambda s: analyze(s)['words']).describe().to_dict(),
           'corpus': analyze('\n'.join(frame.transcript))}
    (Path(args.output)/'eda.json').write_text(json.dumps(eda, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'Prepared {len(frame)} pairs in {len(groups)} split groups in {args.output}.')
