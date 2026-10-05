import argparse
import json
import random
from collections import Counter
from pathlib import Path

import pandas as pd
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader

from pipeline import clean, tokens


class Summarizer(nn.Module):
    def __init__(self, vocabulary, embedding=128, hidden=256):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary, embedding, padding_idx=0)
        self.encoder = nn.LSTM(embedding, hidden, batch_first=True)
        self.decoder = nn.LSTM(embedding, hidden, batch_first=True)
        self.output = nn.Linear(hidden * 2, vocabulary)

    def encode(self, source):
        lengths = source.ne(0).sum(1)
        encoded, _ = self.encoder(self.embedding(source))
        # Gather the last real token, so padding never initializes the decoder.
        hidden = encoded[torch.arange(len(source), device=source.device), lengths-1].unsqueeze(0)
        return encoded, (hidden, torch.zeros_like(hidden)), source.eq(0)

    def step(self, word, state, encoded, mask):
        decoded, state = self.decoder(self.embedding(word).unsqueeze(1), state)
        scores = torch.bmm(encoded, decoded.transpose(1, 2)).squeeze(2)
        weights = scores.masked_fill(mask, -1e9).softmax(1)
        context = torch.bmm(weights.unsqueeze(1), encoded)
        return self.output(torch.cat([decoded, context], 2)).squeeze(1), state

    def forward(self, source, target):
        encoded, state, mask = self.encode(source)
        decoded, _ = self.decoder(self.embedding(target[:, :-1]), state)
        scores = torch.bmm(decoded, encoded.transpose(1, 2)).masked_fill(mask.unsqueeze(1), -1e9)
        context = torch.bmm(scores.softmax(2), encoded)
        return self.output(torch.cat([decoded, context], 2))


def read_data(path):
    frame = pd.read_csv(path).dropna(subset=['transcript', 'summary'])
    frame = frame[['transcript', 'summary']].map(lambda x: clean(str(x)))
    return frame[(frame.transcript.str.len() > 0) & (frame.summary.str.len() > 0)].drop_duplicates()


def encode(text, vocab, limit):
    return torch.tensor([2] + [vocab.get(w, 1) for w in tokens(text)[:limit-2]] + [3])


def batch(rows):
    return tuple(pad_sequence(items, batch_first=True) for items in zip(*rows))


class Buckets:
    def __init__(self, rows, size, shuffle):
        self.rows, self.size, self.shuffle = rows, size, shuffle

    def __iter__(self):
        order = sorted(range(len(self.rows)), key=lambda i: len(self.rows[i][0]))
        batches = [order[i:i+self.size] for i in range(0, len(order), self.size)]
        if self.shuffle:
            random.shuffle(batches)
        return iter(batches)

    def __len__(self):
        return (len(self.rows)+self.size-1)//self.size


def train(args):
    torch.manual_seed(42)
    torch.set_num_threads(args.threads)
    random.seed(42)
    train_frame, valid_frame = read_data(args.train), read_data(args.valid)
    if train_frame.empty or valid_frame.empty:
        raise ValueError('Training and validation files need non-empty transcript/summary pairs.')
    if set(train_frame.transcript) & set(valid_frame.transcript):
        raise ValueError('Training/validation transcript overlap. Split by meeting, not summary/query row.')
    counts = Counter(w for text in train_frame.to_numpy().ravel() for w in tokens(text))
    vocab = dict(zip(['<pad>', '<unk>', '<bos>', '<eos>'], range(4)))
    for word, _ in counts.most_common(args.vocab):
        if word not in vocab:
            vocab[word] = len(vocab)
    loaders = []
    for i, frame in enumerate((train_frame, valid_frame)):
        truncated = sum(len(tokens(t)) > args.source_length-2 or len(tokens(s)) > args.target_length-2
                        for t, s in frame.itertuples(index=False, name=None))
        print(f"{'Train' if i == 0 else 'Validation'}: {truncated}/{len(frame)} pairs exceed configured lengths.")
        rows = [(encode(t, vocab, args.source_length), encode(s, vocab, args.target_length))
                for t, s in frame.itertuples(index=False, name=None)]
        loaders.append(DataLoader(rows, batch_sampler=Buckets(rows, args.batch_size, i == 0), collate_fn=batch))
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    config = {'embedding': args.embedding, 'hidden': args.hidden}
    model = Summarizer(len(vocab), **config).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0, reduction='sum')
    best, history, stale = float('inf'), [], 0
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        losses = []
        for split, loader in enumerate(loaders):
            model.train(split == 0)
            total, count = 0., 0
            with torch.set_grad_enabled(split == 0):
                for source, target in loader:
                    source, target = source.to(device), target.to(device)
                    logits = model(source, target)
                    loss = criterion(logits.reshape(-1, len(vocab)), target[:, 1:].reshape(-1))
                    size = target[:, 1:].ne(0).sum().item()
                    if split == 0:
                        optimizer.zero_grad()
                        (loss / size).backward()
                        nn.utils.clip_grad_norm_(model.parameters(), 1.)
                        optimizer.step()
                    total += loss.item()
                    count += size
            losses.append(total / count)
        history.append({'epoch': epoch+1, 'train_loss': losses[0], 'valid_loss': losses[1]})
        print(history[-1], flush=True)
        if losses[1] < best:
            best = losses[1]
            stale = 0
            torch.save({'state': model.cpu().state_dict(), 'vocab': vocab, 'config': config,
                        'source_length': args.source_length, 'target_length': args.target_length,
                        'epoch': epoch+1, 'validation_loss': best, 'architecture': 'Luong attention LSTM'}, args.output)
            model.to(device)
        else:
            stale += 1
        Path(args.output).with_suffix('.json').write_text(json.dumps(history, indent=2))
        if stale >= args.patience:
            print('Early stopping: validation loss stopped improving.', flush=True)
            break
def load(path='models/summarizer.pt'):
    torch.set_num_threads(2)
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = Summarizer(len(checkpoint['vocab']), **checkpoint['config'])
    model.load_state_dict(checkpoint['state'])
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def summarize(text, loaded):
    model, checkpoint = loaded
    vocab = checkpoint['vocab']
    words = tokens(text)
    if not words:
        raise ValueError('Transcript is empty.')
    if len(words) > checkpoint['source_length']-2:
        limit = checkpoint['source_length']-2
        return '\n'.join(summarize(' '.join(words[i:i+limit]), loaded) for i in range(0, len(words), limit))
    source = encode(text, vocab, checkpoint['source_length']).unsqueeze(0)
    encoded, state, mask = model.encode(source)
    reverse = {i: word for word, i in vocab.items()}
    word, output = torch.tensor([2]), []
    for _ in range(checkpoint['target_length']-1):
        logits, state = model.step(word, state, encoded, mask)
        logits[:, :3] = -1e9
        # Block repeated trigrams, a common greedy-decoding failure in small LSTMs.
        if len(output) >= 2:
            for i in range(len(output)-2):
                if output[i:i+2] == output[-2:]:
                    logits[0, vocab.get(output[i+2], 1)] = -1e9
        word = logits.argmax(1)
        if word.item() == 3:
            break
        output.append(reverse[word.item()])
    if not output:
        raise ValueError('Model produced an empty summary. Train on more suitable data.')
    return ' '.join(output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train a local LSTM encoder-decoder with dot-product attention.')
    parser.add_argument('--train', required=True)
    parser.add_argument('--valid', required=True)
    parser.add_argument('--output', default='models/summarizer.pt')
    for name, default in [('epochs', 20), ('batch-size', 8), ('vocab', 16000),
                          ('source-length', 8192), ('target-length', 320), ('embedding', 96), ('hidden', 128),
                          ('threads', 4), ('patience', 4)]:
        parser.add_argument('--' + name, type=int, default=default)
    parser.add_argument('--lr', type=float, default=0.001)
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.embedding, args.hidden, args.vocab) < 1 or min(args.source_length, args.target_length) < 3:
        parser.error('Counts must be positive and sequence lengths at least 3.')
    train(args)
