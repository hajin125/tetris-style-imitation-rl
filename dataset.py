"""Shared, normalized features for training and inference (schema v3)."""
import bisect
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset
from parser.tetrio_replay import MultiplayerLeagueParser

FEATURE_SCHEMA = 3
ENCODED_KEYS = ('board', 'opp_board', 'current_piece', 'hold_piece', 'next_queue', 'history',
    'history_lengths', 'incoming_garbage', 'state_features', 'cand_piece', 'cand_rot',
    'cand_x', 'cand_y', 'cand_hold_used', 'cand_features', 'cand_col_deltas', 'target_idx')


def encoded_shard_fingerprint(paths):
    """Hash exactly the ordered inputs, labels, and groups consumed by training."""
    digest = hashlib.sha256(b'tetris-encoded-shards-v1')
    for path in paths:
        with np.load(path, allow_pickle=False) as shard:
            keys = ('schema', 'group', 'offsets')
            if len(shard['offsets']) > 1:
                keys += ENCODED_KEYS
            for key in keys:
                array = np.ascontiguousarray(shard[key])
                digest.update(json.dumps([key, array.dtype.str, array.shape]).encode())
                digest.update(array.tobytes())
    return digest.hexdigest()


def encode_sample(sample):
    candidates = sample.candidates
    if not candidates:
        raise ValueError('Cannot encode a decision with no valid candidates')
    history = np.zeros((4, 4), dtype=np.int64)
    history[:, 0] = 7
    steps = sample.history[-4:]
    if steps:
        history[:len(steps)] = steps
    features = np.asarray([c.to_feature_vector_v1() for c in candidates], dtype=np.float32)
    features /= np.asarray([4, 1, 1, 20, 20, 40, 400, 360], dtype=np.float32)
    return {
        'board': (np.asarray(sample.board.grid, dtype=np.uint8) != 0)[None],
        'opp_board': (np.asarray(sample.opp_board.grid, dtype=np.uint8) != 0)[None],
        'current_piece': np.int64(sample.current_piece), 'hold_piece': np.int64(sample.hold_piece),
        'next_queue': np.asarray(sample.next_queue, dtype=np.int64),
        'history': history, 'history_lengths': np.int64(len(steps)),
        'incoming_garbage': np.asarray([sample.incoming_garbage / 40, sample.garbage_timer / 60], dtype=np.float32),
        'state_features': np.asarray([max(0, sample.combo + 1) / 20, sample.b2b / 20], dtype=np.float32),
        'cand_piece': np.asarray([c.piece for c in candidates], dtype=np.int64),
        'cand_rot': np.asarray([c.rot for c in candidates], dtype=np.int64),
        'cand_x': np.asarray([c.phys_x for c in candidates], dtype=np.int64),
        'cand_y': np.asarray([c.y for c in candidates], dtype=np.float32),
        'cand_hold_used': np.asarray([[c.hold_used] for c in candidates], dtype=np.float32),
        'cand_features': features,
        'cand_col_deltas': np.asarray([c.col_deltas for c in candidates], dtype=np.float32) / 40,
        'target_idx': np.int64(-1 if sample.target_candidate_idx is None else sample.target_candidate_idx),
    }


class TetrisPlacementDataset(Dataset):
    """In-memory samples; invalid examples are rejected rather than hidden."""
    def __init__(self, samples):
        for sample in samples:
            if not sample.verified or sample.target_candidate_idx is None or not sample.candidates:
                raise ValueError('Training requires verified samples with exact candidate labels')
        self.samples = list(samples)
        self.groups = [s.match_id for s in samples]

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        return encode_sample(self.samples[idx])


def collate_tetris_batch(batch):
    if not batch:
        raise ValueError('Cannot collate an empty batch')
    examples = [encode_sample(s) if hasattr(s, 'candidates') else s for s in batch]
    k = max(len(s['cand_piece']) for s in examples)
    out = {}
    for key in examples[0]:
        if key.startswith('cand_'):
            first = np.asarray(examples[0][key])
            array = np.zeros((len(examples), k, *first.shape[1:]), dtype=first.dtype)
            for i, sample in enumerate(examples):
                array[i, :len(sample[key])] = sample[key]
        else:
            array = np.stack([s[key] for s in examples])
        tensor = torch.from_numpy(array)
        out[key] = tensor.float() if key in {'board', 'opp_board'} else tensor
    out['cand_mask'] = torch.arange(k)[None] < torch.tensor([len(s['cand_piece']) for s in examples])[:, None]
    # Unlabeled decisions are accepted for inference, never converted into target 0.
    if (out['target_idx'] < 0).all():
        del out['target_idx']
    elif (out['target_idx'] < 0).any():
        raise ValueError('Cannot mix labeled and unlabeled decisions in a batch')
    return out


def source_fingerprint():
    digest = hashlib.sha256(str(FEATURE_SCHEMA).encode())
    root = Path(__file__).resolve().parent
    paths = list((root / 'engine').glob('*.py')) + list((root / 'parser').glob('*.py')) + [root / 'dataset.py']
    for path in sorted(paths):
        digest.update(path.read_bytes())
    return digest.hexdigest()[:16]


def save_shard(path, samples, reports, group):
    encoded = [encode_sample(s) for s in samples]
    offsets = np.cumsum([0] + [len(e['cand_piece']) for e in encoded], dtype=np.int64)
    arrays = {'offsets': offsets, 'group': np.asarray(group), 'schema': np.int64(FEATURE_SCHEMA),
              'reports': np.asarray(json.dumps(reports, ensure_ascii=False))}
    if encoded:
        for key in encoded[0]:
            arrays[key] = np.concatenate([e[key] for e in encoded]) if key.startswith('cand_') else np.stack([e[key] for e in encoded])
        arrays['round_ids'] = np.asarray([s.round_id for s in samples], dtype=np.int64)
        arrays['frames'] = np.asarray([s.frame for s in samples])
    with path.with_suffix('.tmp').open('wb') as handle:
        np.savez_compressed(handle, **arrays)
    path.with_suffix('.tmp').replace(path)


class CachedReplayDataset(Dataset):
    def __init__(self, paths, cache_dir='data/cache', username='5han'):
        cache = Path(cache_dir)
        cache.mkdir(parents=True, exist_ok=True)
        self.cache_dir = cache
        self.cache_paths = []
        fingerprint = source_fingerprint()
        self.shards, self.ends, self.groups, self.reports = [], [], [], []
        count = 0
        for file in paths:
            data_bytes = Path(file).read_bytes()
            content_hash = hashlib.sha256(data_bytes).hexdigest()[:16]
            name = f'{Path(file).stem}-{username}-{content_hash}-{fingerprint}.npz'
            path = cache / name
            if not path.exists():
                parser = MultiplayerLeagueParser(json.loads(data_bytes), target_username=username, strict=False)
                samples = parser.parse_match()
                save_shard(path, samples, parser.reports, str(parser.match_data.get('id', Path(file).stem)))
            self.cache_paths.append(path)
            with np.load(path, allow_pickle=False) as archive:
                shard = {key: archive[key] for key in archive.files}
            if int(shard['schema']) != FEATURE_SCHEMA:
                raise ValueError('Incompatible cached feature schema')
            self.reports.extend(json.loads(str(shard.pop('reports'))))
            n = len(shard['offsets']) - 1
            if not n:
                print(f'{Path(file).name}: 0 verified decisions (see preprocessing report)', flush=True)
                continue
            self.shards.append(shard)
            count += n
            self.ends.append(count)
            self.groups.extend([str(shard['group'])] * n)
            print(f'{Path(file).name}: {n} verified decisions', flush=True)
        self.fingerprint = fingerprint
        self.content_fingerprint = encoded_shard_fingerprint(self.cache_paths)

    def __len__(self):
        return self.ends[-1] if self.ends else 0

    def __getitem__(self, idx):
        if idx < 0 or idx >= len(self):
            raise IndexError(idx)
        si = bisect.bisect_right(self.ends, idx)
        local = idx - (self.ends[si - 1] if si else 0)
        shard = self.shards[si]
        start, end = shard['offsets'][local:local + 2]
        return {k: shard[k][start:end] if k.startswith('cand_') else shard[k][local] for k in ENCODED_KEYS}
