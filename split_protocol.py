"""Keep held-out matches and their encoded decisions fixed as training data grows."""
import hashlib
import json
from pathlib import Path
import numpy as np
from dataset import FEATURE_SCHEMA, encoded_shard_fingerprint


def read_split_reference(path):
    raw = Path(path).read_bytes()
    config = json.loads(raw.decode('utf-8-sig'))
    required = ('feature_schema', 'splits', 'sources', 'content_fingerprint')
    if not isinstance(config, dict) or any(key not in config for key in required):
        raise ValueError('Split reference must be a completed run config with source and encoded fingerprints')
    reference = {key: config[key] for key in required}
    reference['content_fingerprint'] = config.get('base_content_fingerprint') or config['content_fingerprint']
    reference['player'] = config.get('player', '5han')
    reference['split_samples'] = config.get('split_samples', {})
    reference['path'] = str(path)
    reference['sha256'] = hashlib.sha256(raw).hexdigest()
    return reference


def source_name(source):
    # Configs can be copied between Windows and Linux without changing identity.
    return str(source['file']).replace('\\', '/').rsplit('/', 1)[-1]


def split_with_reference(dataset, reference, player):
    if reference['feature_schema'] != FEATURE_SCHEMA or reference['player'] != player:
        raise ValueError('Split reference feature schema or player differs from this experiment')
    groups = reference['splits']
    if set(groups) != {'train', 'validation', 'test'}:
        raise ValueError('Split reference requires train, validation, and test groups')
    partitions = {key: set(value) for key, value in groups.items()}
    if any(not value or len(value) != len(groups[key]) for key, value in partitions.items()):
        raise ValueError('Split reference partitions must be nonempty without duplicates')
    all_original = set().union(*partitions.values())
    if sum(map(len, partitions.values())) != len(all_original):
        raise ValueError('Split reference partitions overlap')
    sources = getattr(dataset, 'sources', [])
    paths = getattr(dataset, 'cache_paths', [])
    if len(sources) != len(paths):
        raise ValueError('Dataset has no complete source-to-cache provenance')
    lookup = {}
    for source, path in zip(sources, paths):
        name = source_name(source)
        if name in lookup:
            raise ValueError('Dataset source filenames are ambiguous')
        lookup[name] = (source, path)
    original_paths, original_groups = [], set()
    seen = set()
    for source in reference['sources']:
        name = source_name(source)
        if name in seen or name not in lookup or lookup[name][0]['sha256'] != source['sha256']:
            raise ValueError('Split reference replay sources are missing, duplicated, or changed')
        seen.add(name)
        path = lookup[name][1]
        original_paths.append(path)
        with np.load(path, allow_pickle=False) as shard:
            if len(shard['offsets']) > 1:
                original_groups.add(str(shard['group']))
    if original_groups != all_original:
        raise ValueError('Split reference groups differ from its verified replay sources')
    if encoded_shard_fingerprint(original_paths) != reference['content_fingerprint']:
        raise ValueError('Split reference encoded inputs or labels changed')
    actual = set(dataset.groups)
    if not all_original <= actual:
        raise ValueError('Split reference matches are missing from this dataset')
    partitions['train'] |= actual - all_original
    indices = {key: [i for i, group in enumerate(dataset.groups) if group in selected]
               for key, selected in partitions.items()}
    for key in ('validation', 'test'):
        expected = reference.get('split_samples', {}).get(key)
        if expected is not None and expected != len(indices[key]):
            raise ValueError(f'Split reference {key} sample count changed')
    return indices, {key: sorted(value) for key, value in partitions.items()}
