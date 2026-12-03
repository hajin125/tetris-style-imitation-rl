"""Shared architecture lookup for training, inference, and RL policies."""
import inspect
from importlib import import_module
import torch.nn as nn
from .spatial_policy import SpatialPolicy
from .spatial_policy_v4 import SpatialPolicyV4
from .spatial_policy_v5 import SpatialAfterstateV5
from .afterstate_policy import AfterstatePolicy


MODEL_TYPES = {
    'v3': SpatialPolicy,
    'v4': SpatialPolicyV4,
    'v5': AfterstatePolicy,
    'v5_hybrid': SpatialAfterstateV5,
}

MODEL_ALIASES = {
    'spatial': 'v3',
    'spatial_v4': 'v4',
    'afterstate': 'v5',
    'spatial_afterstate': 'v5_hybrid',
}


def canonical_model_name(name):
    if not isinstance(name, str) or not name:
        raise ValueError('Model name must be a nonempty string')
    return MODEL_ALIASES.get(name, name)


def model_class(name):
    name = canonical_model_name(name)
    if name in MODEL_TYPES:
        return MODEL_TYPES[name]
    if ':' not in name:
        raise ValueError(f'Unknown model {name!r}; supported: {sorted(MODEL_TYPES)} or module:Class')
    module, class_name = name.split(':', 1)
    try:
        cls = getattr(import_module(module), class_name)
    except (ImportError, AttributeError) as exc:
        raise ValueError(f'Cannot import model {name!r}: {exc}') from exc
    if not inspect.isclass(cls) or not issubclass(cls, nn.Module):
        raise ValueError('A custom model must be a torch.nn.Module class')
    return cls


def validated_model_args(name, args=None):
    if args is not None and not isinstance(args, dict):
        raise ValueError('model_args must be a JSON object')
    args = dict(args or {})
    cls = model_class(name)
    try:
        inspect.signature(cls).bind(**args)
    except TypeError as exc:
        raise ValueError(f'Invalid arguments for {name}: {exc}') from exc
    if cls in MODEL_TYPES.values():
        for key, value in args.items():
            parameter = inspect.signature(cls).parameters[key]
            if type(parameter.default) is int and (type(value) is not int or value <= 0):
                raise ValueError(f'{key} must be a positive integer')
            if type(parameter.default) is bool and type(value) is not bool:
                raise ValueError(f'{key} must be a boolean')
            if key in {'dropout', 'label_smoothing'} and (type(value) not in (int, float) or not 0 <= value < 1):
                raise ValueError(f'{key} must be between zero (inclusive) and one (exclusive)')
    return args


def effective_model_args(name, args=None):
    cls = model_class(name)
    result = {key: p.default for key, p in inspect.signature(cls).parameters.items()
              if p.default is not inspect.Parameter.empty}
    result.update(validated_model_args(name, args))
    return result


def model_catalog():
    return {name: {
        'aliases': [alias for alias, target in MODEL_ALIASES.items() if target == name],
        'class': f'{cls.__module__}:{cls.__name__}',
        'defaults': effective_model_args(name),
    } for name, cls in MODEL_TYPES.items()}
