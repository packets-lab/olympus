"""State-representation plugin helpers.

Each algorithm can override states in:
  olympus.algorithms.<algorithm>.states.<state_name>

Otherwise the loader falls back to shared states in:
  olympus.states.<state_name>

The selected state is read at model import time from SAO_STATE. This keeps
state representations hot-swappable within an algorithm while avoiding an
accidental cross-algorithm shared state contract.
"""

import importlib
import importlib.util
import os

from olympus.common.action_plugins import (
    assert_action_compatible,
    current_action_meta,
)


def current_state_name(default='default_orca') -> str:
    return os.environ.get('SAO_STATE', '').strip() or default


def _import_if_exists(module_name: str):
    try:
        spec = importlib.util.find_spec(module_name)
    except ModuleNotFoundError:
        return None
    if spec is None:
        return None
    return importlib.import_module(module_name)


def load_state_module(algorithm: str, state_name: str = None):
    state_name = (state_name or '').strip() or current_state_name()
    if '.' in state_name:
        return importlib.import_module(state_name)

    from olympus.common.registry import algorithm_package
    module_names = [
        f'{algorithm_package(algorithm)}.states.{state_name}',
        f'olympus.states.{state_name}',
    ]
    for module_name in module_names:
        module = _import_if_exists(module_name)
        if module is not None:
            return module

    raise ModuleNotFoundError(
        f'unknown state representation {state_name!r} for algorithm '
        f'{algorithm!r}; tried {", ".join(module_names)}')


def state_meta(module, state_name=None) -> dict:
    return {
        'state_name': state_name or current_state_name(),
        'state_dim': int(module.STATE_DIM),
        'state_feature_version': str(module.STATE_FEATURE_VERSION),
        'state_features': list(getattr(module, 'STATE_FEATURES', [])),
        'action_meta': current_action_meta(),
    }


def checkpoint_state_meta(ckpt: dict) -> dict:
    return dict((ckpt or {}).get('state_meta') or {})


def assert_state_compatible(current: dict, ckpt: dict, source='checkpoint') -> None:
    action = dict(current.get('action_meta') or current_action_meta())
    assert_action_compatible(action, ckpt, source=source)
    meta = checkpoint_state_meta(ckpt)
    if not meta:
        raise ValueError(f'{source} has no state metadata')

    mismatches = []
    if 'state_dim' in meta and int(meta['state_dim']) != int(current['state_dim']):
        mismatches.append(f'state_dim={meta["state_dim"]} vs {current["state_dim"]}')
    if ('state_feature_version' in meta and
            str(meta['state_feature_version']) !=
            str(current['state_feature_version'])):
        mismatches.append(
            'state_feature_version='
            f'{meta["state_feature_version"]} vs {current["state_feature_version"]}')
    if mismatches:
        raise ValueError(f'{source} state mismatch: ' + '; '.join(mismatches))
