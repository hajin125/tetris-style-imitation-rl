"""Run the browser input engine against Python physics, including SRS+ kicks."""
import json
from pathlib import Path
import random
import shutil
import subprocess

import pytest

from web.human_match import LivePlayer, input_rules, validate_handling

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which('node')
pytestmark = pytest.mark.skipif(not NODE, reason='Node.js is required for browser physics parity checks')


def node(script, payload):
    result = subprocess.run([NODE, '--input-type=module', '-e', script],
                            input=json.dumps(payload), text=True, capture_output=True, cwd=ROOT)
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('handling', [
    {'das_ms': 100, 'arr_ms': 16, 'sdf': 20},
    {'das_ms': 80, 'arr_ms': 0, 'sdf': 41},
    {'das_ms': 0, 'arr_ms': 0, 'sdf': 1},
    {'das_ms': 170, 'arr_ms': 35, 'sdf': 5},
])
def test_prediction_matches_engine_inputs_gravity_lock_and_spawn(handling):
    h = validate_handling(handling)
    player = LivePlayer(42, h)
    initial = player.snapshot(0)
    rng = random.Random(109)
    frames = []
    held = set()
    for frame in range(1, 310):
        player.advance(frame)
        events = []
        if frame % 12 == 1:
            events.extend({'key': key, 'type': 'keyup'} for key in sorted(held))
            held.clear()
            key = rng.choice(['moveLeft', 'moveRight', 'softDrop'])
            events.append({'key': key, 'type': 'keydown'})
            held.add(key)
        if frame % 7 == 0:
            key = rng.choice(['rotateCW', 'rotateCCW', 'rotate180'])
            events += [{'key': key, 'type': 'keydown'}, {'key': key, 'type': 'keyup'}]
        if frame % 40 == 20:
            events += [{'key': 'hardDrop', 'type': 'keydown'}, {'key': 'hardDrop', 'type': 'keyup'}]
        if frame in (2, 21, 61, 101):
            events += [{'key': 'hold', 'type': 'keydown'}, {'key': 'hold', 'type': 'keyup'}]
        for event in events:
            player.event({'type': event['type'], 'data': {'key': event['key']}})
        frames.append({'events': events, 'expected': player.snapshot(frame / 60)})
        if player.topped_out:
            break
    node('''
        import {LocalInput} from './web/arena_input.mjs';
        import {readFileSync} from 'node:fs';
        import assert from 'node:assert/strict';
        const data = JSON.parse(readFileSync(0, 'utf8'));
        const sim = new LocalInput(data.rules, data.initial, data.handling);
        for (const [i, frame] of data.frames.entries()) {
            sim.advance(1000 / 60);
            frame.events.forEach(event => sim.input(event));
            const actual = sim.view();
            for (const key of ['board', 'piece', 'hold', 'can_hold', 'pieces', 'lines', 'topped_out', 'active', 'ghost'])
                assert.deepEqual(actual[key], frame.expected[key], `frame ${i + 1} ${key}`);
            for (const key of ['x', 'rot', 'locking', 'lockresets', 'rotresets', 'lowest_y'])
                assert.equal(actual.motion[key], frame.expected.motion[key], `frame ${i + 1} motion.${key}`);
            assert.ok(Math.abs(actual.motion.y - frame.expected.motion.y) < 1e-5, `frame ${i + 1} y`);
        }
    ''', {'rules': input_rules(), 'initial': initial, 'handling': h, 'frames': frames})


def test_unacknowledged_input_is_immediate_replayed_once_and_bounded():
    h = validate_handling({'arr_ms': 0})
    player = LivePlayer(42, h)
    initial = player.snapshot(0)
    player.event({'type': 'keydown', 'data': {'key': 'moveLeft'}})
    accepted = player.snapshot(0)
    node('''
        import {InputPrediction} from './web/arena_input.mjs';
        import {readFileSync} from 'node:fs';
        import assert from 'node:assert/strict';
        const data = JSON.parse(readFileSync(0, 'utf8'));
        const p = new InputPrediction(data.rules, data.initial, data.handling, 0);
        const event = {key: 'moveLeft', type: 'keydown'};
        p.input(event, 1, 0);
        assert.equal(p.view().motion.x, data.initial.motion.x - 1);
        p.reconcile(data.initial, data.handling, 0, 1);
        assert.equal(p.view().motion.x, data.initial.motion.x - 1, 'unacknowledged input survives a snapshot');
        p.reconcile(data.accepted, data.handling, 1, 2);
        assert.equal(p.view().motion.x, data.initial.motion.x - 1, 'acknowledged input is not repeated');
        assert.equal(p.pending.length, 0);
        p.advance(30000);
        assert.equal(p.time, 152, 'prediction stops when the server stops responding');
    ''', {'rules': input_rules(), 'initial': initial, 'accepted': accepted, 'handling': h})
