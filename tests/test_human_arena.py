"""Input timing, async inference, combat and HTTP regressions for human matches."""
from concurrent.futures import Future
import json
import threading
import urllib.error
import urllib.request

import pytest

from engine.pieces import PieceType
from rl_env.tetrio_1v1 import HeuristicOpponent
from web.human_match import HumanMatch, opening_preview
from web_server import LocalHTTPServer, Playground, handler_for


class ImmediateExecutor:
    def submit(self, function, *args):
        result = Future()
        try:
            result.set_result(function(*args))
        except Exception as exc:
            result.set_exception(exc)
        return result


class Clock:
    def __init__(self):
        self.time = 0.

    def __call__(self):
        return self.time


@pytest.fixture
def match():
    clock = Clock()
    game = HumanMatch(HeuristicOpponent('aggro'), {}, clock=clock,
                      executor=ImmediateExecutor(), ai_pps=2,
                      handling={'das_ms': 100, 'arr_ms': 0, 'sdf': 41})
    game.update({'seq': 0, 'paused': False})
    return game, clock


def tick(game, clock, elapsed=0, **body):
    clock.time += elapsed
    return game.update({'seq': game.last_seq + 1, **body})


def press(key):
    return {'type': 'keydown', 'key': key}


def release(key):
    return {'type': 'keyup', 'key': key}


@pytest.mark.parametrize('seed', [0, 42, 123456, 2**31 - 1])
def test_opening_preview_matches_first_spawn_and_unchanged_queue(seed):
    preview = opening_preview(seed)
    game = HumanMatch(HeuristicOpponent('aggro'), {}, seed=seed, executor=ImmediateExecutor())
    ready = game.snapshot()
    assert not ready['has_started']
    for player in ready['players']:
        assert preview['queue'] == [player['piece'], *player['next']]
    playing = game.update({'seq': 0, 'paused': False})
    assert playing['has_started']
    assert playing['players'][0]['piece'] == preview['queue'][0]
    assert playing['players'][0]['next'] == preview['queue'][1:]
    paused = game.update({'seq': 1, 'paused': True})
    assert paused['has_started']
    game.close()


def test_das_arr_zero_and_release(match):
    game, clock = match
    human = game.players[0]
    start_x = human.active_x
    tick(game, clock, events=[press('moveLeft')])
    assert human.active_x == start_x - 1
    tick(game, clock, .09)
    assert human.active_x == start_x - 1
    state = tick(game, clock, .02)
    assert min(x for x, _ in state['players'][0]['active']) == 0
    tick(game, clock, events=[release('moveLeft')])
    stopped_x = human.active_x
    tick(game, clock, .2)
    assert human.active_x == stopped_x


def test_nonzero_arr_and_soft_drop_multiplier(match):
    game, clock = match
    human = game.players[0]
    tick(game, clock, handling={'das_ms': 100, 'arr_ms': 100, 'sdf': 1})
    tick(game, clock, events=[press('moveLeft')])
    initial_x = human.active_x
    tick(game, clock, .12)
    assert human.active_x == initial_x - 1
    tick(game, clock, .05)
    assert human.active_x == initial_x - 1
    tick(game, clock, .05)
    assert human.active_x == initial_x - 2
    tick(game, clock, events=[release('moveLeft')])
    y = human.active_y
    tick(game, clock, events=[press('softDrop')])
    tick(game, clock, .05)
    slow_distance = y - human.active_y
    tick(game, clock, handling={'sdf': 20})
    y = human.active_y
    tick(game, clock, events=[press('softDrop')])
    tick(game, clock, .05)
    assert y - human.active_y > slow_distance * 5


def test_hold_rotation_softdrop_and_idempotent_harddrop(match):
    game, clock = match
    human = game.players[0]
    first = human.active_piece
    tick(game, clock, events=[press('hold'), release('hold')])
    assert human.hold_piece == first and not human.can_hold
    held_piece = human.active_piece
    tick(game, clock, events=[press('hold'), release('hold')])
    assert human.active_piece == held_piece
    tick(game, clock, events=[press('rotate180'), release('rotate180'), press('softDrop')])
    assert human.active_rot == 2
    tick(game, clock, 1 / 60)
    assert not human.valid(y=human.active_y - 1)
    assert human.pieces == 0
    body = {'seq': game.last_seq + 1, 'events': [release('softDrop'), press('hardDrop')]}
    game.update(body)
    game.update(body)
    assert human.pieces == 1 and human.can_hold
    tick(game, clock, events=[press('hardDrop')])
    assert human.pieces == 1
    tick(game, clock, events=[release('hardDrop'), press('hardDrop')])
    assert human.pieces == 2


def test_pps_pause_resume_and_inactivity(match):
    game, clock = match
    tick(game, clock, .49)
    assert game.players[1].pieces == 0
    tick(game, clock, .02)
    assert game.players[1].pieces == 1
    tick(game, clock, ai_pps=4, events=[press('moveRight')])
    tick(game, clock, .26)
    assert game.players[1].pieces == 2
    tick(game, clock, paused=True)
    seconds = game.seconds
    tick(game, clock, 20)
    assert game.seconds == seconds and not game.players[0].keys
    tick(game, clock, paused=False)
    tick(game, clock, .26)
    assert game.players[1].pieces == 3
    seconds = game.seconds
    state = tick(game, clock, 2)
    assert state['paused'] and state['pause_reason'] and game.seconds == seconds


def test_pending_inference_does_not_block_inputs_or_catch_up(match):
    game, clock = match
    candidate = game.future.result()
    game.future = Future()
    tick(game, clock, .8, events=[press('hardDrop')])
    assert game.players[0].pieces == 1 and game.players[1].pieces == 0
    game.future.set_result(candidate)
    tick(game, clock, .01)
    assert game.players[1].pieces == 1
    tick(game, clock, .1)
    assert game.players[1].pieces == 1


def test_poll_rate_does_not_change_gravity_or_softdrop():
    positions = []
    for interval in (1 / 60, 1 / 120, 1 / 200):
        clock = Clock()
        game = HumanMatch(HeuristicOpponent('aggro'), {}, clock=clock,
                          executor=ImmediateExecutor(), handling={'sdf': 5})
        tick(game, clock, paused=False, events=[press('softDrop')])
        for _ in range(round(.4 / interval)):
            tick(game, clock, interval)
        positions.append(game.players[0].active_y)
    assert positions == pytest.approx([positions[0]] * 3)


def test_live_combat_cancels_sends_and_receives_garbage(match):
    game, clock = match
    human, ai = game.players
    human.pending = [{'amt': 2, 'ready': 0}]
    human.active_piece = PieceType.I
    human.active_rot = 1
    human.active_x = 2  # I vertical cells are at x + 2 = 4.
    human.active_y = 0.
    for row in human.board.grid[:4]:
        row[:] = [8] * 10
        row[4] = 0
    tick(game, clock, events=[press('hardDrop')])
    assert human.total_lines == 4 and not human.pending
    assert human.total_sent > 0
    assert human.last_event['clear_rows'] == [0, 1, 2, 3]
    assert sorted(human.last_event['cells']) == [[4, 0], [4, 1], [4, 2], [4, 3]]
    assert human.last_event['is_pc']
    assert sum(g['amt'] for g in ai.pending) == human.total_sent
    # Garbage is delayed and enters on a non-clearing lock.
    ai.time = 100
    ai.active_piece = PieceType.O
    ai.active_rot, ai.active_x, ai.active_y = 0, 0, 0.
    ai.lock()
    assert any(8 in row for row in ai.board.grid)


@pytest.mark.parametrize('body', [
    {'ai_pps': float('nan')}, {'ai_pps': 0}, {'handling': {'arr_ms': -1}},
    {'events': [press('unknown')]}, {'paused': 'true'}, {'seq': True},
])
def test_invalid_commands_do_not_advance_state(match, body):
    game, clock = match
    seconds, seq = game.seconds, game.last_seq
    with pytest.raises(ValueError):
        tick(game, clock, .2, **body)
    assert game.seconds == seconds and game.last_seq == seq


def test_topout_and_close_stop_inputs(match):
    game, clock = match
    human = game.players[0]
    human.board.grid[19:] = [[8] * 10 for _ in range(21)]
    human.spawn()
    state = tick(game, clock, .01)
    assert state['game_over'] and state['winner'] == 'ai'
    pieces = human.pieces
    tick(game, clock, events=[press('hardDrop')])
    assert human.pieces == pieces
    game.close()
    with pytest.raises(KeyError):
        tick(game, clock)


def test_human_match_http_and_play_page(tmp_path):
    playground = Playground(tmp_path)
    server = LocalHTTPServer(('127.0.0.1', 0), handler_for(playground))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}'

    def request(path, body=None):
        raw = None if body is None else json.dumps(body).encode()
        with urllib.request.urlopen(urllib.request.Request(base + path, data=raw,
                headers={'Content-Type': 'application/json'})) as response:
            return response.read()

    try:
        assert b'/play.js' in request('/play')
        assert b'drawBoard' in request('/play.js')
        assert b'--mint' in request('/play.css')
        assert b'synthesize' in request('/arena_audio_worker.mjs')
        preview = json.loads(request('/api/human-preview', {'seed': 42}))
        assert len(preview['queue']) == 6
        created = json.loads(request('/api/human-matches', {'checkpoint': 'heuristic_aggro'}))
        path = f"/api/human-matches/{created['match_id']}/tick"
        body = {'seq': 0, 'paused': False, 'events': [press('hardDrop')]}
        state = json.loads(request(path, body))['state']
        assert state['players'][0]['pieces'] == 1
        assert json.loads(request(path, body))['state']['players'][0]['pieces'] == 1
        with pytest.raises(urllib.error.HTTPError) as exc:
            request(path, {'seq': 1, 'ai_pps': 100})
        assert exc.value.code == 400
        assert json.loads(request(path, {'close': True}))['closed']
        with pytest.raises(urllib.error.HTTPError) as exc:
            request(path, {'seq': 2})
        assert exc.value.code == 404
    finally:
        for game in playground.human_matches.values():
            game.close()
        server.shutdown()
        server.server_close()
        worker.join()
