import json
import threading
import urllib.request
import urllib.error
import pytest
from playback import SoloGame
from web_server import Playground, handler_for, LocalHTTPServer
from evaluate_rollout import rollout


def test_shared_game_matches_offline_rollout_and_limit_is_terminal():
    game = SoloGame(seed=42, max_pieces=12)
    while not game.termination:
        before = game.count
        state = game.step()
        assert state['pieces'] == before + 1
        assert len(state['board']) == 40 and all(len(row) == 10 for row in state['board'])
        assert len(state['last_move']['cells']) == 4
    assert game.result() == rollout(seed=42, max_pieces=12)
    assert game.step()['pieces'] == 12


def test_api_executes_real_game_and_rejects_arbitrary_checkpoint_paths(tmp_path):
    playground = Playground(tmp_path)
    server = LocalHTTPServer(('127.0.0.1', 0), handler_for(playground))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}'
    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        with urllib.request.urlopen(urllib.request.Request(base + path,data=data,headers={'Content-Type':'application/json'})) as response:
            return json.load(response)
    try:
        assert request('/api/models')['models'] == []
        created = request('/api/games',dict(checkpoint='heuristic',seed=42,max_pieces=2))
        assert created['state']['pieces'] == 0
        state = request(f"/api/games/{created['game_id']}/step", {})['state']
        assert state['pieces'] == 1 and any(any(row) for row in state['board'])
        end = request(f"/api/games/{created['game_id']}/step", {})['state']
        assert end['game_over'] and end['termination'] == 'piece_limit'
        assert request(f"/api/games/{created['game_id']}/step", {})['state']['pieces'] == 2
        for options in [dict(checkpoint='../private'),dict(checkpoint='heuristic',seed=-1),dict(checkpoint='heuristic',max_pieces=5000)]:
            with pytest.raises(urllib.error.HTTPError) as exc:
                request('/api/games',options)
            assert exc.value.code == 400
        with pytest.raises(urllib.error.HTTPError) as exc:
            request('/api/games/missing/step',{})
        assert exc.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        worker.join()


def test_duplicate_web_server_cannot_bind_live_port(tmp_path):
    handler = handler_for(Playground(tmp_path))
    server = LocalHTTPServer(('127.0.0.1', 0), handler)
    try:
        with pytest.raises(OSError):
            LocalHTTPServer(server.server_address, handler)
    finally:
        server.server_close()


def test_pretraining_population_does_not_relabel_target_validation(tmp_path):
    path = tmp_path / 'runs/5han/v3/opponent_pretrain'
    path.mkdir(parents=True)
    config = {'player': '5han', 'model_type': 'v3', 'epochs': 24,
              'pretraining_proof': {'population': 'opponents from original target TRAIN matches'}}
    (path / 'config.json').write_text(json.dumps(config))
    (path / 'metrics.json').write_text(json.dumps({'epochs': [
        {'epoch': 1, 'train_top1': .5, 'validation': {'top1': .4}}]}))
    row = Playground(tmp_path).experiments()[0]
    assert row['player'] == '5han' and row['training_population'] == 'opponents'
    assert row['validation_top1'] == .4
    assert row['history'][0]['train_top1'] == .5


def test_archive_population_does_not_relabel_target_validation(tmp_path):
    path = tmp_path / 'runs/5han/v3/archive_pretrain'
    path.mkdir(parents=True)
    config = {'player':'5han','model_type':'v3','epochs':8,
              'pretraining_proof':{'population_kind':'archive_players','population':'other players from local non-target matches'}}
    (path/'config.json').write_text(json.dumps(config))
    (path/'metrics.json').write_text(json.dumps({'epochs':[{'epoch':1,'train_top1':.5,'validation':{'top1':.4}}]}))
    row = Playground(tmp_path).experiments()[0]
    assert row['player'] == '5han' and row['training_population'] == 'archive_players'
    assert row['validation_top1'] == .4


def test_1v1_battle_api_and_static_sound_asset(tmp_path):
    playground = Playground(tmp_path)
    server = LocalHTTPServer(('127.0.0.1', 0), handler_for(playground))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    base = f'http://127.0.0.1:{server.server_port}'
    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        with urllib.request.urlopen(urllib.request.Request(base + path, data=data, headers={'Content-Type': 'application/json'})) as response:
            return response.read()
    try:
        assert b'TetrioSound' in request('/sound.js')
        created = json.loads(request('/api/battles', {
            'p1_checkpoint': 'heuristic_aggro',
            'p2_checkpoint': 'heuristic_downstack',
            'seed': 42,
            'max_pieces': 6,
            'p1_pps': 3.5,
            'p2_pps': 3.5,
        }))
        bid = created['battle_id']
        assert len(created['state']['players']) == 2
        stepped = json.loads(request(f'/api/battles/{bid}/step', {}))
        assert stepped['state']['last_event'] is not None
        assert stepped['state']['players'][0]['pieces'] + stepped['state']['players'][1]['pieces'] == 1
    finally:
        server.shutdown()
        server.server_close()
        worker.join()
