import copy
import pytest
from engine import PieceType, TetrisBoard
from engine.simulator import ReplaySimulator, ReplayError
from parser.tetrio_replay import TetrioReplayParser, ReplayValidationError


def test_40l_reconstructs_statistics_and_all_exact_labels(solo_samples):
    samples, report = solo_samples
    assert report['verified'] and report['matched']==101 and len(samples)==101
    assert report['actual']['lines']==40
    assert sum(s.lines_cleared for s in samples)==40
    for s in samples:
        c=s.candidates[s.target_candidate_idx]
        assert (c.piece,c.x,c.y,c.rot,c.hold_used,c.tspin_type)==(s.placed_piece,s.x,s.y,s.rot,s.hold_used,s.tspin_type)


def test_all_league_rounds_both_players_and_real_context(league_samples):
    samples,reports=league_samples
    assert len(reports)==12 and len(samples)==1928
    assert all(r['verified'] and r['samples']==r['matched'] for r in reports)
    assert all(r['target']['actual']==r['target']['expected'] and r['opponent_validation']['actual']==r['opponent_validation']['expected'] for r in reports)
    assert sum(any(any(row) for row in s.opp_board.grid) for s in samples)>1800
    assert sum(bool(s.history) for s in samples)==len(samples)-12
    assert any(s.incoming_garbage>0 and s.garbage_timer>0 for s in samples)
    held=[s for s in samples if s.hold_used]
    assert held and any(s.current_piece!=s.placed_piece for s in held)
    assert all(any(c.hold_used for c in s.candidates) and any(not c.hold_used for c in s.candidates) for s in held)


def test_tampered_replay_is_rejected(solo_data):
    changed=copy.deepcopy(solo_data)
    changed['replay']['results']['stats']['lines']=39
    with pytest.raises(ReplayValidationError,match='lines:'):
        TetrioReplayParser(changed).parse_placements()


def simulator(**handling):
    sim=ReplaySimulator({'options':{'seed':42,'g':0,'handling':{'das':5.7,'arr':0,**handling}},'events':[]})
    sim.event({'type':'start'})
    return sim


def key(sim, name, up=False):
    sim.event({'type':'keyup' if up else 'keydown','data':{'key':name}})


def test_das_subframes_keyup_and_hoisted_input():
    sim=simulator()
    sim.advance(.1);key(sim,'moveLeft')
    assert sim.active_x==3
    sim.advance(5.79)
    assert sim.active_x==3
    sim.advance(5.8)
    assert sim.active_x==0
    key(sim,'moveLeft',True)
    key(sim,'moveRight')
    assert sim.active_x==1
    sim.advance(7)
    assert sim.active_x==1
    sim=simulator()
    sim.event({'type':'keydown','data':{'key':'moveRight','hoisted':True}})
    sim.advance(.1)
    assert sim.active_x==8


def test_instant_soft_drop_and_auto_lock_without_hard_drop():
    sim=simulator(sdf=41,may20g=True,safelock=True)
    key(sim,'softDrop')
    sim.advance(1)
    assert sim.y_int==0
    sim.advance(32)
    assert len(sim.placements)>=1


def test_unsupported_rules_fail_explicitly():
    with pytest.raises(ReplayError,match='version'):
        ReplaySimulator({'options':{'version':18}})
    with pytest.raises(ReplayError,match='bagtype'):
        ReplaySimulator({'options':{'bagtype':'random'}})


def test_mutated_end_options_restore_start_multiplier():
    from engine.simulator import resolve_options
    replay={'options':{'garbageincrease':.008,'garbagemargin':10800},
        'events':[{'type':'end','frame':13004,'data':{'options':{'garbagemultiplier':1.2938666666666343,
            'garbageincrease':.008,'garbagemargin':10800}}}]}
    assert resolve_options(replay)['garbagemultiplier']==1
    replay['options']['garbagemultiplier']=1.5
    assert resolve_options(replay)['garbagemultiplier']==1.5


def test_square_rotation_updates_lock_resets_and_orientation():
    sim=simulator()
    assert sim.active_piece==PieceType.O
    key(sim,'rotateCW')
    assert sim.active_rot==1 and sim.lockresets==1


def test_final_board_tamper_is_detected():
    import json
    from pathlib import Path
    data=json.loads((Path(__file__).resolve().parents[1]/'test_5han_league.ttrm').read_text())
    changed=copy.deepcopy(data['replay']['rounds'][0][0]['replay'])
    end=next(e for e in reversed(changed['events']) if e['type']=='end')
    end['data']['game']['board'][0][0]='z'
    report=ReplaySimulator(changed).run().validation()
    assert not report['verified'] and 'final board does not match end snapshot' in report['errors']


@pytest.mark.parametrize('match_id,round_id,username',[
    ('501b8f70fa7d',4,'jerome69420'), # ARR at fractional-frame boundaries
    ('501b8f70fa7d',6,'jerome69420'),
    ('7bede8d1b049',7,'5han'),      # end export contains an increased multiplier
    ('8731bcba01cc',11,'5han'),    # square rotations and rising gravity
    ('d6d42ae89702',8,'5han'),     # DAS charging across subframes
])
def test_real_handling_and_long_match_regressions(match_id,round_id,username):
    import json
    from pathlib import Path
    path=Path(__file__).resolve().parents[1]/'data'/'5han_league'/f'league_{match_id}.ttrm'
    if not path.exists(): pytest.skip('Optional full league dataset is absent')
    players=json.loads(path.read_text())['replay']['rounds'][round_id]
    replay=next(p['replay'] for p in players if p['username']==username)
    assert ReplaySimulator(replay).run().validation()['verified']


@pytest.mark.parametrize('missing', ['piecesplaced', 'lines', 'end'])
def test_incomplete_replay_is_not_verified(solo_data, missing):
    changed = copy.deepcopy(solo_data)
    if missing == 'end':
        changed['replay']['events'] = [e for e in changed['replay']['events'] if e['type'] != 'end']
    else:
        del changed['replay']['results']['stats'][missing]
    report = ReplaySimulator(changed['replay']).run().validation()
    assert not report['verified']
    assert any('Missing' in error for error in report['errors'])
    with pytest.raises(ReplayValidationError):
        TetrioReplayParser(changed).parse_placements()


def test_partial_statistics_cannot_enter_training():
    from parser.tetrio_replay import MultiplayerLeagueParser
    replay = {'options': {'seed': 42, 'g': 0}, 'events': [
        {'type': 'start', 'frame': 0},
        {'type': 'keydown', 'frame': 1, 'data': {'key': 'hardDrop'}}],
        'results': {'stats': {'lines': 0}}}
    data = {'id': 'partial', 'replay': {'rounds': [[
        {'username': '5han', 'replay': replay}, {'username': 'other', 'replay': replay}]]}}
    parser = MultiplayerLeagueParser(data, strict=False)
    assert parser.parse_match() == []
    assert not parser.reports[0]['verified']


def test_missing_garbage_statistic_is_rejected():
    import json
    from pathlib import Path
    data = json.loads((Path(__file__).resolve().parents[1] / 'test_5han_league.ttrm').read_text())
    replay = data['replay']['rounds'][0][0]['replay']
    del replay['results']['stats']['garbage']['attack']
    report = ReplaySimulator(replay).run().validation()
    assert not report['verified']
    assert 'Missing required garbage statistic: attack' in report['errors']
