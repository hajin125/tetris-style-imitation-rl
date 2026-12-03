import json
from pathlib import Path
import pytest
from parser.tetrio_replay import TetrioReplayParser, MultiplayerLeagueParser

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope='session')
def solo_data():
    return json.loads((ROOT / 'test_5han_40l.ttr').read_text())


@pytest.fixture(scope='session')
def solo_samples(solo_data):
    parser = TetrioReplayParser(solo_data)
    samples = parser.parse_placements()
    return samples, parser.report


@pytest.fixture(scope='session')
def league_samples():
    parser = MultiplayerLeagueParser(json.loads((ROOT / 'test_5han_league.ttrm').read_text()))
    samples = parser.parse_match()
    return samples, parser.reports
