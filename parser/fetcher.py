"""Bounded, retrying public replay downloads with atomic validated JSON writes."""
import json
import os
from pathlib import Path
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Optional

HEADERS = {'User-Agent': 'TetrisStyleImitationBot/0.2 (offline educational research)'}
CH_BASE_URL = 'https://ch.tetr.io/api'
INOUE_BASE_URL = 'https://inoue.szy.lol/api'
MAX_RESPONSE_BYTES = 64 * 1024 * 1024


def request_json(url, timeout=30, retries=3):
    if timeout <= 0 or retries < 0:
        raise ValueError('timeout must be positive and retries nonnegative')
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise ValueError('Response exceeds the replay download size limit')
            data = json.loads(raw.decode('utf-8'))
            if not isinstance(data, dict):
                raise ValueError('Expected a JSON object')
            return data
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            transient = not isinstance(exc, urllib.error.HTTPError) or exc.code in {408,429,500,502,503,504}
            if not transient or attempt == retries:
                raise
            time.sleep(min(8, 2 ** attempt))


def channel_json(path):
    data = request_json(f'{CH_BASE_URL}/{path}')
    if not data.get('success'):
        raise ValueError(f'TETRA CHANNEL request failed: {path}')
    return data.get('data', {})


def fetch_user_profile(username='5han'):
    return channel_json(f'users/{urllib.parse.quote(username, safe="")}')


def fetch_record_replay_ids(username='5han', gamemode='40l', leaderboard='top'):
    path='/'.join(urllib.parse.quote(str(part),safe='') for part in ('users',username,'records',gamemode,leaderboard))
    return list(dict.fromkeys(entry['replayid'] for entry in channel_json(path).get('entries',[]) if entry.get('replayid')))


def validate_replay(data):
    replay = data.get('replay', {}) if isinstance(data,dict) else {}
    if isinstance(replay.get('events'),list) and replay['events']:
        return
    rounds = replay.get('rounds')
    if isinstance(rounds,list) and rounds and all(isinstance(players,list) and players and
            all(isinstance(p.get('replay',{}).get('events'),list) and p['replay']['events'] for p in players) for players in rounds):
        return
    raise ValueError('Response is not a replay with nonempty events or rounds')


def download_replay(replay_id, save_path):
    path=Path(save_path)
    temporary=None
    try:
        data=request_json(f'{INOUE_BASE_URL}/replay/{urllib.parse.quote(str(replay_id),safe="")}')
        validate_replay(data)
        path.parent.mkdir(parents=True,exist_ok=True)
        with tempfile.NamedTemporaryFile('w',encoding='utf-8',dir=path.parent,
                prefix=path.name+'.',suffix='.tmp',delete=False) as handle:
            temporary=Path(handle.name)
            json.dump(data,handle,ensure_ascii=False,separators=(',',':'))
        temporary.replace(path)
        return True
    except (ValueError,KeyError,TypeError,OSError,urllib.error.URLError) as exc:
        print(f'리플레이 {replay_id} 다운로드에 실패했습니다: {exc}')
        return False
    finally:
        if temporary and temporary.exists():
            temporary.unlink()


def fetch_league_replay_ids(username='5han',limit:Optional[int]=None,max_pages=5):
    if (limit is not None and limit <= 0) or max_pages <= 0:
        raise ValueError('limit and max_pages must be positive')
    ids,seen,cursors=[],set(),set()
    after=None
    for _ in range(max_pages):
        params={'limit':min(100,limit-len(ids)) if limit else 100}
        if after: params['after']=after
        path=f'users/{urllib.parse.quote(username,safe="")}/records/league/recent?{urllib.parse.urlencode(params)}'
        entries=channel_json(path).get('entries',[])
        if not entries: break
        for entry in entries:
            replay_id=entry.get('replayid')
            if replay_id and replay_id not in seen:
                seen.add(replay_id);ids.append(replay_id)
                if limit and len(ids)>=limit: return ids
        cursor=entries[-1].get('p',{})
        if not all(k in cursor for k in ('pri','sec','ter')): break
        after=':'.join(str(cursor[k]) for k in ('pri','sec','ter'))
        if after in cursors: break
        cursors.add(after)
    return ids


def collect_5han_league_matches(target_dir='data/5han_league',count=None, *, return_report=False):
    target=Path(target_dir)
    target.mkdir(parents=True,exist_ok=True)
    ids=fetch_league_replay_ids('5han',limit=count)
    saved, failed=[], []
    for i,replay_id in enumerate(ids,1):
        path=target/f'league_{replay_id}.ttrm'
        valid=False
        if path.exists():
            try:
                validate_replay(json.loads(path.read_text(encoding='utf-8')))
                valid=True
            except (ValueError,KeyError,TypeError): pass
        if valid or download_replay(replay_id,path):
            saved.append(str(path))
        else:
            failed.append(replay_id)
        print(f'[{i}/{len(ids)}] {path.name}: {"완료" if str(path) in saved else "실패"}',flush=True)
        if not valid: time.sleep(.4)
    report = {'requested': count, 'discovered': len(ids), 'saved': saved, 'failed': failed}
    return report if return_report else saved


def collect_5han_replays(target_dir='data/5han',max_per_mode=10):
    return collect_5han_league_matches(target_dir,max_per_mode)
