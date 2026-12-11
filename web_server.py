"""Local AI playback and experiment dashboard backed by the actual Tetris engine."""
import argparse
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import socket
import threading
from urllib.parse import urlparse
from uuid import uuid4
from filelock import FileLock, Timeout
import torch
from inference import load_model
from playback import Battle1v1Game, SoloGame
from rl_env.fast_board import SEASON2_LEAGUE_RULES
from rl_env.tetrio_1v1 import HeuristicOpponent
from web.human_match import HumanMatch, input_rules, opening_preview
from web.arena_socket import serve_arena_socket

ROOT = Path(__file__).resolve().parent


class LocalHTTPServer(ThreadingHTTPServer):
    # SO_REUSEADDR can let two Windows servers bind the same port. Reserve the
    # address exclusively there so launching the UI twice cannot split traffic.
    allow_reuse_address = not hasattr(socket, 'SO_EXCLUSIVEADDRUSE')

    def server_bind(self):
        if hasattr(socket, 'SO_EXCLUSIVEADDRUSE'):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


class Playground:
    def __init__(self, root=ROOT, device='cpu'):
        self.root, self.device = Path(root), device
        self.lock = threading.RLock()
        self.games = OrderedDict()
        self.battles = OrderedDict()
        self.human_matches = OrderedDict()
        self.loaded = OrderedDict()
        self.json_cache = {}

    def read_json(self, path):
        try:
            value = json.loads(path.read_text(encoding='utf-8'))
            self.json_cache[str(path)] = value
            return value
        except (OSError, ValueError):
            return self.json_cache.get(str(path), {})

    def experiments(self):
        rows = []
        for path in sorted((self.root / 'runs').rglob('config.json')):
            config = self.read_json(path)
            if not config or config.get('player', '5han') != '5han':
                continue
            metrics = self.read_json(path.parent / 'metrics.json')
            raw_epochs = metrics.get('epochs', []) if isinstance(metrics, dict) else []
            history_rows = [
                {
                    'epoch': row.get('epoch', idx + 1),
                    'train_top1': row.get('train_top1'),
                    'validation_top1': (row.get('validation') or {}).get('top1'),
                }
                for idx, row in enumerate(raw_epochs)
                if isinstance(row, dict)
            ]
            rl_history = []
            if not history_rows and (path.parent / 'history.json').exists():
                loaded_hist = self.read_json(path.parent / 'history.json')
                if isinstance(loaded_hist, list):
                    rl_history = [row for row in loaded_hist if isinstance(row, dict)]
                    history_rows = [
                        {
                            'epoch': row.get('update', idx),
                            'train_top1': None,
                            'validation_top1': row.get('val_top1'),
                        }
                        for idx, row in enumerate(rl_history)
                        if row.get('val_top1') is not None
                    ]
            checkpoint = path.parent / 'best.pt'
            training = False
            training_lock = FileLock(str(path.parent / '.training.lock'), timeout=0)
            try:
                with training_lock:
                    pass
            except Timeout:
                training = True
            val_candidates = [row['validation_top1'] for row in history_rows if row['validation_top1'] is not None]
            for val_key in ('validation', 'best_validation'):
                val_obj = metrics.get(val_key) if isinstance(metrics, dict) else None
                if isinstance(val_obj, dict) and val_obj.get('top1') is not None:
                    val_candidates.append(val_obj['top1'])
            validation = max(val_candidates, default=None)
            initial_top1 = (config.get('initial_validation') or {}).get('top1')
            if initial_top1 is not None and config.get('method') != 'validation_retrieval':
                validation = max(initial_top1, validation) if validation is not None else initial_top1
            test_top1 = None
            if isinstance(metrics, dict):
                for test_key in ('test', 'stage2_bc_test'):
                    test_obj = metrics.get(test_key)
                    if isinstance(test_obj, dict) and test_obj.get('top1') is not None:
                        test_top1 = test_obj['top1']
                        break
            if rl_history:
                epoch = rl_history[-1].get('update', len(rl_history) - 1)
                target_epochs = config.get('epochs') or epoch
                status = 'training' if training else ('target_epochs' if checkpoint.exists() else 'interrupted')
            else:
                epoch = history_rows[-1]['epoch'] if history_rows else (metrics.get('best_epoch', 0) if isinstance(metrics, dict) else 0)
                target_epochs = config.get('epochs') or epoch or 1
                status = 'training' if training else (metrics.get('stop_reason') if isinstance(metrics, dict) else None) or (
                    'target_epochs' if (epoch >= target_epochs or checkpoint.exists()) else 'interrupted')
            rows.append({'id': path.parent.relative_to(self.root).as_posix(),
                'name': config.get('name') or path.parent.name,
                'model': 'ensemble' if config.get('method') == 'validation_ensemble' else config.get('model_type'),
                'architecture': config.get('model_type'),
                'player': '5han', 'available': checkpoint.exists(), 'training': training,
                'epoch': epoch, 'target_epochs': target_epochs, 'status': status,
                'validation_top1': validation, 'test_top1': test_top1,
                'model_args': config.get('model_args', {}),
                'training_population': (config['pretraining_proof'].get('population_kind', 'opponents')
                    if config.get('pretraining_proof') else config.get('player', '5han')),
                'method': config.get('method', 'training'),
                'history': history_rows})
        # Also discover Rust / Numba Alien Beam Search agents (runs/rl_alien/*/best.json)
        alien_root = self.root / 'runs' / 'rl_alien'
        if alien_root.is_dir():
            for jp in sorted(alien_root.rglob('best.json')):
                info = self.read_json(jp)
                atype = info.get('agent_type') if isinstance(info, dict) else None
                if atype not in ('numba_alien_beam', 'rust_alien_beam'):
                    continue
                rel_dir = jp.parent.relative_to(self.root).as_posix()
                meta = info.get('meta') or {}
                base_depth = int(info.get('depth', 5))
                base_bw = int(info.get('beam_w', 24))
                gen = int(meta.get('gen', 0))
                engine_tag = 'rust' if atype == 'rust_alien_beam' else 'numba'
                rows.append({
                    'id': rel_dir,
                    'name': f"{jp.parent.name} ({base_depth}-Ply Alien)",
                    'model': f'{engine_tag}_{base_depth}ply',
                    'architecture': atype,
                    'player': 'alien',
                    'available': True,
                    'training': False,
                    'epoch': gen,
                    'target_epochs': max(gen, 1),
                    'status': 'target_epochs',
                    'validation_top1': None,
                    'test_top1': None,
                    'model_args': {'depth': base_depth, 'beam_w': base_bw},
                    'training_population': 'zero_human_selfplay',
                    'method': 'alien_beam',
                    'history': [],
                })
                if base_depth == 5:
                    rows.append({
                        'id': f'{rel_dir}@6ply',
                        'name': f"{jp.parent.name} (6-Ply Next-5 Full)",
                        'model': f'{engine_tag}_6ply',
                        'architecture': atype,
                        'player': 'alien',
                        'available': True,
                        'training': False,
                        'epoch': gen,
                        'target_epochs': max(gen, 1),
                        'status': 'target_epochs',
                        'validation_top1': None,
                        'test_top1': None,
                        'model_args': {'depth': 6, 'beam_w': min(base_bw, 28)},
                        'training_population': 'zero_human_selfplay',
                        'method': 'alien_beam',
                        'history': [],
                    })
                last_jp = jp.parent / 'last_mean.json'
                if atype == 'rust_alien_beam' and last_jp.exists():
                    linfo = self.read_json(last_jp)
                    if isinstance(linfo, dict) and linfo.get('agent_type') == 'rust_alien_beam':
                        lmeta = linfo.get('meta') or {}
                        ldepth = int(linfo.get('depth', 6))
                        lbw = int(linfo.get('beam_w', 28))
                        lgen = int(lmeta.get('gen', gen))
                        rows.append({
                            'id': f'{rel_dir}@final',
                            'name': f"{jp.parent.name} (G{lgen} Final {ldepth}-Ply bw={lbw})",
                            'model': f'rust_{ldepth}ply_g{lgen}',
                            'architecture': atype,
                            'player': 'alien',
                            'available': True,
                            'training': False,
                            'epoch': lgen,
                            'target_epochs': max(lgen, 1),
                            'status': 'target_epochs',
                            'validation_top1': None,
                            'test_top1': None,
                            'model_args': {'depth': ldepth, 'beam_w': lbw, 'filename': 'last_mean.json'},
                            'training_population': 'zero_human_selfplay',
                            'method': 'alien_beam',
                            'history': [],
                        })
        # Discover released checkpoints placed in `release_models/` (works out-of-the-box without `runs/`)
        release_root = self.root / 'release_models'
        if release_root.is_dir():
            release_catalog = [
                ('bc_rl_5han_seed42.pt', '[Release] BC + RL (5han Twin · Seed 42)', 'bc_rl_5han', 'spatial_v5', '5han', 0.6832),
                ('bc_rl_5han_seed100.pt', '[Release] BC + RL (5han Twin · Seed 100)', 'bc_rl_5han', 'spatial_v5', '5han', 0.6832),
                ('bc_rl_5han_seed2026.pt', '[Release] BC + RL (5han Twin · Seed 2026)', 'bc_rl_5han', 'spatial_v5', '5han', 0.6832),
                ('bc_5han.pt', '[Release] BC (5han Supervised)', 'bc_5han', 'spatial_v5', '5han', 0.6971),
            ]
            for fname, disp_name, mtag, arch, player_tag, test_acc in release_catalog:
                fpath = release_root / fname
                if fpath.exists():
                    rows.append({
                        'id': f'release_models/{fname}',
                        'name': disp_name,
                        'model': mtag,
                        'architecture': arch,
                        'player': player_tag,
                        'available': True,
                        'training': False,
                        'epoch': 1,
                        'target_epochs': 1,
                        'status': 'release',
                        'validation_top1': test_acc,
                        'test_top1': test_acc,
                        'model_args': {'filepath': f'release_models/{fname}'},
                        'training_population': '5han',
                        'method': 'release_neural',
                        'history': [],
                    })
            rust_rel = release_root / 'rl_only_rust_6ply.json'
            if rust_rel.exists():
                rinfo = self.read_json(rust_rel)
                if isinstance(rinfo, dict):
                    rdepth = int(rinfo.get('depth', 6))
                    rbw = int(rinfo.get('beam_w', 28))
                    rgen = int((rinfo.get('meta') or {}).get('gen', 170))
                    rows.append({
                        'id': 'release_models/rl_only_rust_6ply.json',
                        'name': f'[Release] RL Only (Rust {rdepth}-Ply CEM · G{rgen})',
                        'model': f'rust_{rdepth}ply',
                        'architecture': 'rust_alien_beam',
                        'player': 'alien',
                        'available': True,
                        'training': False,
                        'epoch': rgen,
                        'target_epochs': max(rgen, 1),
                        'status': 'release',
                        'validation_top1': None,
                        'test_top1': None,
                        'model_args': {'depth': rdepth, 'beam_w': rbw, 'filepath': 'release_models/rl_only_rust_6ply.json'},
                        'training_population': 'zero_human_selfplay',
                        'method': 'alien_beam',
                        'history': [],
                    })
        return sorted(rows, key=lambda row: (row.get('status') == 'release', row.get('method') == 'alien_beam', row.get('architecture') == 'rust_alien_beam', row['validation_top1'] or 0), reverse=True)

    def _load_checkpoint(self, checkpoint, choices=None):
        if checkpoint in ('heuristic', 'heuristic_aggro'):
            return HeuristicOpponent('aggro'), {'name': '휴리스틱 (Aggro)', 'model': 'heuristic', 'id': 'heuristic_aggro'}
        if checkpoint == 'heuristic_spike':
            return HeuristicOpponent('spike'), {'name': '휴리스틱 (Spike)', 'model': 'heuristic', 'id': 'heuristic_spike'}
        if checkpoint == 'heuristic_downstack':
            return HeuristicOpponent('downstack'), {'name': '휴리스틱 (Downstack)', 'model': 'heuristic', 'id': 'heuristic_downstack'}
        choices = choices if choices is not None else [row for row in self.experiments() if row['available']]
        label = next((row for row in choices if row['id'] == checkpoint), None)
        if label is None:
            raise ValueError('Choose an available checkpoint from the model list')
        if label.get('method') in ('alien_beam', 'numba_alien_beam'):
            raw_id = label['id'].split('@', 1)[0]
            margs = label.get('model_args') or {}
            if margs.get('filepath'):
                path = self.root / margs['filepath']
            else:
                fname = margs.get('filename', 'best.json')
                path = self.root / raw_id / fname
            depth = int(margs.get('depth', 5))
            beam_w = int(margs.get('beam_w', 24))
            key = (str(path), path.stat().st_mtime_ns, depth, beam_w)
            if key not in self.loaded:
                try:
                    from rl_algo.rust_search import RustAlienAgent
                    self.loaded[key] = RustAlienAgent.load(path, depth=depth, beam_w=beam_w)
                except Exception:
                    from rl_algo.numba_search import NumbaAlienAgent
                    self.loaded[key] = NumbaAlienAgent.load(path, depth=depth, beam_w=beam_w)
            self.loaded.move_to_end(key)
            while len(self.loaded) > 8:
                self.loaded.popitem(last=False)
            return self.loaded[key], label
        margs = label.get('model_args') or {}
        path = (self.root / margs['filepath']) if margs.get('filepath') else (self.root / label['id'] / 'best.pt')
        key = (str(path), path.stat().st_mtime_ns)
        if key not in self.loaded:
            self.loaded[key] = load_model(path, self.device)
        self.loaded.move_to_end(key)
        while len(self.loaded) > 6:
            self.loaded.popitem(last=False)
        model = self.loaded[key]
        label = {
            **label,
            'checkpoint_epoch': model.checkpoint_meta.get('epoch'),
            'checkpoint_top1': model.checkpoint_meta.get('best_top1'),
            'feature_schema': model.checkpoint_meta.get('feature_schema'),
        }
        return model, label

    def start(self, options):
        with self.lock:
            checkpoint = options.get('checkpoint')
            model = None
            label = {'name': '휴리스틱', 'model': 'heuristic', 'id': 'heuristic'}
            if checkpoint != 'heuristic':
                model, label = self._load_checkpoint(checkpoint)
                if isinstance(model, HeuristicOpponent):
                    model = None
            limit = options.get('max_pieces', 200)
            if type(limit) is not int or not 1 <= limit <= 2000:
                raise ValueError('max_pieces must be between 1 and 2000')
            game = SoloGame(model, options.get('seed', 42), limit, rules=SEASON2_LEAGUE_RULES)
            game_id = uuid4().hex
            self.games[game_id] = game
            while len(self.games) > 12:
                self.games.popitem(last=False)
            return {'game_id': game_id, 'model': label, 'state': game.snapshot()}

    def step(self, game_id):
        with self.lock:
            if game_id not in self.games:
                raise KeyError('Game expired; start a new game')
            self.games.move_to_end(game_id)
            return self.games[game_id].step()

    def start_battle(self, options):
        with self.lock:
            choices = [row for row in self.experiments() if row['available']]
            p1_ckpt = options.get('p1_checkpoint', 'heuristic_aggro')
            p2_ckpt = options.get('p2_checkpoint', 'heuristic_downstack')
            m1, l1 = self._load_checkpoint(p1_ckpt, choices)
            m2, l2 = self._load_checkpoint(p2_ckpt, choices)
            limit = options.get('max_pieces', 400)
            if type(limit) is not int or not 1 <= limit <= 2000:
                raise ValueError('max_pieces must be between 1 and 2000')
            seed = options.get('seed', 42)
            p1_pps = float(options.get('p1_pps', 3.5))
            p2_pps = float(options.get('p2_pps', 3.5))
            p1_temp = float(options.get('p1_temp', 0.0))
            p2_temp = float(options.get('p2_temp', 0.0))
            if not (0.5 <= p1_pps <= 10.0 and 0.5 <= p2_pps <= 10.0):
                raise ValueError('PPS must be between 0.5 and 10.0')
            if not (0.0 <= p1_temp <= 2.0 and 0.0 <= p2_temp <= 2.0):
                raise ValueError('Temperature must be between 0.0 and 2.0')
            battle = Battle1v1Game(
                models=[m1, m2],
                labels=[l1, l2],
                seed=seed,
                max_pieces=limit,
                pps=(p1_pps, p2_pps),
                temperatures=(p1_temp, p2_temp),
                rules=SEASON2_LEAGUE_RULES,
            )
            battle_id = uuid4().hex
            self.battles[battle_id] = battle
            while len(self.battles) > 12:
                self.battles.popitem(last=False)
            return {'battle_id': battle_id, 'models': [l1, l2], 'state': battle.snapshot()}

    def step_battle(self, battle_id):
        with self.lock:
            if battle_id not in self.battles:
                raise KeyError('Battle expired; start a new battle')
            self.battles.move_to_end(battle_id)
            return self.battles[battle_id].step()

    def start_human_match(self, options):
        with self.lock:
            model, label = self._load_checkpoint(options.get('checkpoint', 'release_models/bc_rl_5han_seed42.pt'))
            match = HumanMatch(model, label, seed=options.get('seed', 42),
                               ai_pps=options.get('ai_pps', 2), handling=options.get('handling'))
            match_id = uuid4().hex
            self.human_matches[match_id] = match
            while len(self.human_matches) > 4:
                _, previous = self.human_matches.popitem(last=False)
                previous.close()
            return {'match_id': match_id, 'model': label, 'state': match.snapshot(), 'input_rules': input_rules()}

    def update_human_match(self, match_id, options):
        with self.lock:
            if match_id not in self.human_matches:
                raise KeyError('경기가 만료되었습니다. 새 경기를 시작해 주세요.')
            match = self.human_matches[match_id]
            self.human_matches.move_to_end(match_id)
        if options.get('close') is True:
            match.close()
            with self.lock:
                self.human_matches.pop(match_id, None)
            return {'closed': True}
        return {'state': match.update(options)}


def handler_for(playground):
    class Handler(BaseHTTPRequestHandler):
        def send(self, status, payload, content_type='application/json; charset=utf-8'):
            raw = json.dumps(payload, ensure_ascii=False).encode() if isinstance(payload, (dict, list)) else payload
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(raw)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            path = urlparse(self.path).path
            if path.startswith('/api/human-matches/') and path.endswith('/stream'):
                with playground.lock:
                    match = playground.human_matches.get(path.split('/')[3])
                if match is None:
                    self.send(404, {'error': 'Match expired'})
                elif self.headers.get('Upgrade', '').lower() != 'websocket':
                    self.send(426, {'error': 'WebSocket required'})
                else:
                    serve_arena_socket(self, match)
            elif path == '/api/models':
                with playground.lock:
                    self.send(200, {'models': playground.experiments(), 'device': playground.device})
            elif path in {'/', '/app.js', '/sound.js', '/style.css', '/play', '/play/', '/play.js', '/play.css', '/arena_input.mjs', '/arena_visuals.mjs', '/arena_audio.mjs', '/arena_audio_worker.mjs'}:
                filename = 'play.html' if path in {'/play', '/play/'} else 'index.html' if path == '/' else path[1:]
                content_type = {
                    'index.html': 'text/html',
                    'play.html': 'text/html',
                    'play.js': 'text/javascript',
                    'play.css': 'text/css',
                    'arena_input.mjs': 'text/javascript',
                    'arena_visuals.mjs': 'text/javascript',
                    'arena_audio.mjs': 'text/javascript',
                    'arena_audio_worker.mjs': 'text/javascript',
                    'app.js': 'text/javascript',
                    'sound.js': 'text/javascript',
                    'style.css': 'text/css',
                }[filename]
                self.send(200, (ROOT / 'web' / filename).read_bytes(), content_type + '; charset=utf-8')
            else:
                self.send(404, {'error': 'Not found'})

        def do_POST(self):
            try:
                size = int(self.headers.get('Content-Length', '0'))
                if not 0 < size <= 16384:
                    raise ValueError('Invalid request body size')
                body = json.loads(self.rfile.read(size))
                if not isinstance(body, dict):
                    raise ValueError('Request body must be an object')
                path = urlparse(self.path).path
                if path == '/api/human-preview':
                    self.send(200, opening_preview(body.get('seed')))
                elif path == '/api/human-matches':
                    self.send(200, playground.start_human_match(body))
                elif path.startswith('/api/human-matches/') and path.endswith('/tick'):
                    self.send(200, playground.update_human_match(path.split('/')[3], body))
                elif path == '/api/games':
                    self.send(200, playground.start(body))
                elif path.startswith('/api/games/') and path.endswith('/step'):
                    self.send(200, {'state': playground.step(path.split('/')[3])})
                elif path == '/api/battles':
                    self.send(200, playground.start_battle(body))
                elif path.startswith('/api/battles/') and path.endswith('/step'):
                    self.send(200, {'state': playground.step_battle(path.split('/')[3])})
                else:
                    self.send(404, {'error': 'Not found'})
            except KeyError as exc:
                self.send(404, {'error': str(exc)})
            except (ValueError, TypeError) as exc:
                self.send(400, {'error': str(exc)})
            except Exception as exc:
                self.send(500, {'error': f'Playback failed: {exc}'})

        def log_message(self, format, *args):
            if self.path.startswith('/api/human-matches/') and self.path.endswith('/tick') and len(args) > 1 and str(args[1]) == '200':
                return
            print(f'{self.address_string()} {format % args}', flush=True)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', default='auto', help='Inference device: auto (GPU if available else cpu), cuda, or cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='Project directory containing runs/; default: current directory')
    args = parser.parse_args()
    if args.device == 'auto':
        args.device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if args.threads <= 0 or not 0 < args.port <= 65535:
        parser.error('threads and port must be positive, port at most 65535')
    torch.set_num_threads(args.threads)
    if not args.root.is_dir():
        parser.error('root must be an existing directory')
    playground = Playground(root=args.root, device=args.device)
    server = LocalHTTPServer((args.host, args.port), handler_for(playground))
    print(f'AI playground: http://{args.host}:{args.port} (inference: {args.device})', flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
