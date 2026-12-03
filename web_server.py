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
from playback import SoloGame
from rl_env.fast_board import SEASON2_LEAGUE_RULES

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
            history = metrics.get('epochs', [])
            checkpoint = path.parent / 'best.pt'
            training = False
            training_lock = FileLock(str(path.parent / '.training.lock'), timeout=0)
            try:
                with training_lock:
                    pass
            except Timeout:
                training = True
            validation = max((row['validation']['top1'] for row in history),
                             default=(metrics.get('validation') or {}).get('top1'))
            initial_top1 = (config.get('initial_validation') or {}).get('top1')
            if initial_top1 is not None and config.get('method') != 'validation_retrieval':
                validation = max(initial_top1, validation) if validation is not None else initial_top1
            epoch = history[-1]['epoch'] if history else 0
            status = 'training' if training else metrics.get('stop_reason') or (
                'target_epochs' if epoch >= config.get('epochs', 1) else 'interrupted')
            rows.append({'id': path.parent.relative_to(self.root).as_posix(),
                'name': config.get('name') or path.parent.name,
                'model': 'ensemble' if config.get('method') == 'validation_ensemble' else config.get('model_type'),
                'architecture': config.get('model_type'),
                'player': '5han', 'available': checkpoint.exists(), 'training': training,
                'epoch': epoch, 'target_epochs': config.get('epochs'), 'status': status,
                'validation_top1': validation, 'test_top1': (metrics.get('test') or {}).get('top1'),
                'model_args': config.get('model_args', {}),
                'training_population': (config['pretraining_proof'].get('population_kind', 'opponents')
                    if config.get('pretraining_proof') else config.get('player', '5han')),
                'method': config.get('method', 'training'),
                'history': [{'epoch': row['epoch'], 'train_top1': row['train_top1'],
                             'validation_top1': row['validation']['top1']} for row in history]})
        return sorted(rows, key=lambda row: row['validation_top1'] or 0, reverse=True)

    def start(self, options):
        with self.lock:
            checkpoint = options.get('checkpoint')
            model = None
            label = {'name': '휴리스틱', 'model': 'heuristic', 'id': 'heuristic'}
            if checkpoint != 'heuristic':
                choices = [row for row in self.experiments() if row['available']]
                label = next((row for row in choices if row['id'] == checkpoint), None)
                if label is None:
                    raise ValueError('Choose an available checkpoint from the model list')
                path = self.root / label['id'] / 'best.pt'
                key = (str(path), path.stat().st_mtime_ns)
                if key not in self.loaded:
                    self.loaded[key] = load_model(path, self.device)
                self.loaded.move_to_end(key)
                while len(self.loaded) > 3:
                    self.loaded.popitem(last=False)
                model = self.loaded[key]
            limit = options.get('max_pieces', 200)
            if type(limit) is not int or not 1 <= limit <= 2000:
                raise ValueError('max_pieces must be between 1 and 2000')
            game = SoloGame(model, options.get('seed', 42), limit, rules=SEASON2_LEAGUE_RULES)
            game_id = uuid4().hex
            self.games[game_id] = game
            while len(self.games) > 12:
                self.games.popitem(last=False)
            if model is not None:
                label = {**label, 'checkpoint_epoch': model.checkpoint_meta.get('epoch'),
                         'checkpoint_top1': model.checkpoint_meta.get('best_top1')}
            return {'game_id': game_id, 'model': label, 'state': game.snapshot()}

    def step(self, game_id):
        with self.lock:
            if game_id not in self.games:
                raise KeyError('Game expired; start a new game')
            self.games.move_to_end(game_id)
            return self.games[game_id].step()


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
            if path == '/api/models':
                with playground.lock:
                    self.send(200, {'models': playground.experiments(), 'device': playground.device})
            elif path in {'/', '/app.js', '/style.css'}:
                filename = 'index.html' if path == '/' else path[1:]
                content_type = {'index.html': 'text/html', 'app.js': 'text/javascript', 'style.css': 'text/css'}[filename]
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
                if path == '/api/games':
                    self.send(200, playground.start(body))
                elif path.startswith('/api/games/') and path.endswith('/step'):
                    self.send(200, {'state': playground.step(path.split('/')[3])})
                else:
                    self.send(404, {'error': 'Not found'})
            except KeyError as exc:
                self.send(404, {'error': str(exc)})
            except (ValueError, TypeError) as exc:
                self.send(400, {'error': str(exc)})
            except Exception as exc:
                self.send(500, {'error': f'Playback failed: {exc}'})

        def log_message(self, format, *args):
            print(f'{self.address_string()} {format % args}', flush=True)
    return Handler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--root', type=Path, default=Path.cwd(), help='Project directory containing runs/; default: current directory')
    args = parser.parse_args()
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
