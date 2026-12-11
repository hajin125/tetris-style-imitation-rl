"""Exercise a real TCP WebSocket: input acknowledgements, ticking and disconnect."""
from collections import deque
import json
import socket
import threading
import time

import pytest
from wsproto import ConnectionType, WSConnection
from wsproto.events import AcceptConnection, CloseConnection, Ping, Pong, Request, TextMessage

from web_server import LocalHTTPServer, Playground, handler_for


class Client:
    def __init__(self, port, path, origin=None):
        self.socket = socket.create_connection(('127.0.0.1', port), timeout=3)
        self.ws = WSConnection(ConnectionType.CLIENT)
        self.messages = deque()
        self.fragments = []
        self.host = f'127.0.0.1:{port}'
        self.send(Request(host=self.host, target=path,
                          extra_headers=[(b'Origin', (origin or f'http://{self.host}').encode())]))
        assert isinstance(self.receive(), AcceptConnection)

    def send(self, event):
        self.socket.sendall(self.ws.send(event))

    def receive(self):
        while not self.messages:
            raw = self.socket.recv(65536)
            assert raw, 'Unexpected socket close'
            self.ws.receive_data(raw)
            for event in self.ws.events():
                if isinstance(event, TextMessage):
                    self.fragments.append(event.data)
                    if event.message_finished:
                        self.messages.append(json.loads(''.join(self.fragments)))
                        self.fragments = []
                else:
                    self.messages.append(event)
        return self.messages.popleft()

    def until(self, predicate):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            message = self.receive()
            if predicate(message):
                return message
        raise AssertionError('WebSocket condition not reached')

    def command(self, **body):
        self.send(TextMessage(data=json.dumps(body)))
        return self.until(lambda msg: isinstance(msg, dict) and msg.get('state', {}).get('ack') == body['seq'])


@pytest.fixture
def live_server(tmp_path):
    playground = Playground(tmp_path)
    server = LocalHTTPServer(('127.0.0.1', 0), handler_for(playground))
    worker = threading.Thread(target=server.serve_forever, daemon=True)
    worker.start()
    created = playground.start_human_match({'checkpoint': 'heuristic_aggro'})
    game = playground.human_matches[created['match_id']]
    yield server.server_port, '/api/human-matches/' + created['match_id'] + '/stream', game
    game.close()
    server.shutdown()
    server.server_close()
    worker.join()


def test_stream_ticks_without_http_and_pauses_on_disconnect(live_server):
    port, path, game = live_server
    client = Client(port, path)
    assert client.receive()['state']['paused']
    initial_x = game.players[0].active_x
    response = client.command(seq=0, paused=False, client_time=123,
                              events=[{'key': 'moveLeft', 'type': 'keydown'}])
    assert response['echo'] == 123
    assert response['state']['players'][0]['motion']['x'] == initial_x - 1
    later = client.until(lambda msg: isinstance(msg, dict) and msg['state']['seconds'] >= .15)
    assert later['state']['ack'] == 0
    assert later['state']['players'][0]['motion']['x'] < initial_x - 1
    dropped = client.command(seq=1, events=[{'key': 'hardDrop', 'type': 'keydown'}])
    assert dropped['state']['players'][0]['pieces'] == 1
    duplicate = client.command(seq=1, events=[{'key': 'hardDrop', 'type': 'keydown'}])
    assert duplicate['state']['players'][0]['pieces'] == 1
    client.socket.close()
    deadline = time.monotonic() + 2
    while game.stream_owner is not None and time.monotonic() < deadline:
        time.sleep(.005)
    assert game.paused and not game.players[0].keys and game.stream_owner is None


def test_fragments_ping_invalid_input_and_origin(live_server):
    port, path, game = live_server
    client = Client(port, path)
    client.receive()
    client.send(TextMessage(data='{"seq": 0, ', message_finished=False))
    client.send(Ping(payload=b'alive'))
    client.until(lambda msg: isinstance(msg, Pong))
    client.send(TextMessage(data='"paused": false}', message_finished=True))
    response = client.until(lambda msg: isinstance(msg, dict) and msg.get('state', {}).get('ack') == 0)
    assert not response['state']['paused']
    client.send(TextMessage(data='{"seq": 1, "ai_pps": 999}'))
    assert 'AI PPS' in client.until(lambda msg: isinstance(msg, dict) and 'error' in msg)['error']
    close = client.until(lambda msg: isinstance(msg, CloseConnection))
    assert close.code == 1008
    client.socket.close()
    with pytest.raises(AssertionError):
        Client(port, path, 'https://unrelated.example')
