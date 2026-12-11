"""Persistent, same-origin arena transport on the existing HTTP port.

wsproto owns RFC 6455 framing and handshake validation. Each connection advances
its match at 60 Hz and acknowledges input immediately, without HTTP polling.
"""
import json
import select
import socket
import time

from wsproto import ConnectionType, WSConnection
from wsproto.events import AcceptConnection, BytesMessage, CloseConnection, Ping, TextMessage
from wsproto.utilities import LocalProtocolError, RemoteProtocolError


def serve_arena_socket(handler, match):
    origin = handler.headers.get('Origin')
    host = handler.headers.get('Host')
    if origin not in (f'http://{host}', f'https://{host}'):
        handler.send(403, {'error': 'Same-origin connection required'})
        return
    owner = object()
    with match.lock:
        if match.closed or match.stream_owner is not None:
            handler.send(409, {'error': 'Match already connected or closed'})
            return
        match.stream_owner = owner
    protocol = WSConnection(ConnectionType.SERVER)
    sock = handler.connection
    handler.close_connection = True
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.settimeout(2)

    def send(event):
        sock.sendall(protocol.send(event))

    def snapshot(state, echo=None):
        body = {'state': state}
        if echo is not None:
            body['echo'] = echo
        send(TextMessage(data=json.dumps(body, separators=(',', ':'), ensure_ascii=False)))

    try:
        protocol.initiate_upgrade_connection(
            [(k.encode('ascii'), v.encode('latin-1')) for k, v in handler.headers.items()],
            handler.path,
        )
        list(protocol.events())
        send(AcceptConnection())
        snapshot(match.tick())
        deadline = time.monotonic() + 1 / 60
        last_input = time.monotonic()
        chunks, size = [], 0
        while not match.closed:
            readable, _, _ = select.select([sock], [], [], max(0, deadline - time.monotonic()))
            if readable:
                raw = sock.recv(16384)
                if not raw:
                    return
                protocol.receive_data(raw)
                for event in protocol.events():
                    if isinstance(event, Ping):
                        send(event.response())
                    elif isinstance(event, CloseConnection):
                        send(event.response())
                        return
                    elif isinstance(event, BytesMessage):
                        send(CloseConnection(code=1003, reason='Text JSON required'))
                        return
                    elif isinstance(event, TextMessage):
                        size += len(event.data)
                        if size > 16384:
                            send(CloseConnection(code=1009, reason='Input too large'))
                            return
                        chunks.append(event.data)
                        if not event.message_finished:
                            continue
                        try:
                            body = json.loads(''.join(chunks))
                            if not isinstance(body, dict):
                                raise ValueError('Input must be an object')
                            state = match.update(body)
                        except (ValueError, TypeError) as exc:
                            send(TextMessage(data=json.dumps({'error': str(exc)})))
                            send(CloseConnection(code=1008, reason='Invalid input'))
                            return
                        chunks, size = [], 0
                        last_input = time.monotonic()
                        snapshot(state, body.get('client_time'))
            now = time.monotonic()
            if now - last_input > 3:
                send(CloseConnection(code=1001, reason='Client heartbeat expired'))
                return
            if now >= deadline:
                snapshot(match.tick())
                deadline = now + 1 / 60
    except (OSError, KeyError, LocalProtocolError, RemoteProtocolError):
        # A disconnected browser must never leave a movement key held.
        pass
    finally:
        match.disconnect(owner)
