"""
mtlib — minimal Modbus/TCP and MQTT 3.1.1 used by the Digital Twin nodes.

Standard library only, so every twin container runs on a plain Python image
with nothing to install. Only the parts the twin needs are implemented:
  Modbus/TCP: function 0x03 (read holding registers), 0x06 (write single register)
  MQTT 3.1.1: CONNECT, PUBLISH (QoS 0), SUBSCRIBE, PINGREQ, DISCONNECT
"""
from __future__ import annotations

import socket
import socketserver
import struct
import sys
import threading
import time


def log(node: str, msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} [{node}] {msg}", flush=True)


# ── Modbus/TCP ────────────────────────────────────────────────────────────────

class ModbusServer(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, registers: list[int], node: str = 'plc', on_write=None):
        self.registers = registers
        self.lock = threading.Lock()
        self.node = node
        self.on_write = on_write
        super().__init__(addr, _ModbusHandler)


class _ModbusHandler(socketserver.BaseRequestHandler):
    def handle(self):
        srv: ModbusServer = self.server
        sock = self.request
        sock.settimeout(30)
        while True:
            try:
                hdr = _recv_exact(sock, 7)
            except (OSError, ConnectionError):
                return
            if not hdr:
                return
            tid, pid, length, unit = struct.unpack('>HHHB', hdr)
            try:
                pdu = _recv_exact(sock, length - 1)
            except (OSError, ConnectionError):
                return
            if not pdu:
                return
            fc = pdu[0]
            if fc == 0x03 and len(pdu) >= 5:
                start, count = struct.unpack('>HH', pdu[1:5])
                count = max(0, min(count, 125))
                with srv.lock:
                    vals = [srv.registers[(start + i) % len(srv.registers)] for i in range(count)]
                body = bytes([0x03, 2 * count]) + b''.join(struct.pack('>H', v & 0xFFFF) for v in vals)
            elif fc == 0x06 and len(pdu) >= 5:
                reg, val = struct.unpack('>HH', pdu[1:5])
                with srv.lock:
                    srv.registers[reg % len(srv.registers)] = val
                if srv.on_write:
                    srv.on_write(self.client_address[0], reg, val)
                body = pdu[:5]
            else:
                body = bytes([fc | 0x80, 0x01])
            sock.sendall(struct.pack('>HHHB', tid, 0, len(body) + 1, unit) + body)


class ModbusClient:
    def __init__(self, host: str, port: int = 502):
        self.host, self.port, self.sock, self.tid = host, port, None, 0

    def _ensure(self):
        if self.sock is None:
            self.sock = socket.create_connection((self.host, self.port), timeout=3)

    def _call(self, pdu: bytes) -> bytes:
        self._ensure()
        self.tid = (self.tid + 1) & 0xFFFF
        self.sock.sendall(struct.pack('>HHHB', self.tid, 0, len(pdu) + 1, 1) + pdu)
        hdr = _recv_exact(self.sock, 7)
        _, _, length, _ = struct.unpack('>HHHB', hdr)
        return _recv_exact(self.sock, length - 1)

    def read(self, start: int, count: int) -> list[int]:
        try:
            r = self._call(struct.pack('>BHH', 0x03, start, count))
            return [struct.unpack('>H', r[2 + 2 * i:4 + 2 * i])[0] for i in range(r[1] // 2)]
        except (OSError, ConnectionError, struct.error):
            self.close()
            raise

    def write(self, reg: int, val: int) -> None:
        try:
            self._call(struct.pack('>BHH', 0x06, reg, val & 0xFFFF))
        except (OSError, ConnectionError, struct.error):
            self.close()
            raise

    def close(self):
        if self.sock is not None:
            try:
                self.sock.close()
            finally:
                self.sock = None


def _recv_exact(sock, n: int) -> bytes:
    buf = b''
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise ConnectionError('closed')
        buf += chunk
    return buf


# ── MQTT 3.1.1 (QoS 0) ────────────────────────────────────────────────────────

def _enc_len(n: int) -> bytes:
    out = b''
    while True:
        d, n = n % 128, n // 128
        out += bytes([d | (0x80 if n else 0)])
        if not n:
            return out


def _read_packet(sock) -> tuple[int, bytes]:
    first = _recv_exact(sock, 1)[0]
    mult, length = 1, 0
    while True:
        b = _recv_exact(sock, 1)[0]
        length += (b & 0x7F) * mult
        if not b & 0x80:
            break
        mult *= 128
    return first, _recv_exact(sock, length) if length else b''


def _str(s: str) -> bytes:
    b = s.encode()
    return struct.pack('>H', len(b)) + b


class MQTTBroker(socketserver.ThreadingTCPServer):
    """Tiny MQTT broker: QoS 0 publish/subscribe with '#' and '+' wildcards."""
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, addr, node: str = 'broker'):
        self.subs: dict = {}          # socket -> list of topic filters
        self.lock = threading.Lock()
        self.node = node
        super().__init__(addr, _MQTTHandler)

    def route(self, topic: str, packet: bytes):
        with self.lock:
            targets = [s for s, fs in self.subs.items() if any(_match(f, topic) for f in fs)]
        for s in targets:
            try:
                s.sendall(packet)
            except OSError:
                pass


def _match(flt: str, topic: str) -> bool:
    fp, tp = flt.split('/'), topic.split('/')
    for i, f in enumerate(fp):
        if f == '#':
            return True
        if i >= len(tp) or (f != '+' and f != tp[i]):
            return False
    return len(fp) == len(tp)


class _MQTTHandler(socketserver.BaseRequestHandler):
    def handle(self):
        srv: MQTTBroker = self.server
        sock = self.request
        sock.settimeout(120)
        try:
            while True:
                first, body = _read_packet(sock)
                ptype = first >> 4
                if ptype == 1:                       # CONNECT
                    sock.sendall(bytes([0x20, 2, 0, 0]))
                elif ptype == 3:                     # PUBLISH (QoS 0)
                    tl = struct.unpack('>H', body[:2])[0]
                    topic = body[2:2 + tl].decode(errors='replace')
                    srv.route(topic, bytes([first]) + _enc_len(len(body)) + body)
                elif ptype == 8:                     # SUBSCRIBE
                    pid = body[:2]
                    i, filters = 2, []
                    while i < len(body):
                        fl = struct.unpack('>H', body[i:i + 2])[0]
                        filters.append(body[i + 2:i + 2 + fl].decode(errors='replace'))
                        i += 2 + fl + 1
                    with srv.lock:
                        srv.subs.setdefault(sock, []).extend(filters)
                    sock.sendall(bytes([0x90, 2 + len(filters)]) + pid + bytes(len(filters)))
                    log(srv.node, f'{self.client_address[0]} subscribed {filters}')
                elif ptype == 12:                    # PINGREQ
                    sock.sendall(bytes([0xD0, 0]))
                elif ptype == 14:                    # DISCONNECT
                    return
        except (OSError, ConnectionError, struct.error):
            return
        finally:
            with srv.lock:
                srv.subs.pop(sock, None)


class MQTTClient:
    def __init__(self, host: str, client_id: str, port: int = 1883):
        self.sock = socket.create_connection((host, port), timeout=10)
        var = _str('MQTT') + bytes([4, 0x02]) + struct.pack('>H', 60)
        payload = _str(client_id)
        self.sock.sendall(bytes([0x10]) + _enc_len(len(var) + len(payload)) + var + payload)
        _read_packet(self.sock)                      # CONNACK

    def publish(self, topic: str, message: str):
        body = _str(topic) + message.encode()
        self.sock.sendall(bytes([0x30]) + _enc_len(len(body)) + body)

    def subscribe(self, flt: str):
        body = struct.pack('>H', 1) + _str(flt) + bytes([0])
        self.sock.sendall(bytes([0x82]) + _enc_len(len(body)) + body)
        _read_packet(self.sock)                      # SUBACK

    def messages(self):
        self.sock.settimeout(None)
        while True:
            first, body = _read_packet(self.sock)
            if first >> 4 == 3:
                tl = struct.unpack('>H', body[:2])[0]
                yield body[2:2 + tl].decode(errors='replace'), body[2 + tl:].decode(errors='replace')

    def close(self):
        try:
            self.sock.sendall(bytes([0xE0, 0]))
            self.sock.close()
        except OSError:
            pass


def retry_forever(fn, node: str, what: str, delay: float = 2.0):
    """Run fn(); on a network error, log it and retry (nodes start in any order)."""
    while True:
        try:
            return fn()
        except (OSError, ConnectionError) as e:
            log(node, f'{what} unavailable ({e.__class__.__name__}), retrying')
            time.sleep(delay)


if __name__ == '__main__':  # pragma: no cover
    print('mtlib is a library; run one of the node scripts', file=sys.stderr)
