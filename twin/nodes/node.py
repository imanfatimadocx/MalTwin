"""
Digital Twin node entry point:  python node.py <role>

Roles (one container each, see twin/docker-compose.yml)
  broker     MQTT broker (1883) for plant telemetry
  plc        Modbus/TCP PLC (502) running a simulated tank-filling process
  hmi        Operator HMI: polls the PLC every second, adjusts the setpoint,
             publishes a summary over MQTT
  sensor     Field sensor: publishes temperature/pressure every 2 s
  historian  Subscribes to all telemetry, serves /status on HTTP 8080
  c2         Attacker infrastructure stub used by the emulators: answers
             beacons on 6667 and serves filler "second stage" files on 80
  devices    Field-device farm: extra IP addresses with Telnet/HTTP banners,
             so a scan meets realistic targets

All behaviour stays inside the twin's internal Docker network.
"""
from __future__ import annotations

import http.server
import json
import os
import random
import socket
import socketserver
import subprocess
import sys
import threading
import time

from mtlib import (MQTTBroker, MQTTClient, ModbusClient, ModbusServer, log,
                   retry_forever)

BROKER = os.getenv('MT_BROKER', '172.30.0.10')
PLC = os.getenv('MT_PLC', '172.30.0.20')
NODE = os.getenv('MT_NODE', 'node')


def role_broker():
    srv = MQTTBroker(('0.0.0.0', 1883), node=NODE)
    log(NODE, 'MQTT broker listening on 1883')
    srv.serve_forever()


def role_plc():
    # Registers: 0 tank level (%), 1 pump on/off, 2 inlet valve (%), 3 temperature (0.1 C),
    #            4 level setpoint (%), 5..9 spare
    regs = [50, 1, 60, 215, 70, 0, 0, 0, 0, 0]

    def on_write(ip, reg, val):
        log(NODE, f'write from {ip}: register {reg} = {val}')

    srv = ModbusServer(('0.0.0.0', 502), regs, node=NODE, on_write=on_write)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    log(NODE, 'Modbus/TCP PLC listening on 502')
    while True:                                   # simulated process
        with srv.lock:
            level, pump, valve, temp, sp = regs[0], regs[1], regs[2], regs[3], regs[4]
            level = max(0, min(100, level + (valve / 100.0) * 2 - (1.5 if pump else 0)))
            regs[1] = 1 if level > sp else 0
            regs[0] = int(level)
            regs[3] = int(min(300, max(150, temp + random.uniform(-3, 3))))
        time.sleep(0.5)


def role_hmi():
    """Operator HMI: steady 1 s polling on a persistent Modbus connection, plus the
    short-lived connections a real SCADA client also makes: historian checks
    (HTTP every 5 s) and a shift report read on a fresh Modbus connection (every 20 s)."""
    client = ModbusClient(PLC)
    mqtt = retry_forever(lambda: MQTTClient(BROKER, 'hmi'), NODE, 'broker')
    hist = os.getenv('MT_HISTORIAN', '172.30.0.50')
    n = 0
    while True:
        try:
            level, pump, valve, temp = client.read(0, 4)
            if n % 10 == 0:
                sp = random.choice([65, 70, 75])
                client.write(4, sp)
                log(NODE, f'setpoint -> {sp}%')
            mqtt.publish('plant/hmi', json.dumps({'level': level, 'pump': pump, 'temp': temp / 10}))
            if n % 5 == 0:
                log(NODE, f'tank {level}% pump {"on" if pump else "off"} temp {temp / 10:.1f}C')
                _http_get(hist, 8080, '/status')
            if n % 20 == 0:
                report = ModbusClient(PLC)
                report.read(0, 10)
                report.close()
        except (OSError, ConnectionError, ValueError) as e:
            log(NODE, f'request failed ({e.__class__.__name__}), retrying')
            time.sleep(2)
        n += 1
        time.sleep(1)


def _http_get(host: str, port: int, path: str) -> int:
    with socket.create_connection((host, port), timeout=3) as s:
        s.sendall(f'GET {path} HTTP/1.0\r\nHost: {host}\r\n\r\n'.encode())
        n = 0
        while True:
            chunk = s.recv(4096)
            if not chunk:
                return n
            n += len(chunk)


def role_sensor():
    sid = os.getenv('MT_SENSOR_ID', 's1')
    mqtt = retry_forever(lambda: MQTTClient(BROKER, f'sensor-{sid}'), NODE, 'broker')
    base = random.uniform(20, 30)
    n = 0
    while True:
        try:
            val = {'id': sid, 'temp': round(base + random.uniform(-0.5, 0.5), 2),
                   'pressure': round(random.uniform(1.0, 1.4), 3)}
            mqtt.publish(f'plant/sensors/{sid}', json.dumps(val))
            if n % 15 == 0:
                log(NODE, f'published {val}')
        except OSError:
            mqtt = retry_forever(lambda: MQTTClient(BROKER, f'sensor-{sid}'), NODE, 'broker')
        n += 1
        if n % 30 == 0:                      # periodic reconnect, as battery-powered sensors do
            mqtt.close()
            mqtt = retry_forever(lambda: MQTTClient(BROKER, f'sensor-{sid}'), NODE, 'broker')
        time.sleep(2)


def role_historian():
    latest: dict = {}

    class H(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = json.dumps({'topics': len(latest), 'latest': latest}).encode()
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    http_srv = socketserver.ThreadingTCPServer(('0.0.0.0', 8080), H)
    threading.Thread(target=http_srv.serve_forever, daemon=True).start()
    log(NODE, 'historian status page on 8080')
    while True:
        try:
            mqtt = MQTTClient(BROKER, 'historian')
            mqtt.subscribe('plant/#')
            n = 0
            for topic, msg in mqtt.messages():
                latest[topic] = msg
                n += 1
                if n % 40 == 0:
                    log(NODE, f'{n} messages stored ({len(latest)} topics)')
        except (OSError, ConnectionError):
            log(NODE, 'broker unavailable, retrying')
            time.sleep(2)


def role_c2():
    class Beacon(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                data = self.request.recv(256)
                self.request.sendall(b'PONG cmd=idle\r\n')
                log(NODE, f'beacon from {self.client_address[0]}: {data[:40]!r}')
            except OSError:
                pass

    class Files(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            rnd = random.Random(self.path)               # same filler for the same path
            body = bytes(rnd.getrandbits(8) for _ in range(64 * 1024))
            self.send_response(200)
            self.send_header('Content-Type', 'application/octet-stream')
            self.send_header('Content-Length', str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            log(NODE, f'served {self.path} to {self.client_address[0]}')

        def log_message(self, *a):
            pass

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    b = socketserver.ThreadingTCPServer(('0.0.0.0', 6667), Beacon)
    f = socketserver.ThreadingTCPServer(('0.0.0.0', 80), Files)
    threading.Thread(target=b.serve_forever, daemon=True).start()
    log(NODE, 'C2 stub: beacons on 6667, files on 80')
    f.serve_forever()


def role_devices():
    """Extra field-device addresses (cameras/RTUs) answering Telnet and HTTP."""
    first, count = int(os.getenv('MT_ALIAS_FIRST', '150')), int(os.getenv('MT_ALIAS_COUNT', '30'))
    added = 0
    for i in range(first, first + count):
        r = subprocess.run(['ip', 'addr', 'add', f'172.30.0.{i}/24', 'dev', 'eth0'],
                           capture_output=True)
        added += r.returncode == 0
    log(NODE, f'{added} extra device addresses (172.30.0.{first}-{first + count - 1})')

    class Banner(socketserver.BaseRequestHandler):
        def handle(self):
            try:
                self.request.sendall(self.server.banner)
                self.request.settimeout(2)
                self.request.recv(64)
            except OSError:
                pass

    socketserver.ThreadingTCPServer.allow_reuse_address = True
    for port, banner in ((23, b'\r\nRTU-200 login: '), (80, b'HTTP/1.0 401 Unauthorized\r\n\r\n')):
        s = socketserver.ThreadingTCPServer(('0.0.0.0', port), Banner)
        s.banner = banner
        threading.Thread(target=s.serve_forever, daemon=True).start()
    while True:
        time.sleep(3600)


ROLES = {'broker': role_broker, 'plc': role_plc, 'hmi': role_hmi, 'sensor': role_sensor,
         'historian': role_historian, 'c2': role_c2, 'devices': role_devices}

if __name__ == '__main__':
    role = sys.argv[1] if len(sys.argv) > 1 else ''
    if role not in ROLES:
        sys.exit(f'usage: node.py <{"|".join(ROLES)}>')
    NODE = os.getenv('MT_NODE', role)
    try:
        ROLES[role]()
    except KeyboardInterrupt:
        pass
