# modules/twin/pcap_to_conn.py
"""
Built-in pcap → Zeek conn.log converter (fallback when Zeek is unavailable).

The Digital Twin normally runs real Zeek (`zeek -r traffic.pcap`) in its own
container. This module produces the same conn.log columns in pure Python so
the pipeline still works, and is testable, on a machine where the Zeek image
cannot be pulled. It follows Zeek's documented semantics for the fields the
dynamic model uses:

  ts, duration            first packet time, last − first
  orig_/resp_bytes        TCP/UDP payload bytes per direction
  orig_/resp_pkts         packets per direction
  orig_/resp_ip_bytes     IP total length per direction
  conn_state              S0 S1 SF REJ S2 S3 RSTO RSTR RSTOS0 RSTRH SH SHR OTH
  history                 Zeek letters (S h A D F R; upper = originator),
                          each recorded once, in order of first occurrence
  service                 modbus / mqtt / http / dns / ssh when the port matches
                          and payload flowed both ways

Known differences from Zeek: no protocol parsing (service is port-based),
payload bytes are summed rather than computed from sequence numbers, and
retransmissions are not separated. The run metadata records which converter
was used.
"""
from __future__ import annotations

import struct
from pathlib import Path
from typing import Iterator, Optional, Union

import numpy as np
import pandas as pd

from modules.dynamic.zeek_parser import ZEEK_CONN_FIELDS

_SERVICE_PORTS = {502: 'modbus', 1883: 'mqtt', 80: 'http', 8080: 'http', 53: 'dns', 22: 'ssh'}
_FIN, _SYN, _RST, _ACK = 0x01, 0x02, 0x04, 0x10


def read_pcap(path: Union[str, Path]) -> Iterator[tuple[float, bytes]]:
    """Yield (timestamp, ethernet frame) from a classic libpcap file."""
    with open(path, 'rb') as f:
        hdr = f.read(24)
        if len(hdr) < 24:
            return
        magic = struct.unpack('<I', hdr[:4])[0]
        if magic in (0xA1B2C3D4, 0xA1B23C4D):
            endian = '<'
        elif magic in (0xD4C3B2A1, 0x4D3CB2A1):
            endian = '>'
        else:
            raise ValueError(f'{path}: not a libpcap file (magic {magic:#x})')
        nano = magic in (0xA1B23C4D, 0x4D3CB2A1)
        linktype = struct.unpack(endian + 'I', hdr[20:24])[0]
        if linktype != 1:
            raise ValueError(f'{path}: unsupported link type {linktype} (expected Ethernet)')
        while True:
            rec = f.read(16)
            if len(rec) < 16:
                return
            sec, frac, incl, _ = struct.unpack(endian + 'IIII', rec)
            data = f.read(incl)
            if len(data) < incl:
                return
            yield sec + frac / (1e9 if nano else 1e6), data


def _parse(frame: bytes) -> Optional[dict]:
    if len(frame) < 34:
        return None
    eth_type = struct.unpack('>H', frame[12:14])[0]
    off = 14
    if eth_type == 0x8100:                       # VLAN tag
        eth_type = struct.unpack('>H', frame[16:18])[0]
        off = 18
    if eth_type != 0x0800:
        return None
    ip = frame[off:]
    ihl = (ip[0] & 0x0F) * 4
    total_len = struct.unpack('>H', ip[2:4])[0]
    proto = ip[9]
    src = '.'.join(str(b) for b in ip[12:16])
    dst = '.'.join(str(b) for b in ip[16:20])
    l4 = ip[ihl:total_len] if total_len >= ihl else ip[ihl:]
    p = {'src': src, 'dst': dst, 'ip_len': total_len, 'flags': 0, 'payload': 0, 'first4': b''}
    if proto == 6 and len(l4) >= 20:
        p['proto'] = 'tcp'
        p['sport'], p['dport'] = struct.unpack('>HH', l4[:4])
        doff = (l4[12] >> 4) * 4
        p['flags'] = l4[13]
        p['payload'] = max(0, len(l4) - doff)
        p['first4'] = l4[doff:doff + 4]
    elif proto == 17 and len(l4) >= 8:
        p['proto'] = 'udp'
        p['sport'], p['dport'] = struct.unpack('>HH', l4[:4])
        p['payload'] = max(0, len(l4) - 8)
    elif proto == 1:
        p['proto'] = 'icmp'
        p['sport'] = l4[0] if l4 else 0          # Zeek puts ICMP type/code in the port fields
        p['dport'] = l4[1] if len(l4) > 1 else 0
    else:
        return None
    return p


class _Conn:
    __slots__ = ('ts', 'last', 'orig', 'resp', 'proto', 'opk', 'rpk', 'oby', 'rby', 'oip', 'rip',
                 'hist', 'osyn', 'rsynack', 'ofin', 'rfin', 'orst', 'rrst', 'first_syn', 'closed',
                 'payload_start')

    def __init__(self, ts, orig, resp, proto):
        self.ts = self.last = ts
        self.orig, self.resp, self.proto = orig, resp, proto
        self.opk = self.rpk = self.oby = self.rby = self.oip = self.rip = 0
        self.hist = ''
        self.osyn = self.rsynack = self.ofin = self.rfin = self.orst = self.rrst = False
        self.first_syn = False
        self.closed = False
        self.payload_start = b''

    def add(self, ts, p, from_orig: bool):
        self.last = ts
        if from_orig:
            self.opk += 1; self.oby += p['payload']; self.oip += p['ip_len']
        else:
            self.rpk += 1; self.rby += p['payload']; self.rip += p['ip_len']
        if p['payload'] and not self.payload_start and from_orig:
            self.payload_start = p['first4']
        if self.proto != 'tcp':
            if p['payload']:
                self._letter('D', from_orig)
            return
        fl = p['flags']
        if fl & _SYN and not fl & _ACK:
            self._letter('S', from_orig)
            if from_orig:
                self.osyn = True
        if fl & _SYN and fl & _ACK:
            self._letter('H', from_orig)
            if not from_orig:
                self.rsynack = True
        if fl & _ACK and not fl & (_SYN | _FIN | _RST) and not p['payload']:
            self._letter('A', from_orig)
        if p['payload']:
            self._letter('D', from_orig)
        if fl & _FIN:
            self._letter('F', from_orig)
            if from_orig:
                self.ofin = True
            else:
                self.rfin = True
        if fl & _RST:
            self._letter('R', from_orig)
            if from_orig:
                self.orst = True
            else:
                self.rrst = True
        if self.orst or self.rrst or (self.ofin and self.rfin):
            self.closed = True

    def _letter(self, ch: str, from_orig: bool):
        c = ch if from_orig else ch.lower()
        if c not in self.hist:
            self.hist += c

    def state(self) -> str:
        if self.proto != 'tcp':
            return 'SF' if self.rpk else 'S0'
        est = self.osyn and self.rsynack
        if not self.osyn and not self.rsynack:
            return 'OTH'
        if self.osyn and not self.rsynack:
            if self.rrst:
                return 'REJ'
            if self.orst:
                return 'RSTOS0'
            if self.ofin:
                return 'SH'
            return 'S0'
        if not self.osyn and self.rsynack:
            if self.rrst:
                return 'RSTRH'
            if self.rfin:
                return 'SHR'
            return 'OTH'
        if est:
            if self.orst:
                return 'RSTO'
            if self.rrst:
                return 'RSTR'
            if self.ofin and self.rfin:
                return 'SF'
            if self.ofin:
                return 'S2'
            if self.rfin:
                return 'S3'
            return 'S1'
        return 'OTH'

    def service(self) -> str:
        if not (self.oby and self.rby):
            return '-'
        port = self.resp[1]
        svc = _SERVICE_PORTS.get(port, '-')
        if svc == 'http' and not self.payload_start[:3] in (b'GET', b'POS', b'HEA', b'PUT'):
            return '-'
        return svc


def pcap_to_conn_df(path: Union[str, Path]) -> pd.DataFrame:
    """Read a pcap and return one row per connection with Zeek conn.log columns."""
    conns: dict = {}
    done: list[_Conn] = []
    for ts, frame in read_pcap(path):
        p = _parse(frame)
        if p is None:
            continue
        a, b = (p['src'], p['sport']), (p['dst'], p['dport'])
        key = (p['proto'],) + tuple(sorted([a, b]))
        c = conns.get(key)
        is_new_syn = p['proto'] == 'tcp' and p['flags'] & _SYN and not p['flags'] & _ACK
        if c is not None and c.closed and is_new_syn:
            done.append(c)
            c = None
        if c is None:
            c = _Conn(ts, a, b, p['proto'])
            conns[key] = c
        c.add(ts, p, from_orig=(a == c.orig))
    done.extend(conns.values())
    done.sort(key=lambda c: c.ts)

    rows = []
    for i, c in enumerate(done):
        rows.append({
            'ts': round(c.ts, 6), 'uid': f'CMT{i:07d}',
            'id.orig_h': c.orig[0], 'id.orig_p': c.orig[1],
            'id.resp_h': c.resp[0], 'id.resp_p': c.resp[1],
            'proto': c.proto, 'service': c.service(),
            'duration': round(c.last - c.ts, 6) if c.last > c.ts else np.nan,
            'orig_bytes': c.oby, 'resp_bytes': c.rby,
            'conn_state': c.state(), 'local_orig': '-', 'local_resp': '-',
            'missed_bytes': 0, 'history': c.hist or '-',
            'orig_pkts': c.opk, 'orig_ip_bytes': c.oip,
            'resp_pkts': c.rpk, 'resp_ip_bytes': c.rip, 'tunnel_parents': '-',
        })
    return pd.DataFrame(rows, columns=ZEEK_CONN_FIELDS)
