"""
Unit tests — Digital Twin (Module 1). No Docker needed: Docker calls are mocked.
"""
import json
import struct
import subprocess
from pathlib import Path

import pandas as pd
import pytest

import config
from modules.twin import controller as tw
from modules.twin.pcap_to_conn import pcap_to_conn_df, read_pcap

SYN, ACK, FIN, RST, PSH = 0x02, 0x10, 0x01, 0x04, 0x08


# ── helpers: craft a libpcap file by hand ─────────────────────────────────────

def _ip(a):
    return bytes(int(x) for x in a.split('.'))


def _frame(src, dst, sport, dport, flags=0, payload=b'', proto=6):
    if proto == 6:
        l4 = struct.pack('>HHIIBBHHH', sport, dport, 0, 0, 5 << 4, flags, 1024, 0, 0) + payload
    else:
        l4 = struct.pack('>HHHH', sport, dport, 8 + len(payload), 0) + payload
    ip = struct.pack('>BBHHHBBH4s4s', 0x45, 0, 20 + len(l4), 0, 0, 64, proto, 0, _ip(src), _ip(dst))
    return b'\x00' * 12 + b'\x08\x00' + ip + l4


def _pcap(path, packets):
    with open(path, 'wb') as f:
        f.write(struct.pack('<IHHiIII', 0xA1B2C3D4, 2, 4, 0, 0, 65535, 1))
        for ts, fr in packets:
            f.write(struct.pack('<IIII', int(ts), int((ts % 1) * 1e6), len(fr), len(fr)) + fr)
    return path


A, B = '172.30.0.100', '172.30.0.20'


@pytest.mark.rtm("UT-TW-01", "FR2.6")
def test_full_tcp_session_is_sf_with_zeek_history(tmp_path):
    p = _pcap(tmp_path / 't.pcap', [
        (1.0, _frame(A, B, 40000, 502, SYN)),
        (1.1, _frame(B, A, 502, 40000, SYN | ACK)),
        (1.2, _frame(A, B, 40000, 502, ACK)),
        (1.3, _frame(A, B, 40000, 502, PSH | ACK, b'\x00\x01' * 6)),
        (1.4, _frame(B, A, 502, 40000, PSH | ACK, b'\x00\x01' * 5)),
        (1.5, _frame(A, B, 40000, 502, FIN | ACK)),
        (1.6, _frame(B, A, 502, 40000, FIN | ACK)),
    ])
    df = pcap_to_conn_df(p)
    assert len(df) == 1
    r = df.iloc[0]
    assert r['conn_state'] == 'SF'
    assert r['history'] == 'ShADdFf'          # responder sent no pure ACK
    assert (r['orig_bytes'], r['resp_bytes']) == (12, 10)
    assert (r['orig_pkts'], r['resp_pkts']) == (4, 3)
    assert r['service'] == 'modbus'
    assert r['duration'] == pytest.approx(0.6)


@pytest.mark.rtm("UT-TW-02", "FR2.6")
@pytest.mark.parametrize("packets,state", [
    ([(1, _frame(A, B, 1, 23, SYN))], 'S0'),
    ([(1, _frame(A, B, 1, 23, SYN)), (1.1, _frame(B, A, 23, 1, RST | ACK))], 'REJ'),
    ([(1, _frame(A, B, 1, 23, SYN)), (1.1, _frame(B, A, 23, 1, SYN | ACK)),
      (1.2, _frame(A, B, 1, 23, RST))], 'RSTO'),
    ([(1, _frame(A, B, 1, 23, SYN)), (1.1, _frame(B, A, 23, 1, SYN | ACK)),
      (1.2, _frame(A, B, 1, 23, ACK))], 'S1'),
    ([(1, _frame(A, B, 1, 23, ACK, b'x'))], 'OTH'),
])
def test_conn_state_follows_zeek_definitions(tmp_path, packets, state):
    df = pcap_to_conn_df(_pcap(tmp_path / 's.pcap', packets))
    assert df.iloc[0]['conn_state'] == state


@pytest.mark.rtm("UT-TW-03", "FR2.6")
def test_udp_and_reused_ports_make_separate_connections(tmp_path):
    p = _pcap(tmp_path / 'u.pcap', [
        (1.0, _frame(A, B, 5000, 53, payload=b'q' * 10, proto=17)),
        (2.0, _frame(A, B, 40001, 80, SYN)), (2.1, _frame(B, A, 80, 40001, RST | ACK)),
        (3.0, _frame(A, B, 40001, 80, SYN)),          # new SYN after the reset → new connection
    ])
    df = pcap_to_conn_df(p)
    assert list(df['proto']) == ['udp', 'tcp', 'tcp']
    assert df.iloc[0]['conn_state'] == 'S0'           # one-way UDP
    assert list(df['conn_state'][1:]) == ['REJ', 'S0']


@pytest.mark.rtm("UT-TW-04", "FR2.6")
def test_non_pcap_file_is_rejected(tmp_path):
    bad = tmp_path / 'x.pcap'
    bad.write_bytes(b'not a pcap file at all.....')
    with pytest.raises(ValueError, match='not a libpcap'):
        list(read_pcap(bad))


def _flows(rows):
    return pd.DataFrame(rows, columns=['ts', 'id.orig_h', 'id.resp_h', 'id.resp_p',
                                       'orig_bytes', 'resp_bytes'])


@pytest.mark.rtm("UT-TW-05", "FR2.9")
def test_labels_sandbox_traffic_with_the_sample_and_the_rest_benign():
    df = _flows([(1, tw.config.TWIN_SANDBOX_IP, '172.30.0.150', 23, 0, 0),
                 (2, '172.30.0.30', '172.30.0.20', 502, 12, 10)])
    out = tw.label_flows(df, 'mt_scan', tw.EMULATORS['mt_scan'], 0, 30)
    assert list(out['label']) == ['Malicious', 'benign']
    assert list(out['detailed-label']) == ['PartOfAHorizontalPortScan', '-']


@pytest.mark.rtm("UT-TW-06", "FR2.9")
def test_multistage_flows_are_labelled_by_stage_signature():
    sb = tw.config.TWIN_SANDBOX_IP
    df = _flows([(1, sb, tw.C2_IP, 6667, 20, 15), (2, sb, '172.30.0.160', 23, 0, 0),
                 (3, sb, tw.C2_IP, 80, 80, 65000), (4, sb, '172.30.0.20', 502, 12, 12)])
    out = tw.label_flows(df, 'mt_multistage', tw.EMULATORS['mt_multistage'], 0, 40)
    assert list(out['detailed-label']) == ['C&C-HeartBeat', 'PartOfAHorizontalPortScan',
                                           'C&C-FileDownload', 'Attack']


@pytest.mark.rtm("UT-TW-07", "FR2.4")
def test_protocol_mix_groups_iiot_protocols():
    df = _flows([(1, 'a', 'b', 502, 10, 10), (2, 'a', 'b', 502, 10, 10), (3, 'a', 'b', 1883, 5, 0),
                 (4, 'a', 'b', 9999, 1, 1)])
    mix = tw.protocol_mix(df).set_index('protocol')
    assert mix.loc['Modbus', 'connections'] == 2
    assert mix.loc['MQTT', 'connections'] == 1
    assert mix.loc['Other', 'connections'] == 1
    assert mix.loc['Modbus', 'bytes'] == 40


# ── controller with Docker mocked ─────────────────────────────────────────────

class _Docker:
    """Records docker commands and returns canned answers."""
    def __init__(self, ps=None):
        self.calls = []
        self.ps = ps

    def __call__(self, args, timeout=60, check=True):
        self.calls.append(args)
        out = ''
        if args[:2] == ['docker', 'compose'] and 'ps' in args:
            out = self.ps or ''
        return subprocess.CompletedProcess(args, 0, out, '')


@pytest.mark.rtm("UT-TW-08", "FR2.3")
def test_status_lists_nodes_with_role_and_ip(monkeypatch):
    ps = '\n'.join(json.dumps({'Service': s, 'State': 'running', 'Status': 'Up'})
                   for s in ('plc', 'broker', 'hmi'))
    monkeypatch.setattr(tw, '_run', _Docker(ps))
    rows = tw.status()
    assert [r['node'] for r in rows] == ['broker', 'plc', 'hmi']      # ROLES order
    assert rows[1]['ip'] == '172.30.0.20' and rows[1]['role'].startswith('PLC')
    assert tw.is_running()


@pytest.mark.rtm("UT-TW-09", "FR2.5", "SEC-2")
def test_sandbox_runs_locked_down():
    args = tw._sandbox_args('mt-sbx-x', 30, ['--network', 'maltwin_iiot'])
    for flag in ('--read-only', 'no-new-privileges', '--pids-limit', '--memory', '--cpus'):
        assert flag in args
    assert args[args.index('--cap-drop') + 1] == 'ALL'
    assert args[args.index('--user') + 1] == '65534:65534'
    assert not any(a in ('-v', '--volume', '--privileged') for a in args)


@pytest.mark.rtm("UT-TW-10", "SEC-2", "FR-B5")
def test_twin_network_is_internal_and_isolated():
    text = config.TWIN_COMPOSE_FILE.read_text(encoding='utf-8')
    assert 'internal: true' in text
    assert 'privileged' not in text
    assert 'volumes:' not in text                     # no host mounts for any node
    assert config.TWIN_SUBNET in text


@pytest.mark.rtm("UT-TW-11", "FR2.5")
def test_live_samples_refused_unless_enabled(monkeypatch, tmp_path):
    monkeypatch.setattr(tw, 'is_running', lambda: True)
    monkeypatch.setattr(tw.config, 'TWIN_ALLOW_LIVE_SAMPLES', False)
    elf = tmp_path / 'sample'
    elf.write_bytes(b'\x7fELF' + b'\x00' * 100)
    with pytest.raises(tw.TwinError, match='live samples are disabled'):
        tw.run_sample(elf)
    txt = tmp_path / 'note.txt'
    txt.write_text('hello')
    with pytest.raises(tw.TwinError, match='only Linux ELF'):
        tw.run_sample(txt)


@pytest.mark.rtm("UT-TW-12", "FR2.1")
def test_run_refused_when_twin_not_running(monkeypatch):
    monkeypatch.setattr(tw, 'is_running', lambda: False)
    with pytest.raises(tw.TwinError, match='not running'):
        tw.run_sample('mt_scan')


@pytest.mark.rtm("UT-TW-13", "FR2.8")
def test_emulators_only_target_the_twin_subnet():
    common = (config.TWIN_DIR / 'emulators' / 'mt_common.h').read_text(encoding='utf-8')
    assert '#define MT_SUBNET   "172.30.0.0"' in common
    for c in (config.TWIN_DIR / 'emulators').glob('mt_*.c'):
        src = c.read_text(encoding='utf-8')
        # every connection goes through mt_connect() or checks mt_allowed() first
        if 'connect(' in src.replace('mt_connect(', ''):
            assert 'mt_allowed(' in src, f'{c.name} connects without the subnet check'


@pytest.mark.rtm("UT-TW-14", "FR2.6")
def test_docker_missing_gives_actionable_error(monkeypatch):
    def boom(*a, **k):
        raise FileNotFoundError
    monkeypatch.setattr(subprocess, 'run', boom)
    with pytest.raises(tw.TwinError, match='Install Docker Desktop'):
        tw._run(['docker', 'info'])
