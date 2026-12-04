# modules/twin/controller.py
"""
Digital Twin controller (Module 1).

Drives the twin with the Docker CLI (no Python Docker SDK needed):

  up() / down() / status()     start, stop and inspect the simulated plant
                               (twin/docker-compose.yml)                FR2.1, FR2.3, FR-B5
  node_logs()                  application messages exchanged by the nodes FR2.2
  run_sample()                 one analysis run:                         FR2.5, FR2.6
      1. start a packet capture on the twin bridge
      2. run the sample in a locked-down sandbox container on the twin network
      3. stop the sample after `duration` seconds, stop the capture
      4. convert the pcap to a Zeek conn.log (Zeek in Docker, or the built-in converter)
      5. label the flows (sandbox traffic = the sample's behaviour, the rest = benign plant traffic)
      6. write run.json with SHA-256, timing, converter and label counts
  protocol_mix()               traffic by protocol for the dashboard chart FR2.4

Sandbox isolation (SEC-2): the twin network is `internal: true` (no route to
the host or internet); the sandbox runs with a read-only filesystem, all
capabilities dropped, no-new-privileges, an unprivileged user, PID, memory and
CPU limits, no volume mounts, and is removed after the run.

Samples
  Built-in emulators (twin/emulators): harmless programs that reproduce IoT
  malware network behaviour. They are compiled into the twin image.
  A user-supplied ELF runs only when MALTWIN_ALLOW_LIVE_SAMPLES=1. That switch
  exists for supervised research with real samples and is off by default.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
import tempfile
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional, Union

import pandas as pd

import config
from modules.dynamic.zeek_parser import parse_conn_log, write_conn_log

# What each built-in emulator does, and the IoT-23-style label its traffic gets.
EMULATORS: dict[str, dict] = {
    'mt_scan':          {'label': 'Malicious', 'detailed': 'PartOfAHorizontalPortScan',
                         'behaviour': 'PortScan',
                         'description': 'Telnet/SSH/HTTP scan of the plant network (Mirai stage 1)'},
    'mt_beacon':        {'label': 'Malicious', 'detailed': 'C&C-HeartBeat', 'behaviour': 'C&C',
                         'description': 'Command-and-control heartbeat every ~3 s'},
    'mt_download':      {'label': 'Malicious', 'detailed': 'C&C-FileDownload',
                         'behaviour': 'FileDownload',
                         'description': 'Downloads second-stage files over HTTP'},
    'mt_modbus_attack': {'label': 'Malicious', 'detailed': 'Attack', 'behaviour': 'Attack',
                         'description': 'Floods the PLC with Modbus register writes'},
    'mt_multistage':    {'label': 'Malicious', 'detailed': 'Multistage', 'behaviour': 'Mixed',
                         'description': 'Beacon → scan → download → PLC attack (a new variant)'},
    'mt_benign_poller': {'label': 'benign', 'detailed': '-', 'behaviour': 'Benign',
                         'description': 'Well-behaved IIoT client: Modbus reads, historian checks'},
}
# The twin's attacker-side stub (C2 server and file host).
C2_IP = '172.30.0.66'

ROLES = {
    'broker': 'MQTT broker', 'plc': 'PLC (Modbus/TCP)', 'hmi': 'HMI / SCADA client',
    'sensor1': 'Temperature sensor', 'sensor2': 'Temperature sensor', 'sensor3': 'Pressure sensor',
    'historian': 'Historian', 'c2': 'C2 stub (attacker side)', 'devices': 'Field devices (30 IPs)',
}


class TwinError(RuntimeError):
    """A Docker or twin operation failed; the message says what to do."""


# ── Docker helpers ────────────────────────────────────────────────────────────

def _run(args: list[str], timeout: float = 60, check: bool = True) -> subprocess.CompletedProcess:
    try:
        r = subprocess.run(args, capture_output=True, text=True, timeout=timeout,
                           encoding='utf-8', errors='replace')
    except FileNotFoundError:
        raise TwinError("Error: Docker not found. Cause: the docker command is not installed. "
                        "Action: Install Docker Desktop (WSL 2) and start it.")
    except subprocess.TimeoutExpired:
        raise TwinError(f"Error: Docker did not answer within {timeout:.0f} s "
                        f"({' '.join(args[:3])}). Action: Check Docker Desktop is running.")
    if check and r.returncode != 0:
        raise TwinError(f"Error: `{' '.join(args[:4])}` failed. Cause: "
                        f"{(r.stderr or r.stdout).strip()[-400:]}")
    return r


def _compose(*args: str, timeout: float = 120, check: bool = True) -> subprocess.CompletedProcess:
    return _run(['docker', 'compose', '-f', str(config.TWIN_COMPOSE_FILE), *args],
                timeout=timeout, check=check)


def docker_status() -> tuple[bool, str]:
    """(ready, detail) — is the Docker daemon reachable with the compose plugin?"""
    if shutil.which('docker') is None:
        return False, 'Docker not installed'
    try:
        r = _run(['docker', 'info', '--format', '{{.ServerVersion}}'], timeout=5, check=False)
        if r.returncode != 0:
            return False, 'Docker installed but the daemon is not running'
        c = _run(['docker', 'compose', 'version', '--short'], timeout=5, check=False)
        if c.returncode != 0:
            return False, 'docker compose plugin missing'
        return True, f'Docker {r.stdout.strip()} · compose {c.stdout.strip()}'
    except TwinError as e:
        return False, str(e)


def image_exists(image: str) -> bool:
    try:
        return _run(['docker', 'image', 'inspect', image], timeout=10, check=False).returncode == 0
    except TwinError:
        return False


# ── Lifecycle (FR2.1, FR-B5) ──────────────────────────────────────────────────

def build(timeout: float = 1200) -> str:
    """Build the twin image and copy the emulator binaries to twin/samples/bin."""
    _compose('build', timeout=timeout)
    export_samples(timeout=timeout)
    return 'Twin image built'


def export_samples(timeout: float = 600) -> list[Path]:
    """Copy the compiled emulators to the host so the static model can analyse them."""
    dest = config.TWIN_SAMPLES_DIR
    dest.mkdir(parents=True, exist_ok=True)
    import os
    args = ['docker', 'build', '--target', 'samples', '--output', f'type=local,dest={dest}']
    for name, env in (('BUILD_BASE', 'MT_BUILD_BASE'), ('NODE_BASE', 'MT_NODE_BASE'),
                      ('INSTALL_PKGS', 'MT_INSTALL_PKGS')):
        if os.getenv(env):
            args += ['--build-arg', f'{name}={os.getenv(env)}']
    _run(args + [str(config.TWIN_DIR)], timeout=timeout)
    return sorted(p for p in dest.iterdir() if p.is_file())


def up(timeout: float = 1200) -> str:
    """Create the isolated network and start every plant node (builds on first use)."""
    _compose('up', '-d', '--build' if not image_exists(config.TWIN_IMAGE) else '--no-build',
             timeout=timeout)
    if not config.TWIN_SAMPLES_DIR.exists() or not any(config.TWIN_SAMPLES_DIR.iterdir()):
        export_samples()
    return 'Digital Twin started'


def down(timeout: float = 120) -> str:
    """Stop and remove the plant containers and the network."""
    for name in _leftover_run_containers():
        _run(['docker', 'rm', '-f', name], timeout=30, check=False)
    _compose('down', timeout=timeout)
    return 'Digital Twin stopped'


def _leftover_run_containers() -> list[str]:
    r = _run(['docker', 'ps', '-a', '--format', '{{.Names}}'], timeout=15, check=False)
    return [n for n in r.stdout.split() if n.startswith(('mt-cap-', 'mt-sbx-'))]


def status() -> list[dict]:
    """One row per plant node: service, role, state, IP (FR2.3)."""
    r = _compose('ps', '-a', '--format', 'json', timeout=30, check=False)
    rows = []
    if r.returncode != 0 or not r.stdout.strip():
        return rows
    text = r.stdout.strip()
    items = json.loads(text) if text.startswith('[') else [json.loads(l) for l in text.splitlines() if l.strip()]
    for it in items:
        svc = it.get('Service', '')
        rows.append({'node': svc, 'role': ROLES.get(svc, svc), 'state': it.get('State', ''),
                     'status': it.get('Status', ''), 'ip': _service_ip(svc)})
    order = list(ROLES)
    return sorted(rows, key=lambda x: order.index(x['node']) if x['node'] in order else 99)


def _service_ip(svc: str) -> str:
    try:
        text = config.TWIN_COMPOSE_FILE.read_text(encoding='utf-8')
    except OSError:
        return ''
    m = re.search(rf'^  {re.escape(svc)}:\n(?:    .*\n)*?    networks: \{{iiot: \{{ipv4_address: ([\d.]+)', text, re.M)
    return m.group(1) if m else ''


def is_running() -> bool:
    rows = status()
    return bool(rows) and all(r['state'] == 'running' for r in rows)


def node_logs(tail: int = 60) -> list[str]:
    """Recent application messages from all nodes, oldest first (FR2.2)."""
    r = _compose('logs', '--no-color', '--tail', str(tail), timeout=30, check=False)
    lines = [l for l in r.stdout.splitlines() if '|' in l]
    def key(l):
        m = re.search(r'\| (\d\d:\d\d:\d\d)', l)
        return m.group(1) if m else ''
    return sorted(lines, key=key)[-tail:]


# ── Sample runs (FR2.5, FR2.6) ────────────────────────────────────────────────

@dataclass
class RunResult:
    run_id: str
    sample: str
    sha256: str
    run_dir: str
    conn_log: str
    labelled_log: str
    flows: int
    sandbox_flows: int
    label_counts: dict
    converter: str
    capture_mode: str
    started: str
    duration_s: float
    sandbox_output: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def sha256_file(path: Union[str, Path]) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def _is_elf(path: Path) -> bool:
    with open(path, 'rb') as f:
        return f.read(4) == b'\x7fELF'


def bridge_visible() -> bool:
    """Can a host-network container see the twin bridge? (False on some Docker Desktop setups.)"""
    r = _run(['docker', 'run', '--rm', '--network', 'host', config.TWIN_IMAGE,
              'cat', f'/sys/class/net/{config.TWIN_BRIDGE}/operstate'], timeout=60, check=False)
    return r.returncode == 0


def _sandbox_args(name: str, duration: int, network: list[str]) -> list[str]:
    return ['docker', 'run', '-d', '--name', name, *network,
            '--read-only', '--tmpfs', '/tmp:size=16m',
            '--cap-drop', 'ALL', '--security-opt', 'no-new-privileges',
            '--pids-limit', '64', '--memory', '256m', '--cpus', '0.5',
            '--user', '65534:65534', '-e', f'MT_DURATION={duration}']


def run_sample(sample: Union[str, Path], duration: int = 30, capture_mode: str = 'auto',
               converter: Optional[str] = None, progress=None) -> RunResult:
    """
    Execute one sample inside the twin and return its labelled capture.

    sample        an emulator name (see EMULATORS) or the path of an ELF file
    duration      seconds the sample runs before it is stopped
    capture_mode  'bridge' (all plant traffic), 'sandbox' (only the sample's
                  traffic), or 'auto' (bridge when visible, else sandbox)
    progress      optional callback(str) for the dashboard
    """
    say = progress or (lambda m: None)
    if not is_running():
        raise TwinError("Error: the Digital Twin is not running. Action: Start the twin first.")
    duration = int(max(5, min(duration, 600)))

    sample_path: Optional[Path] = None
    if isinstance(sample, str) and sample in EMULATORS:
        name, image, cmd = sample, config.TWIN_IMAGE, [f'/samples/{sample}']
        bin_path = config.TWIN_SAMPLES_DIR / sample
        digest = sha256_file(bin_path) if bin_path.exists() else ''
        meta = EMULATORS[sample]
    else:
        sample_path = Path(sample)
        if not sample_path.is_file() or not _is_elf(sample_path):
            raise TwinError("Error: sample rejected. Cause: only Linux ELF files run in the twin. "
                            "Action: Pick a built-in emulator or an ELF binary.")
        if not config.TWIN_ALLOW_LIVE_SAMPLES:
            raise TwinError("Error: live samples are disabled. Cause: MALTWIN_ALLOW_LIVE_SAMPLES "
                            "is not set. Action: Use a built-in emulator, or enable live samples "
                            "only with your supervisor's approval.")
        name, digest = sample_path.name, sha256_file(sample_path)
        image, cmd = f'maltwin-sample:{digest[:12]}', ['/sample/bin']
        meta = {'label': 'unknown', 'detailed': '-', 'behaviour': 'Unknown'}
        with tempfile.TemporaryDirectory() as ctx:
            shutil.copy2(sample_path, Path(ctx) / 'bin')
            (Path(ctx) / 'Dockerfile').write_text(
                f'FROM {config.TWIN_IMAGE}\nCOPY --chmod=555 bin /sample/bin\n', encoding='utf-8')
            _run(['docker', 'build', '-q', '-t', image, ctx], timeout=300)

    stamp = datetime.now(timezone.utc).strftime('%Y%m%d-%H%M%S')
    run_id = f'{stamp}-{re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:40]}'
    run_dir = (config.TWIN_RUNS_DIR / run_id).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    cap, sbx = f'mt-cap-{run_id}'.lower(), f'mt-sbx-{run_id}'.lower()

    mode = capture_mode
    if mode == 'auto':
        mode = 'bridge' if bridge_visible() else 'sandbox'
    cap_caps = ['--cap-drop', 'ALL'] + sum((['--cap-add', c] for c in
                ('NET_RAW', 'NET_ADMIN', 'CHOWN', 'SETUID', 'SETGID', 'DAC_OVERRIDE')), [])
    tcpdump = ['tcpdump', '-U', '-n', '-w', '/capture/traffic.pcap']
    say(f'Starting packet capture ({mode} mode)')
    if mode == 'bridge':
        _run(['docker', 'run', '-d', '--name', cap, '--network', 'host', *cap_caps,
              '-v', f'{run_dir}:/capture', config.TWIN_IMAGE,
              *tcpdump[:1], '-i', config.TWIN_BRIDGE, *tcpdump[1:], 'net', config.TWIN_SUBNET])
        net = ['--network', config.TWIN_NETWORK, '--ip', config.TWIN_SANDBOX_IP]
    else:
        _run(['docker', 'run', '-d', '--name', cap, '--network', config.TWIN_NETWORK,
              '--ip', config.TWIN_SANDBOX_IP, *cap_caps, '-v', f'{run_dir}:/capture',
              config.TWIN_IMAGE, *tcpdump[:1], '-i', 'eth0', *tcpdump[1:]])
        net = ['--network', f'container:{cap}']

    started = datetime.now(timezone.utc)
    t0 = time.time()
    output: list[str] = []
    try:
        time.sleep(2)                                       # baseline plant traffic
        say(f'Running {name} in the sandbox for {duration} s')
        _run(_sandbox_args(sbx, duration, net) + [image, *cmd])
        deadline = time.time() + duration + 10
        while time.time() < deadline:
            st = _run(['docker', 'inspect', '-f', '{{.State.Running}}', sbx], timeout=15, check=False)
            if st.stdout.strip() != 'true':
                break
            time.sleep(1)
        _run(['docker', 'stop', '-t', '2', sbx], timeout=30, check=False)
        output = _run(['docker', 'logs', sbx], timeout=30, check=False).stdout.splitlines()[-200:]
        time.sleep(2)
    finally:
        _run(['docker', 'rm', '-f', sbx], timeout=30, check=False)
        _run(['docker', 'stop', '-t', '5', cap], timeout=30, check=False)
        _run(['docker', 'rm', '-f', cap], timeout=30, check=False)
        if sample_path is not None:
            _run(['docker', 'rmi', '-f', image], timeout=60, check=False)
    t1 = time.time()
    (run_dir / 'sandbox.log').write_text('\n'.join(output), encoding='utf-8')

    pcap = run_dir / 'traffic.pcap'
    if not pcap.exists() or pcap.stat().st_size <= 24:
        raise TwinError("Error: the capture is empty. Cause: the capture container could not see "
                        "the twin traffic. Action: Retry with capture mode 'sandbox'.")
    say('Converting the capture to a Zeek conn.log')
    used = to_conn_log(pcap, run_dir / 'conn.log', converter or config.TWIN_CONVERTER)

    df = parse_conn_log(run_dir / 'conn.log')
    df = label_flows(df, name, meta, t0 + 2, duration)
    write_conn_log(df, run_dir / 'conn.log.labeled', labelled=True)
    sb = df['id.orig_h'].eq(config.TWIN_SANDBOX_IP) | df['id.resp_h'].eq(config.TWIN_SANDBOX_IP)
    counts = df.groupby(['label', 'detailed-label']).size()
    result = RunResult(
        run_id=run_id, sample=name, sha256=digest, run_dir=str(run_dir),
        conn_log=str(run_dir / 'conn.log'), labelled_log=str(run_dir / 'conn.log.labeled'),
        flows=int(len(df)), sandbox_flows=int(sb.sum()),
        label_counts={f'{a} / {b}': int(v) for (a, b), v in counts.items()},
        converter=used, capture_mode=mode, started=started.isoformat(timespec='seconds'),
        duration_s=round(t1 - t0, 1), sandbox_output=output[-30:])
    (run_dir / 'run.json').write_text(json.dumps(result.to_dict(), indent=2), encoding='utf-8')
    say(f'Done: {result.flows} connections, {result.sandbox_flows} from the sample')
    return result


def to_conn_log(pcap: Path, out: Path, converter: str = 'auto') -> str:
    """Convert pcap → conn.log. Returns 'zeek' or 'builtin'."""
    if converter in ('auto', 'zeek') and image_exists(config.ZEEK_IMAGE):
        d = pcap.parent.resolve()
        r = _run(['docker', 'run', '--rm', '--network', 'none', '-v', f'{d}:/capture',
                  '-w', '/capture', config.ZEEK_IMAGE, 'zeek', '-C', '-r', pcap.name,
                  'LogAscii::use_json=F'], timeout=300, check=False)
        produced = d / 'conn.log'
        if r.returncode == 0 and produced.exists():
            if produced.resolve() != out.resolve():
                shutil.move(str(produced), out)
            return 'zeek'
        if converter == 'zeek':
            raise TwinError(f"Error: Zeek failed. Cause: {(r.stderr or r.stdout).strip()[-300:]}")
    elif converter == 'zeek':
        raise TwinError(f"Error: Zeek image {config.ZEEK_IMAGE} not found. "
                        f"Action: docker pull {config.ZEEK_IMAGE}")
    from modules.twin.pcap_to_conn import pcap_to_conn_df
    write_conn_log(pcap_to_conn_df(pcap), out, labelled=False)
    return 'builtin'


def label_flows(df: pd.DataFrame, sample: str, meta: dict, start_ts: float,
                duration: int) -> pd.DataFrame:
    """
    IoT-23-style labels for a twin capture.

    Flows to or from the sandbox take the sample's label (for mt_multistage,
    by stage window); every other flow is ordinary plant traffic → benign.
    """
    df = df.copy()
    sb = df['id.orig_h'].eq(config.TWIN_SANDBOX_IP) | df['id.resp_h'].eq(config.TWIN_SANDBOX_IP)
    df['label'] = 'benign'
    df['detailed-label'] = '-'
    if sample == 'mt_multistage':
        # Each stage has its own traffic signature, so label by destination, not time
        port = pd.to_numeric(df['id.resp_p'], errors='coerce')
        to_c2 = df['id.resp_h'].eq(C2_IP)
        detail = pd.Series('PartOfAHorizontalPortScan', index=df.index)
        detail[to_c2 & port.eq(6667)] = 'C&C-HeartBeat'
        detail[to_c2 & port.eq(80)] = 'C&C-FileDownload'
        detail[port.eq(502)] = 'Attack'
        df.loc[sb, 'label'] = 'Malicious'
        df.loc[sb, 'detailed-label'] = detail[sb]
    else:
        df.loc[sb, 'label'] = meta['label']
        df.loc[sb, 'detailed-label'] = meta['detailed']
    return df


def protocol_mix(df: pd.DataFrame) -> pd.DataFrame:
    """Connections and bytes by protocol: Modbus, MQTT, HTTP, Telnet, C&C, other (FR2.4)."""
    port = pd.to_numeric(df.get('id.resp_p'), errors='coerce')
    proto = pd.Series('Other', index=df.index)
    proto[port.eq(502)] = 'Modbus'
    proto[port.isin([1883, 8883])] = 'MQTT'
    proto[port.isin([80, 8080])] = 'HTTP'
    proto[port.isin([23, 2323])] = 'Telnet'
    proto[port.eq(22)] = 'SSH'
    proto[port.eq(6667)] = 'IRC / C&C'
    by = pd.to_numeric(df.get('orig_bytes'), errors='coerce').fillna(0) + \
        pd.to_numeric(df.get('resp_bytes'), errors='coerce').fillna(0)
    out = pd.DataFrame({'protocol': proto, 'bytes': by}).groupby('protocol').agg(
        connections=('protocol', 'size'), bytes=('bytes', 'sum')).reset_index()
    return out.sort_values('connections', ascending=False, ignore_index=True)


def list_runs() -> list[dict]:
    """Previous runs, newest first."""
    runs = []
    if config.TWIN_RUNS_DIR.exists():
        for p in config.TWIN_RUNS_DIR.glob('*/run.json'):
            try:
                runs.append(json.loads(p.read_text(encoding='utf-8')))
            except (OSError, ValueError):
                pass
    return sorted(runs, key=lambda r: r.get('run_id', ''), reverse=True)
