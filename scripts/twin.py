#!/usr/bin/env python3
"""
Digital Twin command line (Module 1). The dashboard's Digital Twin page does the same.

  python scripts/twin.py build                 build the twin image and the emulator binaries
  python scripts/twin.py up | down | status    start / stop / inspect the simulated plant
  python scripts/twin.py logs                  recent messages between the nodes
  python scripts/twin.py run mt_scan --duration 30
                                               run one sample, capture its traffic
  python scripts/twin.py collect --repeats 3   labelled captures of every emulator plus
                                               benign-only runs → data/twin/ (training data)
  python scripts/twin.py soak --hours 4        reliability run (SRS REL-3): health check
                                               every minute, restarts and failures logged

Emulators: mt_scan, mt_beacon, mt_download, mt_modbus_attack, mt_multistage, mt_benign_poller
"""
import argparse
import json
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import config  # noqa: E402
from modules.twin import controller as tw  # noqa: E402


def cmd_status(_):
    ok, detail = tw.docker_status()
    print(f"Docker: {detail}")
    if not ok:
        return 1
    rows = tw.status()
    if not rows:
        print("Twin: not running")
        return 0
    for r in rows:
        print(f"  {r['node']:<10} {r['state']:<9} {r['ip']:<14} {r['role']}")
    return 0


def cmd_run(a):
    r = tw.run_sample(a.sample, duration=a.duration, capture_mode=a.capture,
                      converter=a.converter, progress=print)
    print(json.dumps({k: v for k, v in r.to_dict().items() if k != 'sandbox_output'}, indent=2))
    if a.analyse:
        _analyse(r)
    return 0


def _analyse(r):
    from modules.dynamic import DynamicDetector, parse_conn_log
    if not config.DYNAMIC_MODEL_PATH.exists():
        print("(no dynamic model yet — train it with scripts/train_dynamic.py)")
        return
    det = DynamicDetector.load(config.DYNAMIC_MODEL_PATH)
    rep = det.analyse_capture(parse_conn_log(r.conn_log))
    d = rep.to_dict()
    print(f"Dynamic verdict: {d.get('verdict')}  score {d.get('capture_score', 0):.2f}  "
          f"flagged {d['n_malicious_flows']}/{d['n_flows']}  behaviours {d['behaviour_profile']}")


def cmd_collect(a):
    """Several labelled runs of every emulator, plus benign-only runs, copied to data/twin/."""
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    plan = [s for s in tw.EMULATORS for _ in range(a.repeats)]
    plan += ['mt_benign_poller'] * a.benign_extra
    print(f"Collecting {len(plan)} runs of {a.duration} s each → {out}")
    done = 0
    for i, s in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] {s}")
        try:
            r = tw.run_sample(s, duration=a.duration, capture_mode=a.capture, converter=a.converter)
        except tw.TwinError as e:
            print(f"  skipped: {e}")
            continue
        dest = out / r.run_id
        dest.mkdir(exist_ok=True)
        shutil.copy2(r.labelled_log, dest / 'conn.log.labeled')
        shutil.copy2(Path(r.run_dir) / 'run.json', dest / 'run.json')
        print(f"  {r.flows} flows: {r.label_counts}")
        done += 1
    print(f"\n{done}/{len(plan)} runs saved under {out}. Retrain with: python scripts/train_dynamic.py")
    return 0


def cmd_soak(a):
    """SRS REL-3: the twin should run ≥ 4 h between failures. Logs a health check every minute."""
    log_path = Path(a.log)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    end = time.time() + a.hours * 3600
    checks = failures = 0
    restarts_before = _restarts()
    print(f"Soak test for {a.hours} h; log → {log_path}")
    with open(log_path, 'a', encoding='utf-8') as f:
        while time.time() < end:
            rows = tw.status()
            bad = [r['node'] for r in rows if r['state'] != 'running']
            checks += 1
            failures += bool(bad) or not rows
            line = (f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} "
                    f"nodes={len(rows)} down={bad or '-'}")
            f.write(line + '\n'); f.flush()
            if checks % 10 == 1:
                print(line)
            time.sleep(a.interval)
    restarts = {k: v - restarts_before.get(k, 0) for k, v in _restarts().items()}
    summary = {'hours': a.hours, 'checks': checks, 'failed_checks': failures,
               'container_restarts': restarts,
               'result': 'PASS' if failures == 0 and not any(restarts.values()) else 'FAIL'}
    (log_path.with_suffix('.json')).write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))
    return 0 if summary['result'] == 'PASS' else 1


def _restarts() -> dict:
    r = tw._run(['docker', 'ps', '-a', '--filter', 'label=com.docker.compose.project=maltwin',
                 '--format', '{{.Names}}'], timeout=30, check=False)
    out = {}
    for name in r.stdout.split():
        c = tw._run(['docker', 'inspect', '-f', '{{.RestartCount}}', name], timeout=15, check=False)
        out[name] = int(c.stdout.strip() or 0)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)
    sub.add_parser('build')
    sub.add_parser('up')
    sub.add_parser('down')
    sub.add_parser('status')
    lg = sub.add_parser('logs'); lg.add_argument('--tail', type=int, default=40)
    r = sub.add_parser('run')
    r.add_argument('sample', help='emulator name or path to an ELF file')
    r.add_argument('--duration', type=int, default=30)
    r.add_argument('--capture', choices=['auto', 'bridge', 'sandbox'], default='auto')
    r.add_argument('--converter', choices=['auto', 'zeek', 'builtin'], default=None)
    r.add_argument('--analyse', action='store_true', help='also run the dynamic model on the capture')
    c = sub.add_parser('collect')
    c.add_argument('--repeats', type=int, default=3)
    c.add_argument('--benign-extra', type=int, default=6, help='extra benign-only runs')
    c.add_argument('--duration', type=int, default=40)
    c.add_argument('--capture', choices=['auto', 'bridge', 'sandbox'], default='auto')
    c.add_argument('--converter', choices=['auto', 'zeek', 'builtin'], default=None)
    c.add_argument('--out', default=str(config.TWIN_DATA_DIR))
    s = sub.add_parser('soak')
    s.add_argument('--hours', type=float, default=4.0)
    s.add_argument('--interval', type=int, default=60)
    s.add_argument('--log', default=str(config.PROCESSED_DIR / 'twin_soak.log'))
    a = p.parse_args()
    try:
        if a.cmd == 'build':
            print(tw.build()); return 0
        if a.cmd == 'up':
            print(tw.up()); return cmd_status(a)
        if a.cmd == 'down':
            print(tw.down()); return 0
        if a.cmd == 'logs':
            print('\n'.join(tw.node_logs(a.tail))); return 0
        return {'status': cmd_status, 'run': cmd_run, 'collect': cmd_collect, 'soak': cmd_soak}[a.cmd](a)
    except tw.TwinError as e:
        print(str(e), file=sys.stderr)
        return 2


if __name__ == '__main__':
    sys.exit(main())
