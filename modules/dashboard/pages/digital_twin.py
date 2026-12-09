# modules/dashboard/pages/digital_twin.py
"""
Digital Twin page — Module 1.

FR2.1  start / stop the simulated IIoT plant
FR2.2  live log of the messages exchanged between nodes
FR2.3  status of every node (PLC, HMI, sensors, broker, historian, sandbox side)
FR2.4  traffic by protocol (Modbus, MQTT, other) for the latest run
FR2.5  run a sample in an isolated sandbox container
FR2.6  capture the run and export it as a Zeek conn.log for dynamic analysis
FR2.7  prerequisite checks
FR7.4  the same binary is analysed statically and dynamically, so the Hybrid
       Verdict page receives automatically paired evidence
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

import config
from modules.dashboard import state
from modules.twin import controller as tw

KEY_RUN = 'twin_last_run'          # RunResult dict of the latest run on this page


def render():
    from modules.dashboard.theme import (COLORS, apply_theme, kpi_card, section_header,
                                         status_badge)
    apply_theme()
    st.title("Digital Twin")
    st.caption("A simulated industrial plant on an isolated Docker network. Samples run in a "
               "locked-down sandbox and their traffic is captured for dynamic analysis.")
    st.markdown("---")

    ready = _render_prerequisites(section_header, status_badge)
    if not ready:
        return

    _render_controls(section_header)
    running = _render_nodes(section_header, status_badge)
    if running:
        _render_live_log(section_header)
        _render_run(section_header, kpi_card, COLORS)
    if st.session_state.get(KEY_RUN):
        _render_run_result(st.session_state[KEY_RUN], section_header, kpi_card)
    _render_history(section_header)
    _render_architecture(section_header)


# ── FR2.7 prerequisites ───────────────────────────────────────────────────────

def _render_prerequisites(section_header, status_badge) -> bool:
    section_header("Prerequisites", "Checked live on this machine")
    ok, detail = tw.docker_status()
    st.markdown(status_badge('active' if ok else 'error', detail), unsafe_allow_html=True)
    if not ok:
        st.info("Install Docker Desktop with the WSL 2 backend, start it, then reload this page.")
        return False
    img = tw.image_exists(config.TWIN_IMAGE)
    st.markdown(status_badge('active' if img else 'inactive',
                             'Twin image built' if img else
                             'Twin image not built yet (built automatically on first start)'),
                unsafe_allow_html=True)
    zeek = tw.image_exists(config.ZEEK_IMAGE)
    st.markdown(status_badge('active' if zeek else 'inactive',
                             f'Zeek image {config.ZEEK_IMAGE} available' if zeek else
                             f'Zeek image not pulled — the built-in converter will be used '
                             f'(docker pull {config.ZEEK_IMAGE})'),
                unsafe_allow_html=True)
    dyn = config.DYNAMIC_MODEL_PATH.exists()
    st.markdown(status_badge('active' if dyn else 'inactive',
                             'Dynamic model trained' if dyn else
                             'Dynamic model not trained (scripts/train_dynamic.py)'),
                unsafe_allow_html=True)
    st.markdown(status_badge('active' if not config.TWIN_ALLOW_LIVE_SAMPLES else 'inactive',
                             'Live samples disabled: only the built-in emulators run' if not
                             config.TWIN_ALLOW_LIVE_SAMPLES else
                             'Live samples ENABLED (MALTWIN_ALLOW_LIVE_SAMPLES=1)'),
                unsafe_allow_html=True)
    return True


# ── FR2.1 start / stop ────────────────────────────────────────────────────────

def _render_controls(section_header):
    section_header("Control", "Start or stop the simulated plant")
    c1, c2, c3 = st.columns([1, 1, 3])
    if c1.button("Start twin", type="primary", key="twin_start"):
        with st.spinner("Starting the plant (the first start builds the image, a few minutes)…"):
            try:
                st.success(tw.up())
            except tw.TwinError as e:
                st.error(str(e))
    if c2.button("Stop twin", key="twin_stop"):
        with st.spinner("Stopping…"):
            try:
                st.success(tw.down())
            except tw.TwinError as e:
                st.error(str(e))


# ── FR2.3 node status ─────────────────────────────────────────────────────────

def _render_nodes(section_header, status_badge) -> bool:
    section_header("Nodes", "Every container of the plant")
    try:
        rows = tw.status()
    except tw.TwinError as e:
        st.error(str(e))
        return False
    if not rows:
        st.info("The twin is not running. Click **Start twin**.")
        return False
    cols = st.columns(3)
    for i, r in enumerate(rows):
        badge = 'active' if r['state'] == 'running' else 'error'
        cols[i % 3].markdown(
            f"**{r['node']}** · {r['role']}<br>{status_badge(badge, r['state'])}"
            f"<span style='opacity:.6;font-size:12px'> &nbsp;{r['ip']}</span>",
            unsafe_allow_html=True)
    return all(r['state'] == 'running' for r in rows)


# ── FR2.2 live log ────────────────────────────────────────────────────────────

def _render_live_log(section_header):
    section_header("Live traffic log", "Messages exchanged between the nodes, refreshed every 5 s")

    @st.fragment(run_every=5)
    def _log():
        try:
            lines = tw.node_logs(tail=25)
        except tw.TwinError as e:
            st.error(str(e))
            return
        st.code('\n'.join(lines) or '(no messages yet)', language=None)

    _log()


# ── FR2.5 / FR2.6 run a sample ────────────────────────────────────────────────

def _render_run(section_header, kpi_card, COLORS):
    section_header("Run a sample", "Executed in the sandbox; its traffic is captured as a Zeek conn.log")
    options = {f"{k} — {v['description']}": k for k, v in tw.EMULATORS.items()}
    uploaded = st.session_state.get('last_upload_bytes')
    meta = st.session_state.get(state.KEY_FILE_META) or {}
    if uploaded and meta.get('format') == 'ELF':
        label = f"Uploaded file: {meta.get('name')} (live sample)"
        options[label] = '__uploaded__'
    choice = st.selectbox("Sample", list(options), key="twin_sample")
    c1, c2 = st.columns(2)
    duration = c1.slider("Run time (s)", 10, 120, 30, step=5, key="twin_duration")
    mode = c2.selectbox("Capture", ['auto', 'bridge', 'sandbox'], key="twin_capture",
                        help="bridge: all plant traffic; sandbox: only the sample's traffic")
    _render_run_steps(COLORS)
    st.caption("The sandbox has no route outside the twin network, a read-only filesystem, no "
               "capabilities and memory/CPU/process limits, and is deleted after the run.")
    if not st.button("Run in twin", type="primary", key="twin_run"):
        return
    sample = options[choice]
    path = None
    if sample == '__uploaded__':
        if not config.TWIN_ALLOW_LIVE_SAMPLES:
            st.error("Error: live samples are disabled. Cause: MALTWIN_ALLOW_LIVE_SAMPLES is not "
                     "set. Action: Use a built-in emulator, or enable live samples only with your "
                     "supervisor's approval.")
            return
        path = config.TWIN_RUNS_DIR / '_incoming' / meta.get('sha256', 'sample')
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(uploaded)
        sample = str(path)
    with st.status(f"Running {Path(sample).name} for {duration} s…", expanded=True) as box:
        try:
            run = tw.run_sample(sample, duration=duration, capture_mode=mode,
                                progress=lambda m: box.write(m))
        except tw.TwinError as e:
            box.update(label="Run failed", state="error")
            st.error(str(e))
            return
        finally:
            if path is not None:
                path.unlink(missing_ok=True)
        box.write("Analysing: dynamic model on the capture, static model on the same binary")
        st.session_state[KEY_RUN] = run.to_dict()
        _pair_evidence(run, uploaded if sample == str(path) else None)
        box.update(label=f"Run finished: {run.flows} connections captured", state="complete")


_RUN_STEPS = [
    ("1  Capture", "tcpdump starts recording every packet on the plant network"),
    ("2  Run", "the sample runs in the sandbox (172.30.0.100) for the chosen time"),
    ("3  Clean up", "the sandbox is deleted and the recording stops: traffic.pcap"),
    ("4  Convert", "Zeek turns the packets into one row per connection: conn.log"),
    ("5  Analyse", "random forest on the connections; CNN on the same binary; fusion"),
]


def _render_run_steps(COLORS) -> None:
    """A five-step strip that shows what one run does, in order."""
    cells = "".join(
        f'<div style="flex:1;background:{COLORS["bg_secondary"]};border:1px solid {COLORS["border"]};'
        f'border-radius:8px;padding:10px 12px;">'
        f'<div style="font-size:12px;font-weight:600;color:{COLORS["accent"]};margin-bottom:4px;">{t}</div>'
        f'<div style="font-size:12px;color:{COLORS["text_secondary"]};line-height:1.4;">{d}</div></div>'
        for t, d in _RUN_STEPS)
    st.markdown(f'<div style="display:flex;gap:8px;margin:6px 0 10px;">{cells}</div>',
                unsafe_allow_html=True)


def _pair_evidence(run: tw.RunResult, sample_bytes) -> None:
    """Send the run to Dynamic Analysis and the same binary to Malware Detection (FR7.4)."""
    from modules.dynamic import parse_conn_log
    from modules.dynamic.detector import load_behaviour_mitre
    from modules.dashboard.pages.dynamic import _load_detector
    flows = parse_conn_log(run.conn_log)
    det = _load_detector()
    if det is not None and len(flows):
        report = det.analyse_capture(flows, mitre_db=load_behaviour_mitre(config.MITRE_BEHAVIOUR_JSON_PATH))
        st.session_state[state.KEY_DYNAMIC_REPORT] = report.to_dict()
        st.session_state[state.KEY_DYNAMIC_SOURCE] = {
            'name': f'Digital Twin run {run.run_id}', 'synthetic': False,
            'paired_sha256': run.sha256, 'twin_run': run.run_id}
        st.session_state['_dynamic_flows'] = flows
        st.session_state['_dynamic_pred'] = det.predict_proba_df(flows)
        st.session_state[state.KEY_FUSION_RESULT] = None

    if sample_bytes is None:
        p = config.TWIN_SAMPLES_DIR / run.sample
        sample_bytes = p.read_bytes() if p.exists() else None
    if not sample_bytes:
        return
    from modules.binary_to_image.converter import BinaryConverter
    from modules.binary_to_image.utils import get_file_metadata
    st.session_state[state.KEY_IMG_ARRAY] = BinaryConverter(img_size=config.IMG_SIZE).convert(sample_bytes)
    st.session_state[state.KEY_FILE_META] = get_file_metadata(sample_bytes, run.sample, 'ELF')
    st.session_state[state.KEY_DETECTION] = None
    st.session_state[state.KEY_HEATMAP] = None
    model = st.session_state.get(state.KEY_MODEL)
    if model is not None and st.session_state.get(state.KEY_CLASS_NAMES):
        from modules.detection.inference import predict_single
        st.session_state[state.KEY_DETECTION] = predict_single(
            model, st.session_state[state.KEY_IMG_ARRAY],
            st.session_state[state.KEY_CLASS_NAMES], config.DEVICE)


def _render_run_result(run: dict, section_header, kpi_card):
    section_header("Latest run", f"{run['sample']} · {run['started']} · capture: {run['capture_mode']}, "
                                 f"converter: {run['converter']}")
    rep = st.session_state.get(state.KEY_DYNAMIC_REPORT) or {}
    src = st.session_state.get(state.KEY_DYNAMIC_SOURCE) or {}
    det = st.session_state.get(state.KEY_DETECTION)
    cols = st.columns(4)
    cols[0].markdown(kpi_card('Connections', f"{run['flows']:,}", f"{run['sandbox_flows']:,} from the sample"),
                     unsafe_allow_html=True)
    if src.get('twin_run') == run['run_id'] and rep:
        cols[1].markdown(kpi_card('Dynamic verdict', rep['verdict'],
                                  f"capture score {rep['capture_score']:.2f}"), unsafe_allow_html=True)
        cols[2].markdown(kpi_card('Behaviour', rep['dominant_behaviour'] or 'none',
                                  f"{rep['n_malicious_flows']} flows flagged"), unsafe_allow_html=True)
    if det:
        cols[3].markdown(kpi_card('Static (same binary)', det['predicted_family'],
                                  f"confidence {det['confidence']:.1%}"), unsafe_allow_html=True)
    if det and rep:
        st.success("Static and dynamic evidence come from the same binary (SHA-256 "
                    f"{run['sha256'][:16]}…). Open **Hybrid Verdict** to fuse them.")

    # FR2.4 protocol chart
    from modules.dynamic import parse_conn_log
    import plotly.express as px
    from modules.dashboard.theme import apply_chart_theme
    try:
        flows = parse_conn_log(run['labelled_log'])
    except (OSError, ValueError):
        return
    mix = tw.protocol_mix(flows)
    c1, c2 = st.columns(2)
    fig = px.bar(mix, x='protocol', y='connections', text='connections')
    apply_chart_theme(fig, 'Connections by protocol')
    c1.plotly_chart(fig, use_container_width=True)
    lab = pd.DataFrame([{'label': k, 'connections': v} for k, v in run['label_counts'].items()])
    fig2 = px.bar(lab, x='connections', y='label', orientation='h', text='connections')
    apply_chart_theme(fig2, 'Ground-truth labels of this run')
    c2.plotly_chart(fig2, use_container_width=True)
    with st.expander("Captured connections (conn.log)"):
        show = ['ts', 'id.orig_h', 'id.resp_h', 'id.resp_p', 'proto', 'service', 'duration',
                'orig_bytes', 'resp_bytes', 'conn_state', 'history', 'detailed-label']
        st.dataframe(flows[[c for c in show if c in flows.columns]].head(500),
                     hide_index=True, use_container_width=True)
        st.download_button("Download conn.log", Path(run['conn_log']).read_bytes(),
                           file_name=f"{run['run_id']}.conn.log", key="twin_dl")
    st.caption(f"Saved in `{run['run_dir']}`: traffic.pcap (raw packets), conn.log (one row per "
               "connection), conn.log.labeled (with ground-truth labels, used for training) and "
               "run.json (sample, SHA-256, timing, label counts).")
    if run.get('sandbox_output'):
        with st.expander("Sample output (sandbox stdout)"):
            st.code('\n'.join(run['sandbox_output']), language=None)


def _render_history(section_header):
    runs = tw.list_runs()
    if not runs:
        return
    section_header("Previous runs")
    st.dataframe(pd.DataFrame([{
        'run': r['run_id'], 'sample': r['sample'], 'connections': r['flows'],
        'from sample': r['sandbox_flows'], 'converter': r['converter'],
        'capture': r['capture_mode']} for r in runs[:20]]),
        hide_index=True, use_container_width=True)


def _render_architecture(section_header):
    with st.expander("Architecture"):
        st.graphviz_chart("""
        digraph G {
          rankdir=LR; bgcolor="transparent";
          node [shape=box, style="rounded,filled", fillcolor="#161B22", color="#30363D",
                fontcolor="#E6EDF3", fontname="Helvetica", fontsize=11];
          edge [color="#8B949E", fontcolor="#8B949E", fontsize=9, fontname="Helvetica"];
          subgraph cluster_twin {
            label="maltwin_iiot — 172.30.0.0/24, internal (no route out)"; fontcolor="#E8A020";
            color="#E8A020"; style="dashed"; fontname="Helvetica";
            hmi [label="HMI .30"]; plc [label="PLC .20\\nModbus :502"];
            s [label="Sensors .41-.43"]; broker [label="MQTT broker .10\\n:1883"];
            hist [label="Historian .50\\nHTTP :8080"]; dev [label="Field devices\\n.140, .150-.179"];
            c2 [label="C2 stub .66\\n:6667, :80"];
            sandbox [label="Sandbox .100\\n(sample runs here)", fillcolor="#3a1d1d"];
            hmi -> plc [label="Modbus"]; hmi -> broker; s -> broker [label="MQTT"];
            broker -> hist; hmi -> hist [label="HTTP"];
            sandbox -> plc [style=dashed]; sandbox -> dev [style=dashed]; sandbox -> c2 [style=dashed];
          }
          cap [label="Packet capture\\n(bridge mt-br0)"]; zeek [label="Zeek → conn.log"];
          dyn [label="M9 Dynamic", fillcolor="#1d2a3a"]; cnn [label="M5 CNN (same binary)", fillcolor="#1d2a3a"];
          fus [label="M10 Hybrid", fillcolor="#1d2a3a"];
          cap -> zeek -> dyn -> fus; cnn -> fus; sandbox -> cnn [style=dotted, label="binary"];
        }
        """)
