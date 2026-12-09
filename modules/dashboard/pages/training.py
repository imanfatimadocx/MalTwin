# modules/dashboard/pages/training.py
"""
Dashboard-triggered model training page.

SRS ref: BO-7 — interactive Streamlit dashboard enabling training.
         UC-05 — Train Detection Model use case.

Layout:
    Left col (1/3):  Hyperparameter configuration widgets
    Right col (2/3): Training log, progress indicators, status

Training runs scripts/train.py as a subprocess. This page never imports
PyTorch directly — all ML work happens in the subprocess.
"""
import re
import time
from dataclasses import asdict
from datetime import datetime, timezone

import streamlit as st

import config
from modules.dashboard import state
from modules.training_manager import TrainingJob, TrainingJobState


# ── Constants ─────────────────────────────────────────────────────────────────

_POLL_INTERVAL_S = 2      # seconds between auto-reruns while training
_MAX_LOG_LINES   = 300    # cap displayed log lines to avoid massive DOM
_BATCH_SIZE_OPTIONS = [8, 16, 32, 64, 128]
_BALANCE_OPTIONS = {
    'SMOTE (recommended)':             ('smote', 'oversample_minority'),
    'Oversampling: 1/count':           ('oversample', 'oversample_minority'),
    'Oversampling: 1/sqrt(count)':     ('oversample', 'sqrt_inverse'),
    'No balancing':                    ('oversample', 'uniform'),
}
_INITIAL_PROGRESS = 0.05


def render():
    from modules.dashboard.theme import apply_theme, COLORS, section_header, mono, status_badge, confidence_bar_html, kpi_card
    apply_theme()
    st.title("Model Training")
    st.markdown(
        "Configure and launch a training run directly from the dashboard. "
        "Training runs `scripts/train.py` as a background process — you can "
        "navigate away and return to check progress."
    )

    # Dataset guard
    if not config.DATA_DIR.exists() or not any(config.DATA_DIR.iterdir()):
        st.error(
            "Error: Malimg dataset not found. "
            f"Cause: {config.DATA_DIR} is empty or does not exist. "
            "Action: Download the Malimg dataset and extract it before training."
        )
        return

    st.markdown("---")

    col_config, col_log = st.columns([1, 1.6], gap="large")

    with col_config:
        _render_config_panel()

    with col_log:
        _render_log_panel()

    # Auto-rerun while training is active
    if state.is_training_running():
        time.sleep(_POLL_INTERVAL_S)
        st.rerun()


def _render_config_panel() -> None:
    """Hyperparameter widgets + Start/Stop controls."""
    from modules.dashboard.theme import section_header
    section_header("Configuration", "Settings passed to scripts/train.py")

    is_running = state.is_training_running()

    # Disable all widgets while training is running
    with st.form("training_config_form"):
        epochs = st.number_input(
            "Epochs",
            min_value=1,
            max_value=200,
            value=config.EPOCHS,
            step=1,
            disabled=is_running,
            help="Number of full passes over the training dataset.",
        )
        lr = st.number_input(
            "Learning Rate",
            min_value=1e-6,
            max_value=1e-1,
            value=float(config.LR),
            format="%.6f",
            disabled=is_running,
            help="Adam optimiser learning rate.",
        )
        batch_size = st.selectbox(
            "Batch Size",
            options=_BATCH_SIZE_OPTIONS,
            index=_BATCH_SIZE_OPTIONS.index(
                config.BATCH_SIZE if config.BATCH_SIZE in _BATCH_SIZE_OPTIONS else 32
            ),
            disabled=is_running,
            help="Number of images per training batch.",
        )
        workers = st.slider(
            "DataLoader Workers",
            min_value=0,
            max_value=8,
            value=min(config.NUM_WORKERS, 4),
            disabled=is_running,
            help="Set to 0 if you encounter DataLoader errors on Windows.",
        )
        balance_label = st.selectbox(
            "Class balancing",
            options=list(_BALANCE_OPTIONS),
            index=0,
            disabled=is_running,
            help=(
                "SMOTE adds new images blended from neighbours of the same family; it won the "
                "comparison of seven strategies and is used by the deployed model. "
                "Oversampling repeats existing images."
            ),
        )
        balance, oversample = _BALANCE_OPTIONS[balance_label]
        seed = st.number_input(
            "Random Seed",
            min_value=0,
            max_value=9999,
            value=config.RANDOM_SEED,
            disabled=is_running,
        )
        augment = st.checkbox(
            "Enable augmentation",
            value=config.AUGMENT_TRAIN,
            disabled=is_running,
            help="Random rotation, flips and brightness. Off by default: on byte images it "
                 "reorders bytes and lowered test accuracy from 98.7% to 94.2%.",
        )

        col_start, col_stop = st.columns(2)
        with col_start:
            start_clicked = st.form_submit_button(
                "Start training",
                type="primary",
                disabled=is_running,
                use_container_width=True,
            )
        with col_stop:
            stop_clicked = st.form_submit_button(
                "Stop",
                type="secondary",
                disabled=not is_running,
                use_container_width=True,
            )

    # Handle Start
    if start_clicked and not is_running:
        _start_training({
            'epochs':     int(epochs),
            'lr':         float(lr),
            'batch_size': int(batch_size),
            'workers':    int(workers),
            'oversample': oversample,
            'balance':    balance,
            'seed':       int(seed),
            'augment': augment,
        })
        st.rerun()

    # Handle Stop
    if stop_clicked and is_running:
        job = st.session_state.get(state.KEY_TRAINING_JOB)
        if job:
            job.stop()
            _update_training_snapshot(job)
        st.warning("Training stopped by user.")
        st.rerun()

    # Config summary (shown while running)
    if is_running:
        training_state = state.get_training_state()
        if training_state and training_state.args_used:
            st.markdown("**Running with:**")
            for k, v in training_state.args_used.items():
                st.caption(f"`{k}`: {v}")


def _render_log_panel() -> None:
    """Training status, progress indicators, and live log."""
    from modules.dashboard.theme import section_header
    section_header("Training log", "Live output of the training process")

    job: TrainingJob | None = st.session_state.get(state.KEY_TRAINING_JOB)

    if job is None:
        st.info("No training job started yet. Configure parameters and click **Start training**.")
        return

    training_state: TrainingJobState = job.state

    # Poll for new output
    job.poll()
    _update_training_snapshot(job)

    # ── Status banner ─────────────────────────────────────────────────────────
    if training_state.status == 'running':
        st.success(
            "Training in progress — started "
            f"{_format_timestamp(training_state.start_time)} UTC"
        )

        # Elapsed time
        try:
            started = datetime.fromisoformat(training_state.start_time)
            if started.tzinfo is None:
                started = started.replace(tzinfo=timezone.utc)
            elapsed = datetime.now(timezone.utc) - started
            mins, secs = divmod(int(elapsed.total_seconds()), 60)
            st.caption(f"Elapsed: {mins}m {secs}s")
        except (ValueError, TypeError):
            pass

        st.progress(
            _estimate_progress(
                training_state.log_lines,
                training_state.args_used.get('epochs', config.EPOCHS),
            ),
            text="Training in progress…",
        )

    elif training_state.status == 'completed':
        st.success(
            "Training completed successfully "
            f"(exit code 0) — finished {_format_timestamp(training_state.end_time)} UTC"
        )
        # Reload model into session state automatically
        _reload_model_after_training()

    elif training_state.status == 'failed':
        st.error(
            "Error: Training failed. "
            f"Cause: The training process exited with code {training_state.return_code}. "
            "Action: Review the log below and verify dataset paths and dependencies."
        )

    elif training_state.status == 'stopped':
        st.warning(
            f"Training stopped by user — {_format_timestamp(training_state.end_time)} UTC"
        )

    # ── Metrics extraction (parse log for best val_acc) ───────────────────────
    best_val_acc = _parse_best_val_acc(training_state.log_lines)
    if best_val_acc is not None:
        st.metric("Best Val Accuracy", f"{best_val_acc * 100:.2f}%")

    # ── Live log ──────────────────────────────────────────────────────────────
    st.markdown("**Output:**")
    log_text = '\n'.join(training_state.log_lines[-_MAX_LOG_LINES:])
    st.code(log_text or "(no output yet)")

    # ── Output files ──────────────────────────────────────────────────────────
    if training_state.status == 'completed':
        st.markdown("**Generated files:**")
        for path, label in [
            (config.BEST_MODEL_PATH,    "Best model weights"),
            (config.CLASS_NAMES_PATH,   "Class names JSON"),
            (config.PROCESSED_DIR / 'eval_metrics.json',  "Eval metrics JSON"),
            (config.PROCESSED_DIR / 'confusion_matrix.png', "Confusion matrix PNG"),
        ]:
            if path.exists():
                size_kb = path.stat().st_size / 1024
                st.caption(f"{label}: `{path}` ({size_kb:.1f} KB)")
            else:
                st.caption(f"{label}: not found at `{path}`")


def _start_training(args: dict) -> None:
    """Create a new TrainingJob, store it in session_state, and start it."""
    try:
        job = TrainingJob()
        job.start(args)
        st.session_state[state.KEY_TRAINING_JOB] = job
        _update_training_snapshot(job)
    except FileNotFoundError as e:
        st.error(
            "Error: Training script not found. "
            f"Cause: {e}. "
            "Action: Ensure scripts/train.py exists and run the dashboard "
            "from the repo root directory."
        )
    except RuntimeError as e:
        st.error(
            "Error: Training failed to start. "
            f"Cause: {e}. "
            "Action: Check your training configuration and system resources, then retry."
        )
    except Exception as e:
        st.error(
            "Error: Failed to start training. "
            f"Cause: {e}. "
            "Action: Verify hyperparameters, dependencies, and file permissions, then try again."
        )


def _reload_model_after_training() -> None:
    """
    After successful training, reload class names and model into session_state.
    Mirrors what load_global_resources() in app.py does at startup.
    Only reloads if the model file exists and session state is stale.
    """
    if not config.BEST_MODEL_PATH.exists():
        return
    job = st.session_state.get(state.KEY_TRAINING_JOB)
    if job and job.state.model_reloaded:
        return
    try:
        from modules.dataset.preprocessor import load_class_names
        from modules.detection.inference import load_model
        class_names = load_class_names(config.CLASS_NAMES_PATH)
        model = load_model(
            config.BEST_MODEL_PATH,
            len(class_names),
            config.DEVICE,
        )
        st.session_state[state.KEY_CLASS_NAMES]  = class_names
        st.session_state[state.KEY_MODEL]         = model
        st.session_state[state.KEY_MODEL_LOADED]  = True
        st.session_state[state.KEY_DEVICE_INFO]   = str(config.DEVICE)
        _mark_model_reloaded()
        st.success("Model loaded into the dashboard automatically.")
    except Exception as e:
        st.warning(
            f"Training completed but model auto-load failed: {e}. "
            "You may need to restart the dashboard or manually reload from the Home page."
        )


def _estimate_progress(log_lines: list[str], total_epochs: int) -> float:
    """
    Parse log lines for 'Epoch NNN/TTT' pattern to estimate progress.
    Returns float [0.0, 1.0]. Returns 0.05 if no epoch lines found yet
    (shows a small non-zero bar so the user knows something is happening).
    """
    if total_epochs <= 0:
        return 0.0
    last_epoch = 0
    for line in reversed(log_lines):
        if 'Epoch' in line and '/' in line:
            try:
                # e.g. "Epoch 003/030 | Train Loss: ..."
                part = line.split('Epoch')[1].strip().split()[0]
                curr = int(part.split('/')[0])
                last_epoch = curr
                break
            except (IndexError, ValueError):
                continue
    if last_epoch == 0:
        return _INITIAL_PROGRESS
    return min(last_epoch / total_epochs, 1.0)


def _parse_best_val_acc(log_lines: list[str]) -> float | None:
    """
    Scan log lines for '★ New best model saved (val_acc=X.XXXX)' pattern.
    Returns the highest val_acc seen, or None if not found.
    """
    best = None
    for line in log_lines:
        match = re.search(r"val_acc=([\d.]+)", line)
        if not match:
            continue
        try:
            val = float(match.group(1))
            if best is None or val > best:
                best = val
        except ValueError:
            continue
    return best


def _format_timestamp(iso_timestamp: str) -> str:
    """Format ISO timestamps for display."""
    try:
        parsed = datetime.fromisoformat(iso_timestamp)
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=timezone.utc)
        return parsed.strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return iso_timestamp


def _update_training_snapshot(job: TrainingJob) -> None:
    st.session_state[state.KEY_TRAINING_STATE] = asdict(job.state)


def _mark_model_reloaded() -> None:
    job = st.session_state.get(state.KEY_TRAINING_JOB)
    if job:
        job.state.model_reloaded = True
        st.session_state[state.KEY_TRAINING_STATE] = asdict(job.state)
