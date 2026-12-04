# Final evaluation (100%) — runbook

Everything is in PowerShell from `E:\MalTwin\MalTwin` with the venv active, unless a step says **Colab**.
Steps are in the order to run them. Times are rough.

## 0. Get the code (2 min)

```powershell
git pull https://github.com/imanfatimadocx/MalTwin.git feature/eval3-60pct --no-rebase --no-edit
pip install -r requirements.txt
pytest tests -m "not integration" -q          # expect: 383 passed
```

## 1. Digital Twin (30 min, needs Docker Desktop running)

```powershell
docker run hello-world                         # Docker works?
docker pull zeek/zeek:lts                      # real Zeek for the conn.log (~1 GB, once)
python scripts/twin.py build                   # builds the twin image + emulators (5–10 min, once)
python scripts/twin.py up                      # starts the plant; lists 9 nodes "running"
python scripts/twin.py run mt_scan --duration 30
```

The run prints a JSON summary: `flows` should be in the hundreds, `converter` should be `zeek`, and
`capture_mode` should be `bridge`. If `capture_mode` is `sandbox`, the capture still works but only
records the sample's own traffic (Docker Desktop hides the bridge on some machines) — that is fine.

Collect labelled training/evaluation runs (about 25 min, leave it running):

```powershell
python scripts/twin.py collect --repeats 3 --duration 40
```

## 2. Wider Benign class (20 min)

Install a few free IIoT/engineering tools first (Mosquitto, Node.js, Python, Wireshark, PuTTY,
Notepad++, 7-Zip, OpenPLC Editor), then:

```powershell
python scripts/extend_benign_class.py --tag iiot-windows --src "C:\Program Files" "C:\Program Files (x86)" --max 600
python scripts/extend_benign_class.py --tag linux-elf --from-twin-image --max 300
```

Zip the dataset for Colab: `Compress-Archive data\malimg malimg.zip -Force`, upload `malimg.zip` to Google Drive.

## 3. Colab (GPU) — static model and experiments (about 1.5 h)

```python
!git clone -b feature/eval3-60pct https://github.com/imanfatimadocx/MalTwin.git
%cd MalTwin
!pip -q install -r requirements.txt
from google.colab import drive; drive.mount('/content/drive')
!unzip -q /content/drive/MyDrive/malimg.zip -d data/
!python scripts/train.py --epochs 30                       # retrain with the wider Benign class
!python scripts/exp_static_baselines.py --epochs 20         # CNN vs LR/SVM/RF/k-NN/ResNet-18/MobileNetV2
!python scripts/exp_imbalance.py --epochs 20 --seeds 42 7   # none/weighted/oversample/SMOTE/augmentation
!zip -qr results_colab.zip models/best_model.pt data/processed -x "data/processed/experiments/split_cache.npz"
from google.colab import files; files.download('results_colab.zip')
```

Back on the laptop, unzip `results_colab.zip` over the project folder (it holds `models\best_model.pt`
and `data\processed\...`).

## 4. Laptop — dynamic model, pairing, thresholds (about 40 min)

```powershell
python scripts/train_dynamic.py                              # IoT-23 + twin runs (deployed model)
python scripts/train_dynamic.py --split capture              # held-out captures (evaluation only)
python scripts/exp_dynamic_baselines.py                      # RF vs DT/HistGB/LR/SVM/k-NN/MLP/NB
python scripts/evaluate_paired.py                            # same binary: static + dynamic + fused
python scripts/exp_thresholds.py --apply                     # ROC/PR thresholds → thresholds.json
python scripts/evaluate_paired.py                            # again, now with the chosen thresholds
python scripts/evaluate_benign.py --src "$env:LOCALAPPDATA\Programs" --max 300
python scripts/benchmark.py
pytest tests/ -m integration -q
python scripts/generate_rtm.py
```

## 5. Reliability soak test (REL-3) — run overnight

```powershell
python scripts/twin.py soak --hours 4
```

Ends with `"result": "PASS"` when no node failed or restarted in 4 hours.

## 6. Screenshots and push

`streamlit run modules/dashboard/app.py` → Digital Twin page: start twin, run `mt_multistage`,
screenshot the nodes, the live log, the run result and charts; then Hybrid Verdict (it says
"Paired evidence") → Compute hybrid verdict → screenshot.

```powershell
New-Item -ItemType Directory -Force results\eval4 | Out-Null
Copy-Item -Recurse -Force data\processed\* results\eval4\
Copy-Item -Recurse -Force data\twin results\eval4\twin_runs
git add results\eval4 docs screenshots
git commit -m "Final evaluation results"
git push https://github.com/imanfatimadocx/MalTwin.git feature/eval3-60pct
```

## Safety

The emulators in `twin/emulators` are harmless programs written for this project: they only
reproduce network behaviour and refuse any address outside 172.30.0.0/24. Real malware runs
only if `MALTWIN_ALLOW_LIVE_SAMPLES=1` is set — use that only with written supervisor approval.
