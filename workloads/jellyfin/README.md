# Jellyfin playback workload

This workload measures playback from a Linux client. Use your own Jellyfin
server and keep its saved authentication file private.

```bash
cd workloads/jellyfin
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
playwright install --with-deps chromium
playwright codegen --save-storage=auth.json "https://media.example.org/web/"
chmod 600 auth.json
```

Log in through the browser, confirm the item is accessible, and close it.
Set the item URL and run an initial manual test.

```bash
export JELLYFIN_URL='https://media.example.org/web/#/details?id=YOUR_ITEM_ID'
./run_benchmark.sh baseline-linux
```

Click Play when prompted. Results are written under `results/<run-id>/`.
After checking playback, run the client directly for automatic play.

```bash
.venv/bin/python jellyfin_client_benchmark.py --url "$JELLYFIN_URL" \
  --auth auth.json --duration 180 --label baseline-linux
.venv/bin/python combine_summaries.py --results results --output all-runs.csv
```

Repeat runs with distinct labels when comparing controllers. The optional
server setup script changes firewall rules and requires `TAILSCALE_IP`.
