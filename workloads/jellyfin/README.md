# Jellyfin client-side benchmark on Linux

## Install

```bash
cd workloads/jellyfin
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
playwright install --with-deps chromium
```

## Save a login session

Replace the example host with your server. Keep the authentication file
and run data private. The optional server setup script modifies firewall
rules and expects `TAILSCALE_IP` to be set to the server’s tailnet IPv4 address.

```bash
playwright codegen --save-storage=auth.json \
  "https://media.example.org/web/"
```

Log in, verify the item is accessible, then close the Playwright browser.

Protect the saved token:

```bash
chmod 600 auth.json

```

## First run

```bash
export JELLYFIN_URL='https://media.example.org/web/#/details?id=YOUR_ITEM_ID'
chmod +x run_benchmark.sh
./run_benchmark.sh baseline-linux
```

Click Play when prompted. Results are written to `results/<run-id>/`.

## Automatic play

After confirming the UI works, run directly without `--manual-play`:

```bash
.venv/bin/python jellyfin_client_benchmark.py \
  --url "$JELLYFIN_URL" \
  --auth auth.json \
  --duration 180 \
  --label baseline-linux
```

## Repeat ten times

```bash
for i in $(seq 1 10); do
  .venv/bin/python jellyfin_client_benchmark.py \
    --url "$JELLYFIN_URL" \
    --auth auth.json \
    --duration 180 \
    --label "baseline-linux-rep-$i"
done
```

## Combine run summaries

```bash
.venv/bin/python combine_summaries.py \
  --results results \
  --output all-runs.csv
```
