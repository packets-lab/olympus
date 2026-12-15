# File-transfer workload

This workload measures staggered downloads from a Linux sender to a Windows
client. Each flow records its status, bytes, goodput, time to first byte and
flow completion time. `-Duration` is a per-flow timeout. Timed-out transfers
remain in the results with a blank completion time.

## Prepare the sender

Copy `setup_file_server.sh`, `serve_file_server.sh` and
`instrumented_file_server.py` to the Linux host. The setup creates 100 MiB,
500 MiB and 1 GiB test files and can change UFW rules for port 8080. Use an
isolated test host and an address reachable from the client.

```bash
sudo env TAILSCALE_IP="$(tailscale ip -4)" ./setup_file_server.sh
sudo sysctl -w net.ipv4.tcp_congestion_control=cubic
sudo env TAILSCALE_IP="$(tailscale ip -4)" ./serve_file_server.sh
```

`FILE_PORT` and `FILE_ROOT` can override the defaults. To test a learned
controller, start its deployment service on the sender before transfers. Restart
the file server after changing controllers so new connections inherit the
intended setting. Check active sockets with `ss -tinp 'sport = :8080'`.

## Run the client

From this directory on Windows, set the Linux sender's address and launch a
batch. The `-CC` argument labels the results. Select the actual controller on
the Linux sender.

```powershell
$ServerIP = "YOUR_SERVER_IP"
curl.exe --noproxy "*" -I http://${ServerIP}:8080/file-100MiB.bin
.\run_n_transfers.ps1 -BaseUrl "http://${ServerIP}:8080/" -N 5 -Duration 100 -Stagger 20 -CC cubic
```

Use `-Files file-500MiB.bin` to choose an object. Keep the file set, flow
count, stagger and timeout fixed across comparisons. Results are stored under
`data/<cc>/n<N>-transfer-<timestamp>-<id>/` with metadata, a summary CSV and
logs. Run `Get-Help .\run_n_transfers.ps1 -Full` for the available parameters.
