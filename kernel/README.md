# Kernel interface

Live TCP control uses the pinned Google BBR kernel and DeepCC patch described
in the [build guide](../BUILD.md). The patch provides interval statistics and
congestion-window socket controls. It includes `net/ipv4/tcp_deepcc.c`.
The pinned kernel registers BBRv3 as `bbr` and BBRv1 as `bbr1`.

After booting the patched kernel, build and load the modules from the repository root.

```bash
./build.sh kernel
sudo bash kernel/ins_all.sh
sudo bash setup.sh
cat /proc/sys/net/ipv4/tcp_available_congestion_control
```

Check for `astraea` before running learned TCP control. The optional `mutant`
module switches a socket between controllers. It depends on exported Astraea
and kernel symbols, so rebuild both modules after a kernel change. The build
guide also covers Secure Boot signing.
