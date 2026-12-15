# Kernel interface

Use the pinned Google BBR source and commands in the [build guide](../BUILD.md).
The patch adds DeepCC interval statistics and socket controls for the congestion
window. The in-tree build requires `net/ipv4/tcp_deepcc.c`, included in the patch.
This kernel registers BBR v3 as `bbr` and BBR v1 as `bbr1`.

After booting the patched kernel, run these commands from the repository root.

```bash
./build.sh kernel
sudo bash kernel/ins_all.sh
sudo bash setup.sh
cat /proc/sys/net/ipv4/tcp_available_congestion_control
```

Check that `astraea` is present for learned TCP control. The optional
`mutant` module switches controllers on an individual socket. Its build uses
the exported symbols of `tcp_astraea` and the patched in-tree controllers.
If a kernel upgrade changes these symbols, rebuild both modules against the
booted kernel. For Secure Boot, follow the signing notes in the build guide.
