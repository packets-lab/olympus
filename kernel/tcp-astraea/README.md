# Astraea TCP module

[tcp_astraea.c](tcp_astraea.c) builds the `tcp_astraea.ko` kernel module and
registers the `astraea` congestion controller. Follow the [kernel guide](../README.md)
for the patched kernel and load order.

To build this module from the repository root, run
`make -C kernel/tcp-astraea modules`. The optional Makefile signing target
accepts `MOK_KEY` and `MOK_CRT`. The top-level builder uses `SIGN_KEY` and
`SIGN_CERT`.
