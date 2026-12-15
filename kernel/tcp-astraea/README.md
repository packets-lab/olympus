# Astraea TCP module

This tree builds `tcp_astraea.ko` from [tcp_astraea.c](tcp_astraea.c).
It registers the `astraea` controller and uses the `cong_avoid` callback.
See [kernel setup](../README.md) for the required kernel source, build order
and loading instructions.

To compile only this module from the project root, run
`make -C kernel/tcp-astraea modules`. The optional Makefile signing target
accepts `MOK_KEY` and `MOK_CRT`. The top-level build accepts `SIGN_KEY` and
`SIGN_CERT`.
