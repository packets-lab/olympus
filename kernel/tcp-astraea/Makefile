# Out-of-tree kernel module build for tcp_astraea.c
obj-m += tcp_astraea.o

KDIR ?= /lib/modules/$(shell uname -r)/build
PWD  := $(shell pwd)

MODULE := tcp_astraea

# Module signing (Secure Boot / MOK). Override any of these from the command
# line; ../../build.sh signs with SIGN_KEY / SIGN_CERT instead and skips
# signing entirely when no key is enrolled on the host.
KEYDIR   ?= $(HOME)/.config/olympus
MOK_KEY  ?= $(KEYDIR)/MOK.key
MOK_CRT  ?= $(KEYDIR)/MOK.crt
HASHALG  ?= sha256
SIGNFILE ?= $(KDIR)/scripts/sign-file

.PHONY: all modules clean sign load unload reload show

all:
	$(MAKE) -C $(KDIR) M=$(PWD) modules

# Build-only alias. Every kernel module in this repo answers to `make modules`
# so ../../build.sh can drive them uniformly; unlike mutant's `all`, this one
# never tries to sign.
modules: all

clean:
	$(MAKE) -C $(KDIR) M=$(PWD) clean

sign: all
	$(SIGNFILE) $(HASHALG) $(MOK_KEY) $(MOK_CRT) $(MODULE).ko

load: sign
	sudo insmod $(MODULE).ko

unload:
	-sudo rmmod $(MODULE)

reload: clean unload load

show:
	sysctl net.ipv4.tcp_congestion_control
	sysctl net.ipv4.tcp_available_congestion_control
