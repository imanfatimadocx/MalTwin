# Builds the behaviour emulators as static Linux ELF binaries.
CC ?= gcc
CFLAGS ?= -O2 -Wall -static
BINS = mt_scan mt_beacon mt_download mt_modbus_attack mt_multistage mt_benign_poller
OUT ?= ../samples/bin

all: $(addprefix $(OUT)/,$(BINS))

$(OUT)/%: %.c mt_common.h
	@mkdir -p $(OUT)
	$(CC) $(CFLAGS) -o $@ $<

clean:
	rm -f $(addprefix $(OUT)/,$(BINS))
