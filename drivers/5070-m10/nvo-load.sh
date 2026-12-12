#!/bin/bash
# nvo-load.sh [PCI_ADDRESS]   load the side-by-side open NVIDIA modules and give them the RTX 5070 (default 0000:01:00.0).
# The proprietary modules stay loaded and keep the Tesla M10s. Not persistent: run again after every boot.
# Undo: sudo rmmod nvidiao_uvm nvidiao; echo > /sys/bus/pci/devices/<addr>/driver_override
set -e
DEV=${1:-0000:01:00.0}
KO=$(dirname "$(readlink -f "$0")")/build/kernel-open
if [ "$(id -u)" != 0 ]; then exec sudo -n "$0" "$@"; fi
if [ -e /sys/bus/pci/devices/$DEV/driver ] && [ "$(basename "$(readlink /sys/bus/pci/devices/$DEV/driver)")" != nvidiao ]; then
  echo $DEV > /sys/bus/pci/devices/$DEV/driver/unbind
fi
echo nvidiao > /sys/bus/pci/devices/$DEV/driver_override
lsmod | grep -q "^nvidiao " || insmod $KO/nvidiao.ko
lsmod | grep -q "^nvidiao_uvm " || insmod $KO/nvidiao-uvm.ko
[ -e /sys/bus/pci/devices/$DEV/driver ] || echo $DEV > /sys/bus/pci/drivers/nvidiao/bind
echo "$DEV -> $(basename "$(readlink /sys/bus/pci/devices/$DEV/driver)")"
grep nvidiao /proc/devices
