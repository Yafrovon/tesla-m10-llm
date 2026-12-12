#!/bin/bash
# nvo-run.sh CMD ARGS...   run a command so that the unmodified NVIDIA userspace (nvidia-smi, libcuda, ...) talks to the
# side-by-side OPEN modules (nvidiao, major 196: the RTX 5070) instead of the proprietary ones (nvidia, major 195: the M10s).
# It does that inside a private mount namespace: the standard device paths and /proc/driver/nvidia are bind-mounted from
# the renamed module's nodes. Nothing outside the namespace changes. Needs root for the namespace; the command runs as $SUDO_USER.
set -e
# The caller's whole environment is carried across sudo in a file (sudo drops LD_* and most other variables).
if [ "$(id -u)" != 0 ]; then E=$(mktemp /tmp/nvo-env.XXXXXX); export -p > "$E"; exec sudo -n NVO_ENV="$E" "$0" "$@"; fi
U=${SUDO_USER:-homeai}
exec unshare -m --propagation private /bin/bash -c '
set -e
U="$1"; shift
D=/run/nvo-dev
mkdir -p $D && mount -t tmpfs -o mode=755 tmpfs $D
maj=$(awk "\$2==\"nvidiao\"{print \$1; exit}" /proc/devices)
uvm=$(awk "\$2==\"nvidiao-uvm\"{print \$1; exit}" /proc/devices)
[ -n "$maj" ] || { echo "nvidiao is not loaded" >&2; exit 1; }
mknod -m 666 $D/nvidiactl c $maj 255
mknod -m 666 $D/nvidia0 c $maj 0
mknod -m 666 $D/null c 1 3
mount --bind $D/nvidiactl /dev/nvidiactl
mount --bind $D/nvidia0 /dev/nvidia0
for n in 1 2 3 4 5 6 7; do [ -e /dev/nvidia$n ] && mount --bind $D/null /dev/nvidia$n; done
if [ -n "$uvm" ]; then
  mknod -m 666 $D/nvidia-uvm c $uvm 0; mknod -m 666 $D/nvidia-uvm-tools c $uvm 1
  mount --bind $D/nvidia-uvm /dev/nvidia-uvm; mount --bind $D/nvidia-uvm-tools /dev/nvidia-uvm-tools
fi
caps=$(awk "\$2==\"nvidiao-caps\"{print \$1; exit}" /proc/devices)
if [ -n "$caps" ] && [ -d /dev/nvidia-caps ]; then
  mount -t tmpfs -o mode=755 tmpfs /dev/nvidia-caps
  mknod -m 400 /dev/nvidia-caps/nvidia-cap1 c $caps 1; mknod -m 444 /dev/nvidia-caps/nvidia-cap2 c $caps 2
fi
# the libraries look up device majors by name in /proc/devices: show them the open modules under the standard names
grep -vE " nvidia(ctl|-modeset|-uvm|-caps|-caps-imex-channels|-nvlink|-nvswitch)?\$" /proc/devices | sed -E "s/ nvidiao/ nvidia/" > $D/devices
mount --bind $D/devices /proc/devices
mount --bind /proc/driver/nvidiao /proc/driver/nvidia
[ -d /proc/driver/nvidiao-uvm ] && [ -d /proc/driver/nvidia-uvm ] && mount --bind /proc/driver/nvidiao-uvm /proc/driver/nvidia-uvm
if [ -n "$NVO_ENV" ] && [ -f "$NVO_ENV" ]; then . "$NVO_ENV" 2>/dev/null || true; rm -f "$NVO_ENV"; fi
export HOME=$(getent passwd "$U" | cut -d: -f6) USER="$U" LOGNAME="$U"
SHIM="$1"; shift
[ -f "$SHIM" ] && export LD_PRELOAD="$SHIM${LD_PRELOAD:+:$LD_PRELOAD}"
exec setpriv --reuid "$U" --regid "$U" --init-groups "$@"
' nvo "$U" "$(dirname "$(readlink -f "$0")")/libnvo_shim.so" "$@"
