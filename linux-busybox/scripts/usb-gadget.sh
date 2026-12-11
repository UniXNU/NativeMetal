#!/bin/sh
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Configure USB Gadget via configfs (Contract 5 + schema/rpc_protocol.schema):
#   Primary: CDC-ECM / CDC-NCM, fallback: RNDIS
#   Rescue:  CDC-ACM serial (/dev/ttyGS0) in same composite configuration
# Args: <preferred_mode: ecm|ncm|rndis> <cidr_ip: 10.42.74.2/24> <mtu: 1500>

PREF_MODE="${1:-ecm}"
IP_CIDR="${2:-10.42.74.2/24}"
MTU="${3:-1500}"

G="/sys/kernel/config/usb_gadget/sheng_lab"
LOG="/run/usb-gadget.log"
: > "$LOG"

glog() { echo "[usb-gadget] $*" >> "$LOG"; echo "[usb-gadget] $*"; }

# Force peripheral role if a usb_role_switch exists (defense-in-depth with DTB patch)
for role_file in /sys/class/usb_role/*/role; do
    [ -e "$role_file" ] || continue
    glog "Forcing usb_role $role_file -> device"
    echo device > "$role_file" 2>>"$LOG" || true
done

# Wait up to 5s for UDC to appear
UDC=""
i=0
while [ "$i" -lt 50 ]; do
    for u in /sys/class/udc/*; do
        [ -e "$u" ] || continue
        UDC="$(basename "$u")"
        break
    done
    [ -n "$UDC" ] && break
    sleep 0.1
    i=$((i + 1))
done

if [ -z "$UDC" ]; then
    glog "ERROR: No UDC found under /sys/class/udc"
    exit 1
fi
glog "Found UDC: $UDC"

teardown_gadget() {
    [ -d "$G" ] || return 0
    echo "" > "$G/UDC" 2>/dev/null || true
    rm -f "$G/configs/c.1/"*.usb0 2>/dev/null || true
    rmdir "$G/configs/c.1/strings/0x409" 2>/dev/null || true
    rmdir "$G/configs/c.1" 2>/dev/null || true
    rmdir "$G/functions/"* 2>/dev/null || true
    rmdir "$G/strings/0x409" 2>/dev/null || true
    rmdir "$G" 2>/dev/null || true
}

try_mode() {
    mode="$1"
    teardown_gadget
    mkdir -p "$G" || return 1

    echo 0x1d6b > "$G/idVendor"
    echo 0x0104 > "$G/idProduct"
    echo 0x0100 > "$G/bcdDevice"
    echo 0x0200 > "$G/bcdUSB"
    echo 0xEF > "$G/bDeviceClass"
    echo 0x02 > "$G/bDeviceSubClass"
    echo 0x01 > "$G/bDeviceProtocol"

    mkdir -p "$G/strings/0x409"
    echo "sheng-a740-lab" > "$G/strings/0x409/serialnumber"
    echo "NativeMetal" > "$G/strings/0x409/manufacturer"
    echo "sheng A740 BusyBox Lab ($mode+acm)" > "$G/strings/0x409/product"

    mkdir -p "$G/configs/c.1/strings/0x409"
    echo "USB Net ($mode) + ACM Rescue" > "$G/configs/c.1/strings/0x409/configuration"
    echo 250 > "$G/configs/c.1/MaxPower"

    fn_dir="$G/functions/${mode}.usb0"
    if ! mkdir -p "$fn_dir" 2>>"$LOG"; then
        glog "Function ${mode}.usb0 unavailable"
        return 1
    fi
    echo "02:73:68:65:6e:67" > "$fn_dir/dev_addr" 2>>"$LOG" || true
    echo "02:73:68:65:6e:68" > "$fn_dir/host_addr" 2>>"$LOG" || true
    ln -s "$fn_dir" "$G/configs/c.1/${mode}.usb0" || return 1

    if mkdir -p "$G/functions/acm.usb0" 2>>"$LOG"; then
        ln -s "$G/functions/acm.usb0" "$G/configs/c.1/acm.usb0" 2>>"$LOG" || true
    fi

    if ! echo "$UDC" > "$G/UDC" 2>>"$LOG"; then
        glog "Failed to bind $UDC for mode=$mode"
        return 1
    fi

    j=0
    while [ "$j" -lt 30 ]; do
        [ -d /sys/class/net/usb0 ] && break
        sleep 0.1
        j=$((j + 1))
    done

    if [ ! -d /sys/class/net/usb0 ]; then
        glog "WARN: usb0 interface did not appear for mode=$mode"
        return 1
    fi

    ip link set usb0 mtu "$MTU" 2>>"$LOG" || true
    ip addr flush dev usb0 2>/dev/null || true
    ip addr add "$IP_CIDR" dev usb0 2>>"$LOG" || ifconfig usb0 "${IP_CIDR%/*}" netmask 255.255.255.0 up
    ip link set usb0 up 2>>"$LOG" || true

    echo "$mode" > /run/usb-gadget-mode
    glog "SUCCESS: bound mode=$mode on $UDC, usb0=$IP_CIDR mtu=$MTU"
    return 0
}

case "$PREF_MODE" in
    ncm)   MODES="ncm ecm rndis" ;;
    rndis) MODES="rndis ecm ncm" ;;
    *)     MODES="ecm ncm rndis" ;;
esac

for m in $MODES; do
    glog "Attempting USB gadget mode: $m"
    if try_mode "$m"; then
        exit 0
    fi
done

glog "ERROR: All USB gadget modes failed ($MODES)"
exit 1
