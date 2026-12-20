#!/usr/bin/env bash
# SPDX-License-Identifier: BSD-2-Clause-Patent
# Host-side helper: configure sheng USB Gadget interface to schema/rpc_protocol.schema
# defaults (host 10.42.74.1/24 <-> tablet 10.42.74.2:7400, MTU 1500).
set -euo pipefail

HOST_IP="${1:-10.42.74.1/24}"
TABLET_IP="${2:-10.42.74.2}"
MTU="${3:-1500}"
EXPECTED_HOST_MAC="${NM_LAB_HOST_MAC:-02:73:68:65:6e:68}"

echo "Searching for sheng USB Gadget interface (host MAC $EXPECTED_HOST_MAC or usb*)..."
IFACE=""
for net in /sys/class/net/*; do
    name="$(basename "$net")"
    [ "$name" = "lo" ] && continue
    mac="$(cat "$net/address" 2>/dev/null || true)"
    if [ "$mac" = "$EXPECTED_HOST_MAC" ]; then
        IFACE="$name"
        break
    fi
done

if [ -z "$IFACE" ]; then
    for net in /sys/class/net/usb* /sys/class/net/enx027368656e68; do
        [ -d "$net" ] || continue
        IFACE="$(basename "$net")"
        break
    done
fi

if [ -z "$IFACE" ]; then
    echo "ERROR: No sheng USB Gadget network interface found." >&2
    ip -br link >&2
    ls -la /dev/ttyACM* 2>&1 || true
    exit 1
fi

echo "Found interface: $IFACE"
TARGET_IP_ONLY="${HOST_IP%/*}"
if ip -4 -o addr show dev "$IFACE" 2>/dev/null | grep -q "inet ${TARGET_IP_ONLY}/" && \
   ip link show dev "$IFACE" 2>/dev/null | grep -q "state UP"; then
    echo "Interface $IFACE already configured with $HOST_IP and UP."
elif [ "$(id -u)" -eq 0 ]; then
    ip link set "$IFACE" mtu "$MTU" up
    ip addr replace "$HOST_IP" dev "$IFACE"
elif sudo -n true 2>/dev/null; then
    sudo -n ip link set "$IFACE" mtu "$MTU" up
    sudo -n ip addr replace "$HOST_IP" dev "$IFACE"
elif command -v nmcli >/dev/null 2>&1; then
    echo "Non-root without passwordless sudo: configuring $IFACE via user-scoped nmcli..."
    CONN_NAME="sheng-usb-lab-${IFACE}"
    nmcli -t -f NAME connection show | grep -qx "$CONN_NAME" && nmcli connection delete "$CONN_NAME" >/dev/null 2>&1 || true
    nmcli connection add type ethernet ifname "$IFACE" con-name "$CONN_NAME" \
        connection.permissions "user:${USER}" \
        ipv4.method manual ipv4.addresses "$HOST_IP" \
        ipv6.method disabled \
        802-3-ethernet.mtu "$MTU" >/dev/null
    nmcli connection up "$CONN_NAME" >/dev/null
elif [ -t 0 ]; then
    sudo ip link set "$IFACE" mtu "$MTU" up
    sudo ip addr replace "$HOST_IP" dev "$IFACE"
else
    echo "ERROR: Cannot configure $IFACE non-interactively (no root, no sudo -n, no nmcli)." >&2
    echo "Run manually: sudo ip link set $IFACE mtu $MTU up && sudo ip addr replace $HOST_IP dev $IFACE" >&2
    exit 1
fi

echo "Checking ping to $TABLET_IP..."
ping -c 3 -W 1 "$TABLET_IP"

echo "USB serial rescue ports (if any):"
ls -la /dev/ttyACM* 2>/dev/null || echo "  (none)"
echo "Ready: binary RPC at ${TABLET_IP}:7400 | rescue telnet at ${TABLET_IP}:2323"
