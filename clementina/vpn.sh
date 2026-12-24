#!/bin/bash
# The VPN to Clementina XXI from this Mac (2026-12-24: it had dropped overnight and the runs could not be read).
#
#   clementina/vpn.sh           connect; stays in this terminal and RECONNECTS by itself when the link drops
#   clementina/vpn.sh status    is the cluster reachable?
#
# It asks twice: first the Mac's password (sudo), then the Clementina VPN password (openfortivpn's prompt).
# Neither is stored or written anywhere. Leave the terminal tab open; Ctrl-C ends the VPN.
# A second copy is not started while one runs.
# 2026-12-24 (the user): the VPN settings come from openfortivpn's config file, CXXI_VPN_CONFIG or by default
# Homebrew's /opt/homebrew/etc/openfortivpn/openfortivpn/config (host, port, username, trusted-cert, and the
# password if the user put it there; it is never read here). Without the file it falls back to the values below.
HOST=vpn.clementinaxxi.org.ar:10443
VPN_USER=${CXXI_USER:-oreula}
CERT=990ac2e45fd8180f5c8697bf55a26af069247460fc18de601779fefa7d0499a3
LOGIN=ssh.clementinaxxi.org.ar
CONF=${CXXI_VPN_CONFIG:-/opt/homebrew/etc/openfortivpn/openfortivpn/config}

reachable() { nc -z -G 5 "$LOGIN" 22 >/dev/null 2>&1; }

if [ "${1:-}" = status ]; then
    pgrep -x openfortivpn >/dev/null && echo "openfortivpn is running (pid $(pgrep -x openfortivpn | tr '\n' ' '))" \
                                     || echo "openfortivpn is not running"
    reachable && echo "the cluster answers: VPN up" || echo "the cluster does not answer: VPN down"
    reachable; exit $?
fi
if reachable; then
    echo "the cluster already answers: the VPN is up, nothing to do"
    exit 0
fi
if pgrep -x openfortivpn >/dev/null; then
    echo "openfortivpn is running (pid $(pgrep -x openfortivpn | tr '\n' ' ')) but the cluster does not answer."
    echo "Stop that one first (Ctrl-C in its terminal, or: sudo pkill -x openfortivpn), then run this again."
    exit 1
fi
command -v openfortivpn >/dev/null || { echo "openfortivpn is not installed (brew install openfortivpn)"; exit 1; }
echo "Connecting to $HOST as $VPN_USER; the VPN password is asked next. Ctrl-C ends the VPN."
if [ -f "$CONF" ]; then
    echo "settings from $CONF"
    exec sudo "$(command -v openfortivpn)" -c "$CONF" --persistent=30
fi
echo "no config file at $CONF: using the built-in host, user and certificate"
exec sudo "$(command -v openfortivpn)" "$HOST" -u "$VPN_USER" --trusted-cert "$CERT" --persistent=30
