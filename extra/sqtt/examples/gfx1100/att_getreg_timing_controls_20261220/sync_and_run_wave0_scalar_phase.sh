#!/usr/bin/env bash
set -euo pipefail

HOST=admin441766@69.57.221.45
SNAPSHOT=/tmp/rdna3-sqtt-validation-20261217-227c06c34
HERE="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Refuse to transfer or capture unless the target and isolated snapshot are verified first.
ssh "$HOST" "bash -s" <<'REMOTE'
set -eu
snapshot=/tmp/rdna3-sqtt-validation-20261217-227c06c34
[ -d "$snapshot" ] || { echo "isolated snapshot missing: $snapshot" >&2; exit 1; }
count=0
gpu=
for d in /sys/class/drm/card[0-9]*/device; do
  [ -r "$d/vendor" ] || continue
  [ "$(cat "$d/vendor")" = 0x1002 ] || continue
  [ "$(cat "$d/device")" = 0x744c ] || continue
  count=$((count + 1)); gpu=$d
done
[ "$count" -eq 1 ] || { echo "expected one RX 7900 XTX (1002:744c), found $count" >&2; exit 1; }
profile=$(cat "$gpu/power_dpm_force_performance_level")
[ "$profile" = auto ] || { echo "expected profile auto, found $profile" >&2; exit 1; }
echo "verified RX 7900 XTX 1002:744c profile=auto snapshot=$snapshot"
REMOTE

# These three phase-specific files are new names and land only in the isolated snapshot.
scp "$HERE/rdna3_multwave_wave0_scalar_phase_common.py" \
  "$HERE/rdna3_multwave_wave0_scalar_phase_harness.py" \
  "$HERE/run_att_multwave_wave0_scalar_phase.py" \
  "$HOST:$SNAPSHOT/"

ssh "$HOST" "$SNAPSHOT/profiler-venv/bin/python $SNAPSHOT/run_att_multwave_wave0_scalar_phase.py"
