#!/usr/bin/env bash
set -euo pipefail

HOST=admin441766@69.57.221.45
SNAPSHOT=/tmp/rdna3-sqtt-validation-20261217-227c06c34
ROOT="$(git -C "$(dirname -- "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"
DATA="$ROOT/extra/sqtt/examples/gfx1100/att_getreg_timing_controls_20261220"

# Verify the isolated snapshot and hardware before copying code or starting ATT.
ssh "$HOST" "bash -s" <<'REMOTE'
set -eu
snapshot=/tmp/rdna3-sqtt-validation-20261217-227c06c34
[ -d "$snapshot" ] || { echo "isolated snapshot missing: $snapshot" >&2; exit 1; }
[ -x "$snapshot/profiler-venv/bin/python" ] || { echo 'snapshot profiler Python missing' >&2; exit 1; }
[ -x "$snapshot/profiler-venv/bin/rocprofv3" ] || { echo 'snapshot rocprofv3 missing' >&2; exit 1; }
count=0; gpu=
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

# Update only the isolated scratch snapshot with the emulator and focused regressions.
scp "$ROOT/test/mockgpu/amd/emu.py" "$ROOT/test/mockgpu/amd/sqtt_enc.py" "$HOST:$SNAPSHOT/test/mockgpu/amd/"
scp "$ROOT/test/amd/test_sqtt_cycle.py" "$HOST:$SNAPSHOT/test/amd/"
scp "$DATA/rdna3_multwave_wave0_scalar_phase_common.py" \
  "$DATA/rdna3_multwave_wave0_scalar_phase_harness.py" \
  "$DATA/run_att_multwave_wave0_scalar_phase.py" \
  "$DATA/rdna3_multwave_getreg_field_controls_common.py" \
  "$DATA/rdna3_multwave_getreg_pair_gap_harness.py" \
  "$DATA/run_att_multwave_getreg_pair_gap_extension.py" "$HOST:$SNAPSHOT/"

# Require the isolated snapshot suites to pass before making any hardware captures.
ssh "$HOST" "cd '$SNAPSHOT' && '$SNAPSHOT/profiler-venv/bin/python' -m pytest test/amd/test_sqtt_cycle.py test/amd/test_sqtt_encoder.py -q"
ssh "$HOST" "cd '$SNAPSHOT' && '$SNAPSHOT/profiler-venv/bin/python' '$SNAPSHOT/run_att_multwave_wave0_scalar_phase.py'"
ssh "$HOST" "cd '$SNAPSHOT' && '$SNAPSHOT/profiler-venv/bin/python' '$SNAPSHOT/run_att_multwave_getreg_pair_gap_extension.py'"
