#!/usr/bin/env bash
# Convergence + horizon-resolution disentangling study.
#
# QUESTION: the head-to-head gauge ranking is perfectly rank-anticorrelated with
# horizon size (Spearman -1.000).  Larger coordinate horizon = more points across
# it = better-resolved strong-field region, so the ranking could be a resolution
# artifact rather than a property of the gauge.
#
# TEST: run four gauges at three resolutions each.  Two things follow.
#   (a) Convergence order per gauge, from |H| vs dx.  If |H| ~ dx^p with the same
#       p for every gauge, the gauges differ by a prefactor, not by convergence.
#   (b) Matched-N_horizon comparisons.  Because coarser runs of a large-horizon
#       gauge have the same points-across-horizon as finer runs of a small-horizon
#       gauge, the 3x3 grid contains pairs at matched N_h but different gauge.
#       If |H| still differs there, the gauge effect is real.
#
# All runs: collapsed IC, r_mask = 60 (t_contam = 40 M, clean throughout),
# same domain, same t_end = 40 M.  dt = cfl*dr so finer dx costs ~4x per halving.
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p suites
DRY=0; [[ "${1:-}" == "--dry-run" ]] && DRY=1
MAX_PARALLEL="${MAX_PARALLEL:-5}"

# tag | gauge_lapse | extra lines (semicolon-separated)
gauges=(
  "telc2|telegrapher|gauge_telegr_c = 2.0;gauge_lapse_mu2_sign = 0;gauge_lapse_mu2_ref = \"chi\""
  "lapl|1+log|gauge_lapse_damping = \"laplacian\";eta_lapse = 0.02"
  "onelog|1+log|"
  "direct|1+log|gauge_lapse_damping = \"direct\";eta_lapse = 0.1"
)
# resname | Nx | Nt   (domain 200 M; dt = 0.10*dr; t_end = 40 M in all cases)
res=( "c|5000|10000" "m|10000|20000" "f|20000|40000" )   # dx = 0.04 / 0.02 / 0.01

write_toml() {
  local name="$1" gl="$2" extra="$3" nx="$4" nt="$5" out="$6"
  cat > "suites/params_${name}.toml" <<EOF
# convergence study; collapsed IC; r_mask=60 => t_contam=40 M
Nt = ${nt}
Nx = ${nx}
Xmin = -100.0
Xmax = 100.0
NGhost = 3
cfl = 0.10
eta = 2.0
D1 = "E642"
D2 = "E642"

gauge_lapse = "${gl}"
gauge_lapse_k = 2.0
gauge_lapse_kappa = 1.0

gauge_eta = "constant"
eta_R = 50.0
eta_MB_R0 = 1.31241

BHMask = false
BHMaskPos = 0.0
BHMaskWidth = 0.02
Filter = "KO6"
FilterKOsigma = 0.5
FilterBoundary = true

Mass = 1.0
collapsed_lapse = true
initial_data = "Puncture"

constraint_rmask = 60.0

output_dir = "${out}"
output_interval = 500
print_interval = 100
EOF
  if [[ -n "$extra" ]]; then
    IFS=';' read -ra L <<<"$extra"
    for l in "${L[@]}"; do echo "$l" >> "suites/params_${name}.toml"; done
  fi
  python3 migrate_params.py --in-place "suites/params_${name}.toml"  # to the [lapse]/[shift_damping] format
  return 0   # never let a false test be this function's exit status under set -e
}

n=0
for g in "${gauges[@]}"; do
  IFS='|' read -r gt gl extra <<<"$g"
  for r in "${res[@]}"; do
    IFS='|' read -r rt nx nt <<<"$r"
    write_toml "conv_${gt}_${rt}" "$gl" "$extra" "$nx" "$nt" "output_conv_${gt}_${rt}"
    n=$((n+1))
  done
done
echo "wrote $n param files (4 gauges x 3 resolutions, dx = 0.04 / 0.02 / 0.01)"
[[ "$DRY" -eq 1 ]] && { echo "Dry run only."; exit 0; }

run() { local n; n=$(basename "$1" .toml)
  if python3 solver.py "$1" > "suites/log_${n}.txt" 2>&1; then echo "  done   $n"
  else echo "  FAILED $n"; fi; }
export -f run
# coarse first so early results arrive early
ls suites/params_conv_*_c.toml suites/params_conv_*_m.toml suites/params_conv_*_f.toml \
  | xargs -P "$MAX_PARALLEL" -I{} bash -c 'run "$@"' _ {}
echo "CONVERGENCE STUDY COMPLETE"
