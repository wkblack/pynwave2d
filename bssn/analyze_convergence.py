#!/usr/bin/env python3
"""Disentangle gauge effect from horizon-resolution effect.

Hypothesis under test (Wm): the head-to-head gauge ranking is really a
points-across-horizon ranking -- gauges that inflate the coordinate horizon
resolve the strong-field region better at fixed grid, so their |H| is lower for
a reason that has nothing to do with the gauge.

Two independent discriminators:
  (1) Convergence order per gauge.  |H| ~ dx^p.  A shared p means the gauges
      differ by a prefactor at fixed resolution, which the horizon hypothesis
      alone would not produce.
  (2) Matched-N_horizon pairs.  Across the 4x3 grid, a coarse run of a
      large-horizon gauge can have the same points-across-horizon as a finer run
      of a small-horizon gauge.  Compare |H| within such pairs: if it still
      differs, the gauge matters independently of horizon resolution.
"""
import csv, itertools, os
import numpy as np

GAUGE = {'telc2': 'telegrapher s=0 c=2.0', 'lapl': 'alpha*Lap(alpha) eta=0.02',
         'onelog': '1+log', 'direct': 'direct damping eta=0.1'}
RES = {'c': 0.04, 'm': 0.02, 'f': 0.01}


def load(g, r):
  d = f'output_conv_{g}_{r}_0/bssn_constraints.dat'
  if not os.path.exists(d):
    return None
  rows = list(csv.DictReader(open(d)))
  a = lambda k: np.array([float(x[k]) for x in rows])
  t, H, R = a('time'), a('Ham'), a('radius_bh')
  w = (t <= 40) & (t > 26.7)                 # last third of the clean window
  if w.sum() < 5:
    return None
  return dict(medH=float(np.median(H[w])), rAH=float(R[w].mean()),
              Nh=2 * float(R[w].mean()) / RES[r], t_end=float(t[-1]))


D = {(g, r): load(g, r) for g in GAUGE for r in RES}
D = {k: v for k, v in D.items() if v}

print('  Median |H| over t in (26.7, 40] M\n')
print(f"  {'gauge':<28}{'dx=0.04':>12}{'dx=0.02':>12}{'dx=0.01':>12}{'order p':>10}")
print('  ' + '-' * 74)
orders = {}
for g in GAUGE:
  row, dxs, hs = '', [], []
  for r in ('c', 'm', 'f'):
    v = D.get((g, r))
    row += f"{v['medH']:>12.3e}" if v else f"{'--':>12}"
    if v:
      dxs.append(RES[r]); hs.append(v['medH'])
  if len(dxs) >= 2:
    p = np.polyfit(np.log(dxs), np.log(hs), 1)[0]
    orders[g] = p
    row += f"{p:>10.2f}"
  print(f'  {GAUGE[g]:<28}{row}')
print(f"\n  (p = local slope of log|H| vs log dx; 6th-order FD would give p ~ 6)")

print('\n  Points across the horizon diameter (N_h)\n')
print(f"  {'gauge':<28}{'dx=0.04':>12}{'dx=0.02':>12}{'dx=0.01':>12}")
print('  ' + '-' * 64)
for g in GAUGE:
  print(f"  {GAUGE[g]:<28}" + ''.join(
      f"{D[(g,r)]['Nh']:>12.0f}" if (g, r) in D else f"{'--':>12}" for r in ('c', 'm', 'f')))

# --- the decisive test: matched N_h, different gauge ---
print('\n  ' + '=' * 74)
print('  MATCHED-N_horizon PAIRS (different gauge, N_h within 15%)')
print('  ' + '=' * 74)
print(f"  {'pair':<52}{'N_h':>14}{'|H| ratio':>10}")
pairs = []
for (g1, r1), (g2, r2) in itertools.combinations(D, 2):
  if g1 == g2:
    continue
  a, b = D[(g1, r1)], D[(g2, r2)]
  if abs(a['Nh'] - b['Nh']) / max(a['Nh'], b['Nh']) > 0.15:
    continue
  hi, lo = (a, b) if a['medH'] > b['medH'] else (b, a)
  hn, ln = ((g1, r1), (g2, r2)) if a['medH'] > b['medH'] else ((g2, r2), (g1, r1))
  ratio = hi['medH'] / lo['medH']
  pairs.append(ratio)
  print(f"  {GAUGE[ln[0]]+' @'+str(RES[ln[1]])+' vs '+GAUGE[hn[0]]+' @'+str(RES[hn[1]]):<52}"
        f"{lo['Nh']:>6.0f}/{hi['Nh']:<7.0f}{ratio:>10.2f}x")
if pairs:
  print(f"\n  {len(pairs)} matched pairs; |H| ratio median {np.median(pairs):.2f}x, "
        f"range {min(pairs):.2f}-{max(pairs):.2f}x")
  print("  If the horizon hypothesis were the whole story these would all be ~1.0x.")
