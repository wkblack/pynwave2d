#!/usr/bin/env python3
"""Points-across-horizon vs Hamiltonian violation, per gauge.

Tests directly whether |H| is governed by how well the strong-field region is
resolved (N_h = 2 r_AH / dx) rather than by the gauge.  If it were, all four
gauges would fall on one curve.  Each gauge contributes 9 points: 3 resolutions
x 3 times, since r_AH grows during the evolution and so N_h varies within a run
as well as across runs.

|H| is the SPATIAL median of |ham| over r_AH < |r| < 35 M at that instant --
inside the diagnostic mask and well inside the outer feature that reaches
r ~ 50-58 M by t ~ 30 M, so these numbers are free of it.
"""
import glob, os, re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT = 'analysis_nh'
os.makedirs(OUT, exist_ok=True)
GAUGE = {'telc2': (r'telegrapher $s{=}0$, $c{=}2$', 'tab:purple', 'o'),
         'lapl':  (r'$\alpha\nabla^2\alpha$, $\eta{=}0.02$', 'tab:green', 's'),
         'onelog': (r'$1{+}\log$', 'k', '^'),
         'direct': (r'direct damping, $\eta{=}0.1$', 'tab:blue', 'D')}
RES = {'c': 0.04, 'm': 0.02, 'f': 0.01}
TIMES = [10.0, 20.0, 30.0]
RMAX = 35.0


def read_curve(fn):
  b, cur, T = {}, None, None
  for line in open(fn):
    if line.startswith('# TIME'):
      T = float(line.split()[-1]); continue
    if line.startswith('# '):
      cur = line[2:].strip(); b[cur] = []
    elif cur and line.strip():
      x, v = line.split(); b[cur].append((float(x), float(v)))
  return T, {k: np.array(v) for k, v in b.items()}


def snapshots(run):
  fs = sorted(glob.glob(f'{run}/bssn_*.curve'),
              key=lambda p: int(re.findall(r'(\d+)\.curve', p)[0]))
  return [(read_curve(f)[0], f) for f in fs]


def horizon_radius(run, t_target):
  """r_AH at the snapshot nearest t_target, from the constraints file."""
  import csv
  rows = list(csv.DictReader(open(f'{run}/bssn_constraints.dat')))
  t = np.array([float(r['time']) for r in rows])
  R = np.array([float(r['radius_bh']) for r in rows])
  return float(R[np.argmin(np.abs(t - t_target))])


pts = {g: [] for g in GAUGE}
for g in GAUGE:
  for r, dx in RES.items():
    run = f'output_conv_{g}_{r}_0'
    if not os.path.isdir(run):
      continue
    snaps = snapshots(run)
    for tt in TIMES:
      T, f = min(snaps, key=lambda z: abs(z[0] - tt))
      _, b = read_curve(f)
      if 'ham' not in b:
        continue
      x, h = b['ham'][:, 0], np.abs(b['ham'][:, 1])
      rah = horizon_radius(run, T)
      shell = (np.abs(x) > rah) & (np.abs(x) < 4 * rah)   # horizon-anchored
      far = (np.abs(x) > rah) & (np.abs(x) < RMAX)         # as originally proposed
      if shell.sum() < 20:
        continue
      pts[g].append((2 * rah / dx, float(np.median(h[shell])), dx, T,
                     float(np.median(h[far]))))

fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.4))
for g, (lab, col, mk) in GAUGE.items():
  if not pts[g]:
    continue
  a = np.array([(p[0], p[1]) for p in pts[g]])
  o = np.argsort(a[:, 0])
  ax[0].loglog(a[o, 0], a[o, 1], mk + '-', color=col, ms=5, lw=1.2, label=lab, alpha=0.9)
# same, but one line per resolution to show the within-run trend separately
for g, (lab, col, mk) in GAUGE.items():
  if not pts[g]:
    continue
  a = np.array([(p[0], p[4]) for p in pts[g]])
  o = np.argsort(a[:, 0])
  ax[1].loglog(a[o, 0], a[o, 1], mk + '-', color=col, ms=5, lw=1.2, alpha=0.9)

for a_, ttl in ((ax[0], r'horizon shell $r_{\rm AH}<|r|<4r_{\rm AH}$  (converges, $p\simeq5.7$)'),
                (ax[1], r'as proposed, $|r|<35\,M$  (roundoff-dominated, $p\simeq-1.3$)')):
  a_.set_xlabel(r'points across horizon diameter  $N_h = 2r_{\rm AH}/\Delta x$')
  a_.set_ylabel(r'median $|\mathcal{H}|$')
  a_.set_title(ttl, fontsize=10)
  a_.grid(alpha=0.3, which='both')
ax[0].legend(fontsize=8)

# reference slope: pure resolution scaling at the measured convergence order
xr = np.array([50, 800])
for p, st in ((4.5, '-'), (6.0, '--')):
  ax[0].loglog(xr, 3e-9 * (xr / 500.0) ** (-p), st, color='crimson', lw=1,
               alpha=0.6, label=None)
ax[0].text(0.05, 0.06, 'red: $N_h^{-4.5}$ (solid), $N_h^{-6}$ (dashed)',
           transform=ax[0].transAxes, fontsize=7.5, color='crimson')
fig.tight_layout()
fig.savefig(f'{OUT}/Nh_vs_H.png', dpi=140)
fig.savefig(f'{OUT}/Nh_vs_H.pdf')
print(f'  wrote {OUT}/Nh_vs_H.png / .pdf')

print(f"\n  {'gauge':<26}{'dx':>6}{'t':>6}{'N_h':>7}{'med|H| shell':>17}{'med r<35':>14}")
print('  ' + '-' * 78)
for g in GAUGE:
  for nh, h, dx, T, hf in sorted(pts[g], key=lambda p: (p[2], p[3])):
    print(f'  {GAUGE[g][0][:25]:<26}{dx:>6.2f}{T:>6.1f}{nh:>7.0f}{h:>17.3e}{hf:>14.3e}')
