#!/usr/bin/env python3
"""Batch driver for lapse-gauge experiments: run, score, and film a queue.

Every experiment is a delta against ONE base parameter file -- the `trust_*_col`
settings (Nx=10000, +-100 M, dx=0.02, cfl=0.10, collapsed puncture initial data,
c=1.5, 0.4 M snapshot cadence) -- so every result in this lab is directly
comparable to the s=-1 / s=0 / 1+log triplet already measured on that grid.

For each run it produces:
  suites/params_lab_<slug>.toml     the generated parameter file
  output_lab_<slug>_0/              the run
  suites/log_lab_<slug>.txt         stdout
  analysis_nh/rows_lab_<slug>.mp4   three-row movie: alpha, r(1-alpha), |H|
and a table of the accuracy metrics (pulse amplitude, rms g'', rms g^(7),
median |H|) against the 1+log control.

TIMING DISCIPLINE.  A 20000-step run takes 6-8 min on this machine and a movie
3-4 min, so every subprocess is launched under an explicit `timeout` at roughly
twice its expected cost and cannot outlive it.  Concurrency is capped at 3 of the
8 cores: the solver is single-threaded @njit, and saturating the machine is how
you end up with the fans screaming for an hour.

Usage:
  python3 gauge_lab.py list                 show the queues and exit
  python3 gauge_lab.py run <queue>          run a queue, then score and film it
  python3 gauge_lab.py score <queue>        score an already-run queue
  python3 gauge_lab.py film <queue>         (re)make the movies only
"""
import os
import re
import subprocess
import sys
import tomllib
from concurrent.futures import ThreadPoolExecutor

import numpy as np

import migrate_params

BASE_TOML = 'suites/params_trust_tele_sm1_col.toml'
CONTROL = ('output_trust_1log_col_0', '1+log control')
RUN_TIMEOUT = 5400         # ~2x a 6-8 min run; also covers the
                           # ~40 min +-200 M runs in batch 4
FILM_TIMEOUT = 600         # ~2x a 3-4 min render
WORKERS = 3                # of 8 cores; solver is single-threaded
SCORE_TIME = 28.0          # inside every run that reaches the trust window

# Each entry: slug -> TOML overrides applied to BASE_TOML.
# Everything here is expressible with the telegrapher gauge (bssn/gauges/telegrapher.py):
# gauge_lapse_mu2_ref in {none, unity, chi, chi_clamped, initial} and a FLOAT
# gauge_lapse_mu2_sign.
QUEUES = {
    # Batch 1 -- discriminate between "the reference formula is wrong" and
    # "the mass term is simply too strong", using only existing code paths.
    'b1': [
        # Does a reference that CANNOT run away fix it?  alpha(t=0) = psi^-2
        # coincides with sqrt(chi) at t=0, so this isolates exactly one thing:
        # should the reference track the slicing, or stay pinned?
        ('ref_initial', {'gauge_lapse_mu2_ref': '"initial"'}),
        # The clamp was only ever tried at dx=0.04.  If it still fails at
        # dx=0.02 with the same t_fail, the clamp is treating the symptom.
        ('ref_clamped', {'gauge_lapse_mu2_ref': '"chi_clamped"'}),
        # Strength scaling at fixed reference: does the benefit survive a
        # weakened mass term, and does survival improve monotonically?
        ('s_0p3', {'gauge_lapse_mu2_sign': '-0.3'}),
        ('s_0p1', {'gauge_lapse_mu2_sign': '-0.1'}),
        ('s_0p01', {'gauge_lapse_mu2_sign': '-0.01'}),
        # mu enters BOTH the mass term (mu^2) and the damping (2 mu); comparing
        # against the s-scaling separates "weaker mass term" from "weaker
        # damping".  dx=0.04 data said smaller mu survives longer.
        ('mu_0p25', {'eta_lapse': '0.25'}),
        # s=-1 at the c=3 optimum found for s=0 -- the one combination William
        # flagged as untested and un-post-processable.
        ('sm1_c3', {'gauge_telegr_c': '3.0'}),
    ],

    # Batch 2 -- SPATIAL GATING.  Keep alpha_ref = sqrt(chi) (which earns the 14x
    # pulse suppression) but switch the mass term off where the runaway lives.
    # Gating by sign was tried and is catastrophic; gating by location is not.
    'b2': [
        ('gate_alpha', {'gauge_lapse_mu2_gate': '"alpha"'}),
        ('gate_alpha2', {'gauge_lapse_mu2_gate': '"alpha2"'}),
        ('gate_chi1', {'gauge_lapse_mu2_gate': '"chi1"'}),
        # best gate x best wave speed, if the gates work at all
        ('gate_alpha2_c3', {'gauge_lapse_mu2_gate': '"alpha2"',
                            'gauge_telegr_c': '3.0'}),
        # a gate is only interesting if it beats simply weakening the term, so
        # carry the strongest surviving s from b1 forward as the control
        ('gate_alpha2_s0p3', {'gauge_lapse_mu2_gate': '"alpha2"',
                              'gauge_lapse_mu2_sign': '-0.3'}),
    ],

    # Batch 3 -- the fractional-s scaling that batch 1 could not run: the old gauge.py
    # read s as a float but bssnutils.verify_gauge_params rejected anything but
    # {-1,0,+1}, so all three died on the validator.  Validator widened to
    # [-1,+1]; these re-run.  ref="chi" throughout, so this isolates STRENGTH.
    'b3': [
        ('s_0p3', {'gauge_lapse_mu2_sign': '-0.3'}),
        ('s_0p1', {'gauge_lapse_mu2_sign': '-0.1'}),
        ('s_0p01', {'gauge_lapse_mu2_sign': '-0.01'}),
        # ref="initial" survived at full strength; does it also give the best
        # pulse at the c=3 optimum, or does c=3 hurt whenever the mass term is on
        # (as sm1_c3 suggests -- it died at 27.2 M against 33.2 M at c=1.5)?
        ('init_c3', {'gauge_lapse_mu2_ref': '"initial"',
                     'gauge_telegr_c': '3.0'}),
        # and does gating ON TOP of the surviving reference add anything?
        ('init_gate_alpha2', {'gauge_lapse_mu2_ref': '"initial"',
                              'gauge_lapse_mu2_gate': '"alpha2"'}),
    ],

    # Batch 4 -- IS 40 M SURVIVAL REAL?  On the +-100 M box, boundary error
    # reaches the diagnostic mask at t = R_out - r_mask, so "completed 40 M" is a
    # weak claim: a slow runaway could be hiding under the contamination.  Double
    # the domain (dr unchanged at 0.02, so this is 2.5x the points AND 2.5x the
    # steps, ~6x the cost -- budget ~40 min each) and integrate to t = 100 M.
    # If the two winners still complete with chi growing linearly, the fix is real.
    'b4': [
        ('init_long', {'Xmin': '-200.0', 'Xmax': '200.0', 'Nx': '20000',
                       'Nt': '50000', 'constraint_rmask': '100.0',
                       'output_interval': '500',
                       'gauge_lapse_mu2_ref': '"initial"'}),
        ('init_gate_long', {'Xmin': '-200.0', 'Xmax': '200.0', 'Nx': '20000',
                            'Nt': '50000', 'constraint_rmask': '100.0',
                            'output_interval': '500',
                            'gauge_lapse_mu2_ref': '"initial"',
                            'gauge_lapse_mu2_gate': '"alpha2"'}),
    ],

    # Batch 5 -- IS THE GATE SUFFICIENT ALONE?  Batch 4 showed freezing the
    # reference only POSTPONES the runaway (33 -> 53 M) while frozen+gated
    # survives 100 M, so the gate is doing the real work.  Test it without the
    # frozen reference: co-evolving sqrt(chi), gate only, wide domain, t=100 M.
    'b5': [
        ('gate_only_long', {'Xmin': '-200.0', 'Xmax': '200.0', 'Nx': '20000',
                            'Nt': '50000', 'constraint_rmask': '100.0',
                            'output_interval': '500',
                            'gauge_lapse_mu2_gate': '"alpha2"'}),
        ('gate_a_only_long', {'Xmin': '-200.0', 'Xmax': '200.0', 'Nx': '20000',
                              'Nt': '50000', 'constraint_rmask': '100.0',
                              'output_interval': '500',
                              'gauge_lapse_mu2_gate': '"alpha"'}),
    ],
}


# The queues are written in the pre-registry flat keys; these name where each
# one lives in the current [lapse] table (the base is a telegrapher run, whose
# damping rate was eta_lapse and is now mu).
LAPSE_KEYS = {'gauge_lapse_mu2_gate': 'mu2_gate', 'gauge_lapse_mu2_ref': 'mu2_ref',
              'gauge_lapse_mu2_sign': 'mu2_sign', 'gauge_telegr_c': 'c',
              'eta_lapse': 'mu'}
RENAMED = {'constraint_rmask': 'bhmask_outer_radius'}


def read_base():
  """The base TOML as a dict, converted to the current format if needed."""
  with open(BASE_TOML, 'rb') as fh:
    p = tomllib.load(fh)
  return migrate_params.migrate(p) if migrate_params.is_legacy(p) else p


def build_toml(slug, overrides):
  """Write suites/params_lab_<slug>.toml = base + overrides. Returns its path."""
  p = read_base()
  p['output_dir'] = f'output_lab_{slug}'
  for key, value in overrides.items():
    value = tomllib.loads(f'v = {value}')['v']
    if key in LAPSE_KEYS:
      p['lapse'][LAPSE_KEYS[key]] = value
    else:
      p[RENAMED.get(key, key)] = value
  path = f'suites/params_lab_{slug}.toml'
  with open(path, 'w') as fh:
    fh.write(migrate_params.dumps(p))
  return path


def run_one(slug, overrides):
  """Run one experiment under a hard timeout. Returns (slug, status)."""
  path = build_toml(slug, overrides)
  log = f'suites/log_lab_{slug}.txt'
  with open(log, 'w') as fh:
    try:
      rc = subprocess.call(['python3', 'solver.py', path],
                           stdout=fh, stderr=subprocess.STDOUT,
                           timeout=RUN_TIMEOUT)
    except subprocess.TimeoutExpired:
      return slug, f'TIMEOUT after {RUN_TIMEOUT}s'
  return slug, 'ok' if rc == 0 else f'exit {rc}'


def run_queue(name):
  """Run every experiment in a queue, at most WORKERS at a time."""
  queue = QUEUES[name]
  print(f'  running queue {name!r}: {len(queue)} experiments, '
        f'{WORKERS} at a time, {RUN_TIMEOUT}s cap each')
  with ThreadPoolExecutor(max_workers=WORKERS) as pool:
    for slug, status in pool.map(lambda a: run_one(*a), queue):
      print(f'    {slug:<14} {status:<20} {final_time(slug):>8}')


def out_dir(slug):
  return f'output_lab_{slug}_0'


def final_time(slug):
  """How far a run actually got, read from the last snapshot's own time stamp.

  Do NOT infer this from the snapshot count: that assumes output_interval=200
  and silently misreports any run using a different cadence.  Batch 4 writes
  every 500 steps, so the count-based version reported its completed 100 M run
  as "40.4 M" and its 53 M failure as "21.6 M" -- wrong, and wrong in the
  direction that hides a failure.
  """
  import glob
  import re as _re
  paths = sorted(glob.glob(f'{out_dir(slug)}/bssn_*.curve'),
                 key=lambda q: int(_re.findall(r'(\d+)\.curve', q)[0]))
  if not paths:
    return 'no output'
  for line in open(paths[-1]):
    if line.startswith('# TIME'):
      return f't={float(line.split()[-1]):.1f}M'
  return 'no time'


# Constraint-norm window.  It MUST lie inside the lifetime of every run being
# compared, otherwise a run that dies mid-window is scored on its own blow-up:
# ref_clamped (dies 36.4 M) read 543x the control over (26,40] and 0.64x over
# (20,26], and sm1_c3 (dies 27.2 M) returned nan because almost no snapshot
# landed in the window at all.  Neither number said anything about the gauge.
H_WINDOW = (20.0, 26.0)


def score(name, t=SCORE_TIME):
  """Metric table for a queue, as ratios to the 1+log control."""
  from compare_three import pulse_metrics, medH, WINDOWS, MIN_SNR
  window = WINDOWS[1]
  lo, hi = H_WINDOW
  base = pulse_metrics(CONTROL[0], t)
  base_h = medH(CONTROL[0], lo=lo, hi=hi)
  if base is None:
    print('  control run missing; cannot score')
    return
  (b_a, _), (b_g2, _), (b_g7, _) = base[window]

  print(f'\n  queue {name!r}: pulse metrics at t = {t:.0f} M, med|H| over '
        f'({lo:.0f},{hi:.0f}] M -- a window inside every run.\n'
        f'  All ratios to the 1+log control; lower is better.\n')
  head = (f"  {'run':<14}{'reached':>9}{'med|H|':>10}{'A':>9}"
          f"{'rms g2':>10}{'rms g7':>10}  note")
  print(head)
  print('  ' + '-' * (len(head) - 2))
  rows = []
  for slug, _ov in QUEUES[name]:
    if not os.path.isdir(out_dir(slug)):
      print(f'  {slug:<14}{"--":>9}  (not run)')
      continue
    m = pulse_metrics(out_dir(slug), t)
    if m is None:
      print(f'  {slug:<14}{final_time(slug):>9}  died before t={t:.0f} M')
      continue
    (a, _), (g2, _), (g7, n7) = m[window]
    note = '' if g7 / max(n7, 1e-300) >= MIN_SNR else 'g7 below noise floor'
    print(f'  {slug:<14}{final_time(slug):>9}'
          f'{medH(out_dir(slug), lo=lo, hi=hi) / base_h:>10.3f}'
          f'{a / b_a:>9.3f}{g2 / b_g2:>10.3f}{g7 / b_g7:>10.3f}  {note}')
    rows.append((slug, g2 / b_g2))
  if rows:
    rows.sort(key=lambda z: z[1])
    print(f'\n  flattest pulse: {rows[0][0]} (rms g2 = {rows[0][1]:.3f} x 1+log)')


def film_one(slug):
  """Render the three-row movie for a single run (the subprocess entry point)."""
  import animate_rows
  run = out_dir(slug)
  frames = animate_rows.load_frames(run)
  if not frames:
    print(f'  {slug}: no frames')
    return
  animate_rows.render({slug: frames}, [(run, slug, 'tab:red', slug)],
                      f'{animate_rows.OUT}/rows_lab_{slug}.mp4', 'ffmpeg')


def film(name):
  """One three-row movie per run, each in its own capped subprocess.

  Out of process on purpose: a render that wedges cannot then wedge the whole
  batch, and FILM_TIMEOUT is only enforceable on a subprocess.  Rendering
  in-process left that cap decorative.
  """
  slugs = [slug for slug, _ov in QUEUES[name] if os.path.isdir(out_dir(slug))]
  if not slugs:
    print('  nothing to film')
    return
  for slug in slugs:
    try:
      rc = subprocess.call(['python3', __file__, 'film1', slug],
                           timeout=FILM_TIMEOUT)
      print(f'    filmed {slug}' if rc == 0 else f'    film {slug}: exit {rc}')
    except subprocess.TimeoutExpired:
      print(f'    film {slug}: TIMEOUT after {FILM_TIMEOUT}s')


def main(action='list', name='b1'):
  if action == 'list':
    for key, queue in QUEUES.items():
      print(f'  {key}: ' + ', '.join(slug for slug, _ in queue))
    return
  if action == 'film1':          # `name` is a run slug here, not a queue
    film_one(name)
    return
  if name not in QUEUES:
    raise SystemExit(f'unknown queue {name!r}; have {sorted(QUEUES)}')
  if action == 'run':
    run_queue(name)
    score(name)
    film(name)
  elif action == 'score':
    score(name)
  elif action == 'film':
    film(name)
  else:
    raise SystemExit(f'unknown action {action!r}')


if __name__ == '__main__':
  from sys import argv
  main(argv[1] if len(argv) > 1 else 'list',
       argv[2] if len(argv) > 2 else 'b1')
