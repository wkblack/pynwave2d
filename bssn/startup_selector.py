"""Analytic-startup selector prototype; sorted increasing physical cells only."""
from math import isfinite

def select_startup_root(r, f, mass, initial_data, stuff_radius=1.8):
    if not isfinite(mass) or mass<=0:
        raise ValueError("Expected a positive finite mass")
    if initial_data == "Puncture":
        expected, exterior = .5*mass, 0.
    elif initial_data == "EddingtonFinkelstein":
        expected, exterior = 2*mass, stuff_radius*mass
    else:
        raise ValueError("Unsupported analytic initial data")
    inner = max(.75*expected, exterior)
    outer = 1.25*expected
    if len(r)<2 or not (r[0] <= expected < r[-1]):
        return None
    for j in range(len(r)-1,0,-1):
        l,x=r[j-1],r[j]
        if not (exterior <= l < x and l<=outer and x>=inner):
            continue
        a,b=f[j-1],f[j]
        if not (isfinite(a) and isfinite(b) and a<=0<b):
            continue
        if a==0 and (j<2 or not (r[j-2]>=exterior and isfinite(f[j-2]) and f[j-2]<0)):
            continue
        z=l-a*(x-l)/(b-a)
        if inner<=z<=outer:
            return float(z)
    return None
