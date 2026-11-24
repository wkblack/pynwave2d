"""
Convert a parameter file from the pre-registry local format (flat gauge_*
keys, scalar Filter keys, constraint_rmask) to the current one ([lapse] and
[shift_damping] tables, [[filters]], bhmask_outer_radius).

Usage:
    python migrate_params.py old.toml > new.toml
    python migrate_params.py --in-place suites/params_*.toml

A file already in the current format is left unchanged.  Options the current
code cannot represent (the "direct" lapse damping and the invshift eta forms)
raise an error rather than being dropped.  Comments are not preserved.
"""

import sys
import tomllib

LEGACY_GAUGE_KEYS = {
    "gauge_lapse", "gauge_lapse_k", "gauge_lapse_kappa", "gauge_lapse_damping",
    "eta_lapse", "gauge_telegr_c", "gauge_lapse_mu2_sign", "gauge_lapse_mu2_ref",
    "gauge_lapse_mu2_gate", "gauge_lapse_mu2_gate_width", "gauge_eta", "eta_R",
    "eta_MB_R0", "eta_bg", "eta_peak", "eta_peak_R", "eta_amplitude", "eta_floor",
}
LEGACY_FILTER_KEYS = {"Filter", "FilterKOsigma", "FilterBoundary"}


def migrate(p):
    """Return a new params dict in the current format."""
    p = dict(p)
    legacy = {k: p.pop(k) for k in list(p) if k in LEGACY_GAUGE_KEYS}
    gl = legacy.get("gauge_lapse", "1+log")
    damping = legacy.get("gauge_lapse_damping", "none")

    if gl == "telegrapher":
        if damping != "none":
            raise ValueError("telegrapher combined with gauge_lapse_damping has no equivalent")
        lapse = {"type": "telegrapher", "c": legacy.get("gauge_telegr_c", 1.5),
                 "mu": legacy.get("eta_lapse", 1.0),
                 "mu2_sign": float(legacy.get("gauge_lapse_mu2_sign", -1.0)),
                 "mu2_ref": legacy.get("gauge_lapse_mu2_ref", "chi"),
                 "mu2_gate": legacy.get("gauge_lapse_mu2_gate", "none")}
        if "gauge_lapse_mu2_gate_width" in legacy:
            lapse["gate_width"] = legacy["gauge_lapse_mu2_gate_width"]
    elif gl in ("1+log", "N1", "N2", "N3", "ShockFull"):
        lapse = {"type": gl}
        if gl == "1+log":
            lapse["k"] = legacy.get("gauge_lapse_k", 2.0)
        if gl == "ShockFull":
            lapse["kappa"] = legacy.get("gauge_lapse_kappa", 1.0)
        if damping == "laplacian":
            lapse["eta_lapse"] = legacy.get("eta_lapse", 0.0)
        elif damping != "none":
            raise ValueError(f"gauge_lapse_damping = {damping!r} is not supported")
    else:
        raise ValueError(f"gauge_lapse = {gl!r} is not supported")

    ge = legacy.get("gauge_eta", "constant")
    eta = p.pop("eta", 2.0)
    if ge == "constant":
        shift = {"type": "constant", "eta": eta}
    elif ge == "Schnetter":
        shift = {"type": "Schnetter", "eta": eta, "R": legacy.get("eta_R", 50.0)}
    elif ge == "eta_MB":
        shift = {"type": "eta_MB", "R0": legacy.get("eta_MB_R0", 1.31241)}
    elif ge == "peaked_lorentz":
        shift = {"type": "peaked_lorentz", "bg": legacy.get("eta_bg", 2.0),
                 "peak": legacy.get("eta_peak", 2.0), "R": legacy.get("eta_peak_R", 1.31241)}
    else:
        raise ValueError(f"gauge_eta = {ge!r} is not supported")

    if "lapse" in p or "shift_damping" in p:
        raise ValueError("file mixes legacy gauge keys with [lapse]/[shift_damping] tables")
    p["lapse"], p["shift_damping"] = lapse, shift

    if "Filter" in p:
        ftype = p.pop("Filter")
        f = {"type": ftype, "apply": "Rhs", "sigma": p.pop("FilterKOsigma", 0.1),
             "filter_boundary": p.pop("FilterBoundary", False)}
        if ftype not in ("KO6", "KO8"):
            raise ValueError(f"scalar Filter = {ftype!r}: only KO6/KO8 are converted")
        if "filters" in p:
            raise ValueError("file has both scalar Filter keys and [[filters]]")
        p["filters"] = [f]

    if "constraint_rmask" in p:
        rm = p.pop("constraint_rmask")
        if p.setdefault("bhmask_outer_radius", rm) != rm:
            raise ValueError("constraint_rmask and bhmask_outer_radius disagree")
    return p


def is_legacy(p):
    return any(k in p for k in LEGACY_GAUGE_KEYS | LEGACY_FILTER_KEYS | {"constraint_rmask"}) \
        or ("eta" in p and "lapse" not in p and "shift_damping" not in p)


def _value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(_value(x) for x in v) + "]"
    return repr(v)


def dumps(p):
    """Minimal TOML writer for flat scalars, tables and arrays of tables."""
    lines = [f"{k} = {_value(v)}" for k, v in p.items()
             if not isinstance(v, dict) and not (isinstance(v, list) and v and isinstance(v[0], dict))]
    for k, v in p.items():
        if isinstance(v, dict):
            lines += ["", f"[{k}]"] + [f"{kk} = {_value(vv)}" for kk, vv in v.items()]
        elif isinstance(v, list) and v and isinstance(v[0], dict):
            for item in v:
                lines += ["", f"[[{k}]]"] + [f"{kk} = {_value(vv)}" for kk, vv in item.items()]
    return "\n".join(lines) + "\n"


def main(argv):
    in_place = "--in-place" in argv
    files = [a for a in argv if a != "--in-place"]
    for path in files:
        with open(path, "rb") as f:
            p = tomllib.load(f)
        if not is_legacy(p):
            if not in_place:
                sys.stdout.write(open(path).read())
            continue
        new = migrate(p)
        assert tomllib.loads(dumps(new)) == new, path
        text = f"# migrated by migrate_params.py from the pre-registry format\n" + dumps(new)
        if in_place:
            with open(path, "w") as f:
                f.write(text)
        else:
            sys.stdout.write(text)


if __name__ == "__main__":
    main(sys.argv[1:])
