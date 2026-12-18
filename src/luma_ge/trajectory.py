"""Build categorical maps for named groups of land-cover transitions."""

from numbers import Integral

import numpy as np
import pandas as pd
from matplotlib import colormaps
from matplotlib.colors import is_color_like


def build_trajectory(pair, lookup, transition_groups):
    """Group valid land-cover transitions into user-defined categories.

    Supply aligned arrays a1, a2 and a boolean valid mask in pair, and an
    id/name lookup. Each transition_groups entry maps a group name to a
    dictionary containing (from_id, to_id) pairs under 'transitions' and
    an optional 'color'. A pair assigned to multiple groups raises ValueError.

    Return None for an absent or empty mapping. Otherwise, return cat (a
    uint8 raster), labels and colors indexed by code, and mapping (a table
    linking observed and configured pairs to their categories). Code 0
    marks excluded pixels, 1 covers other valid transitions, and named
    groups start at 2 in input order.
    """
    if transition_groups is None or len(transition_groups) == 0:
        return None
    if not isinstance(transition_groups, dict):
        raise ValueError("transition_groups must be a dictionary")
    if len(transition_groups) > 254:
        raise ValueError("At most 254 transition groups fit in a uint8 raster")

    if not {"id", "name"}.issubset(lookup.columns):
        raise ValueError("Lookup requires id and name columns")
    names = dict(zip(lookup["id"], lookup["name"]))
    if len(names) != len(lookup):
        raise ValueError("Lookup IDs must be unique")

    a1, a2, valid = (np.asarray(pair[key]) for key in ("a1", "a2", "valid"))
    if a1.shape != a2.shape or a1.shape != valid.shape or valid.dtype != bool:
        raise ValueError("a1, a2 and boolean valid must have matching shapes")

    labels = ["Excluded", "Other transitions"]
    colors = ["#ffffff", "#efefef"]
    assigned = {}
    fallback = colormaps["tab10"].colors
    for code, (group, spec) in enumerate(transition_groups.items(), start=2):
        if not isinstance(group, str) or not group.strip() or not isinstance(spec, dict):
            raise ValueError("Each transition group requires a name and specification")
        if "transitions" not in spec:
            raise ValueError(f"Group {group!r} requires transitions")
        color = spec.get("color")
        if not color:
            rgb = fallback[(code - 2) % len(fallback)]
            color = "#{:02x}{:02x}{:02x}".format(*(int(v * 255) for v in rgb))
        if not is_color_like(color):
            raise ValueError(f"Invalid color for group {group!r}: {color!r}")
        labels.append(group)
        colors.append(color)
        for transition in spec["transitions"]:
            if not isinstance(transition, (tuple, list)) or len(transition) != 2:
                raise ValueError(f"Invalid transition in group {group!r}: {transition!r}")
            start, end = transition
            if any(isinstance(v, bool) or not isinstance(v, Integral) for v in (start, end)):
                raise ValueError(f"Transition IDs must be integers: {transition!r}")
            key = (int(start), int(end))
            unknown = [v for v in key if v not in names]
            if unknown:
                raise ValueError(f"Group {group!r} has unknown class IDs {unknown} in {key}")
            if key in assigned and assigned[key] != code:
                previous = labels[assigned[key]]
                raise ValueError(
                    f"Transition {key} ({names[start]} to {names[end]}) belongs to "
                    f"both {previous!r} and {group!r}"
                )
            assigned[key] = code

    cat = np.zeros(a1.shape, dtype=np.uint8)
    observed, inverse = np.unique(
        np.column_stack((a1[valid], a2[valid])), axis=0, return_inverse=True
    )
    observed_codes = np.ones(len(observed), dtype=np.uint8)
    keys = set(assigned)
    for i, (start, end) in enumerate(observed):
        key = (start, end)
        if start not in names or end not in names:
            raise ValueError(f"Observed transition has unknown class IDs: {key}")
        keys.add(key)
        observed_codes[i] = assigned.get(key, 1)
    cat[valid] = observed_codes[inverse.reshape(-1)]

    rows = []
    for start, end in sorted(keys):
        code = assigned.get((start, end), 1)
        rows.append((start, end, names[start], names[end], code, labels[code], colors[code]))
    mapping = pd.DataFrame(rows, columns=[
        "from_id", "to_id", "from_name", "to_name", "code", "label", "color"
    ])
    return dict(cat=cat, labels=labels, colors=colors, mapping=mapping)
