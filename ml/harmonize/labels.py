"""Label scheme shared by all datasets.

Primary label: fall / adl / near_fall / unlabeled.
Near falls (SFU-IMU) are kept separate so they can be used as hard negatives.

Secondary labels (falls only), so training can be reweighted toward real elderly profiles:
  fall_direction : forward | backward | lateral | vertical | rotational | unspecified
  fall_mechanism : slip | trip | incorrect_weight_shift | loss_of_consciousness | other | unspecified
  context        : walking | jogging | sitting | transfer (sit-down / get-up) | stairs | height | unspecified

The mechanism names follow the Robinovitch long-term-care video categories where a dataset
protocol allows it. Mapping a scripted protocol onto them is an *inference*: sit-down and
get-up falls are mapped to incorrect_weight_shift, fainting protocols to
loss_of_consciousness. Revisit if the mapping matters for a result.
"""

from __future__ import annotations

import re


def parse_fall_description(text: str) -> dict:
    t = text.lower()
    if "backward" in t:
        direction = "backward"
    elif "lateral" in t:
        direction = "lateral"
    elif "forward" in t:
        direction = "forward"
    elif "vertical" in t:
        direction = "vertical"
    else:
        direction = "unspecified"

    if "slip" in t:
        mechanism = "slip"
    elif "trip" in t:
        mechanism = "trip"
    elif "faint" in t or "asleep" in t:
        mechanism = "loss_of_consciousness"
    elif "sit down" in t or "get up" in t or "moving back" in t:
        mechanism = "incorrect_weight_shift"
    elif "stairs" in t or "hight" in t or "height" in t:
        mechanism = "other"
    else:
        mechanism = "unspecified"

    if "jogging" in t:
        context = "jogging"
    elif "while walking" in t:
        context = "walking"
    elif "while sitting" in t:
        context = "sitting"
    elif "sit down" in t or "get up" in t:
        context = "transfer"
    elif "stairs" in t:
        context = "stairs"
    elif "hight" in t or "height" in t:
        context = "height"
    else:
        context = "unspecified"
    return {"fall_direction": direction, "fall_mechanism": mechanism, "context": context}


def parse_markdown_table_rows(text: str, code_prefix: str) -> dict[str, str]:
    """Parse '| D01  | Walking slowly   | 1 | 100s |' style README rows into {code: description}."""
    out = {}
    for line in text.splitlines():
        match = re.match(rf"\|\s*({code_prefix}\d+)\s*\|\s*(.+?)\s*\|", line)
        if match:
            out[match.group(1)] = match.group(2).strip()
    return out
