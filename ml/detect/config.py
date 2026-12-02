"""Locked design choices for windowing and evaluation.

These are engineering choices, not published results. Change them only deliberately, and
re-run everything afterwards, so that numbers stay comparable.
"""

FS = 50.0  # corpus sampling rate (Hz), see harmonize.config.TARGET_RATE_HZ

# --- windows -------------------------------------------------------------------------------
WINDOW_S = 4.0  # model input length
STRIDE_S = 0.5  # hop between consecutive windows (also the alert time resolution)
# A fall window is positive when the impact lies in the middle of the window, i.e. at least
# IMPACT_MARGIN_S from both edges: >= 1 s of pre-impact context and >= 1 s of post-impact signal.
IMPACT_MARGIN_S = 1.0
# Fall "event zone": from fall onset (or impact - EVENT_PRE_S if no onset is annotated) to
# impact + EVENT_POST_S. Windows that touch the zone but are not positive are IGNORED for
# training and window-level metrics, because their label is ambiguous.
EVENT_PRE_S = 1.5
EVENT_POST_S = 3.0

# --- event-level evaluation ------------------------------------------------------------------
# A fall is detected when an alert is raised between the start of the event zone and
# impact + DETECTION_DEADLINE_S (the project's detection latency requirement is < 5 s).
DETECTION_DEADLINE_S = 5.0
# Alerts closer together than this are merged into one alert.
REFRACTORY_S = 10.0

# --- targets from the project requirements -----------------------------------------------------
TARGET_SENSITIVITY = 0.95
TARGET_FALSE_POSITIVE_RATE = 0.10  # fraction of non-fall trials with at least one false alarm
