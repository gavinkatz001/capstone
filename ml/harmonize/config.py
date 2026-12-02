"""Constants for the harmonized fall-detection corpus.

Canonical frame and units (every record in the corpus uses these):
  * acceleration  : metres per second squared (m/s^2)
  * angular rate  : radians per second (rad/s)
  * sampling rate : TARGET_RATE_HZ
  * axes          : +Y points up when the wearer stands upright, so an upright, still sensor
                    reads +9.81 m/s^2 on Y. X and Z are horizontal; their yaw about Y is
                    arbitrary and differs between datasets (use yaw-invariant features or
                    random yaw augmentation).

The deployed device is assumed to be mounted with its own +Y axis up (side of the waist).
If the real mounting differs, change DEVICE_UP_AXIS only here and apply the mapping when
the device stream is converted to the canonical frame.
"""

STANDARD_GRAVITY = 9.80665  # m/s^2 per g
DEG_TO_RAD = 0.017453292519943295

TARGET_RATE_HZ = 50.0
# Records recorded slower than this cannot be honestly resampled to the target rate.
MIN_SOURCE_RATE_HZ = 45.0
ANTI_ALIAS_CUTOFF_HZ = 20.0

CANONICAL_UP_AXIS = 1  # Y
DEVICE_UP_AXIS = "y"  # XIAO nRF52840 Sense mounting assumption (confirm later)

# FallAllD ships waist, wrist and neck loggers as D1, D2, D3. The dataset page lists them as
# "waist, wrist and neck" but does not number them, so D1 = waist is an inference
# (D2 is clearly the wrist: its gravity direction varies most). Override with the environment
# variable FALLALLD_WAIST_DEVICE if the numbering turns out to be different.
FALLALLD_WAIST_DEVICE = "1"

AGE_GROUPS = ("young", "older", "adult_unspecified", "unknown")
LABELS = ("fall", "adl", "near_fall", "unlabeled")
