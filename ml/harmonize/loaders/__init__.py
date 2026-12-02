"""One loader per dataset. Each exposes: name, archive, list_items(zip), load(zip, item)."""

from .fallalld import FallAllD
from .farseeing import Farseeing
from .jasonkau import JasonKau
from .kfall import KFall
from .sfu import SFUIMU
from .sisfall import SisFall
from .smartfallmm import SmartFallMM
from .univrfall import UniVrFallField, UniVrFallLab

LOADERS = {
    loader.name: loader
    for loader in (SisFall(), FallAllD(), SFUIMU(), SmartFallMM(), UniVrFallLab(), UniVrFallField(), KFall(), Farseeing(),
                   JasonKau())
}
