"""kup3d: regression by shaping vectors in 3D space.

    from kup3d import HizliKupModeli, CokKupModeli
"""
from .hizli_kup import HizliKupModeli
from .cok_kup import CokKupModeli

# English aliases
FastCube = HizliKupModeli
MultiCube = CokKupModeli

__all__ = ["HizliKupModeli", "CokKupModeli", "FastCube", "MultiCube"]
__version__ = "0.1.0"
