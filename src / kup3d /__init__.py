"""kup3d: regression by shaping importance-ordered vectors in 3D space.

    from kup3d import FastCube, MultiCube

    model = FastCube()            # or MultiCube()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
"""
import warnings

from .fast_cube import FastCube, SingleCube
from .multi_cube import MultiCube, CubeSpace

__version__ = "0.2.0"
__all__ = ["FastCube", "MultiCube", "SingleCube", "CubeSpace"]


class HizliKupModeli(FastCube):
    """0.1.0 name of FastCube. Kept for old code; use FastCube instead."""

    def __init__(self, *args, **kwargs):
        warnings.warn("HizliKupModeli is the old name of FastCube and will be removed in a "
                      "future version.", FutureWarning, stacklevel=2)
        super().__init__(*args, **kwargs)


class CokKupModeli(MultiCube):
    """0.1.0 name of MultiCube. Kept for old code; use MultiCube instead."""

    def __init__(self, *args, **kwargs):
        warnings.warn("CokKupModeli is the old name of MultiCube and will be removed in a "
                      "future version.", FutureWarning, stacklevel=2)
        super().__init__(*args, **kwargs)
