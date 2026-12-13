"""kup3d: regression by shaping importance-ordered vectors in 3D space.

    from kup3d import FastCube, MultiCube

    model = FastCube()            # or MultiCube()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
"""
from .fast_cube import FastCube, SingleCube
from .multi_cube import MultiCube, CubeSpace

__version__ = "0.1.0"
__all__ = ["FastCube", "MultiCube", "SingleCube", "CubeSpace"]
