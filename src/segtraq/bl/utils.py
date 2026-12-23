import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
from spatialdata.transformations import get_transformation


def count_polygons(geom):
    if isinstance(geom, MultiPolygon):
        return len(geom.geoms)
    elif isinstance(geom, Polygon):
        return 1
    else:
        return 0


def _safe_divide(numerator, denominator):
    """Element-wise division that returns NaN where the denominator is zero."""
    numerator = np.asarray(numerator, dtype=float)
    denominator = np.asarray(denominator, dtype=float)
    out = np.full(np.broadcast(numerator, denominator).shape, np.nan, dtype=float)
    np.divide(numerator, denominator, out=out, where=denominator != 0)
    return out


# ---- image features ----
def shapes_to_pixel_grid(shapes, image, coordinate_system: str) -> np.ndarray:
    """Map cell boundaries into the pixel grid of `image`, in which pixel [i, j] covers [j, j + 1) x [i, i + 1)."""

    def affine(element):
        return get_transformation(element, coordinate_system).to_affine_matrix(("x", "y"), ("x", "y"))

    M = np.linalg.inv(affine(image)) @ affine(shapes)
    return shapely.transform(np.asarray(shapes.geometry.values), lambda xy: xy @ M[:2, :2].T + M[:2, 2])
