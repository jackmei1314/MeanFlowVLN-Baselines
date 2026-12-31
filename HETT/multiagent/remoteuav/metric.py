"""Success metric identical to MeanflowVLN (inscribed-circle IoU on view footprints)."""
from __future__ import annotations

import numpy as np
import shapely
import shapely.geometry
from shapely.geometry import MultiPoint, Point, Polygon
from shapely.ops import nearest_points


def compute_inscribed_circle_iou(a, b) -> float:
    """IoU of the largest inscribed circles of two quadrilaterals."""
    a = np.array(a, dtype=np.float64)
    b = np.array(b, dtype=np.float64)
    poly1 = Polygon(a).convex_hull
    poly2 = Polygon(b).convex_hull
    if not poly1.is_valid or not poly2.is_valid:
        return 0.0
    if poly1.area <= 0 or poly2.area <= 0:
        return 0.0
    try:
        def largest_inscribed_circle(poly):
            centroid = poly.centroid
            boundary = poly.boundary
            nearest_pt = nearest_points(centroid, boundary)[1]
            radius = centroid.distance(nearest_pt)
            return centroid.buffer(radius)

        circle1 = largest_inscribed_circle(poly1)
        circle2 = largest_inscribed_circle(poly2)
        intersection = circle1.intersection(circle2).area
        union = circle1.union(circle2).area
        return float(intersection / union) if union > 0 else 0.0
    except (shapely.errors.GEOSException, ValueError):
        return 0.0


def polygon_contains_center(poly, center) -> bool:
    return Polygon(np.asarray(poly, dtype=np.float64)).contains(Point(center))
