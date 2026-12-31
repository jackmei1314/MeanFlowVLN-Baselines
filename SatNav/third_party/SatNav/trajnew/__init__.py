#!/usr/bin/env python3
"""RemoteUAV ``traj_new`` adapter for SatNav: data, geometry and simulation.

The package exposes the pieces needed to run the ``traj_new`` satellite-view VLN
task inside SatNav while reproducing MeanflowVLN's observation model -- a
top-down warp of the agent's ground footprint out of the native-resolution
``.tif`` map -- and its inscribed-circle IoU@0.6 success criterion.

Layout
------
``trajnew.geometry``
    Pure geometry and rendering: ``get_direction``, ``heading``, ``edge_m``,
    ``gps_to_img_coords``, ``render_corners`` (MeanflowVLN ``_get_obs`` port),
    ``move_view_corners`` (zoom -> rotate -> move with map-edge rejection),
    ``decode_continuous_action`` and ``compute_inscribed_circle_iou``.
``trajnew.dataset``
    ``TrajNewDataset``: ``<split>_data.json`` -> :class:`satnav.core.episode.VLNEpisode`
    objects.  No ``.tif`` is opened at construction time.
``trajnew.simulator``
    ``TrajNewSimulator``: SatNav :class:`~satnav.core.simulator.Simulator` whose
    state is the exact GT corner quad, with an LRU map cache.

All exports here are lazy (``__getattr__``): importing :mod:`trajnew` itself does
not import ``cv2``, ``shapely`` or ``torch``, and never touches a map image.
"""

from __future__ import annotations

from typing import Any, Dict, Tuple

__all__ = [
    # geometry
    "M_PER_DEG",
    "DEFAULT_VIEW_SIZE",
    "get_direction",
    "heading",
    "edge_m",
    "edge_deg",
    "centre",
    "gps_to_img_coords",
    "render_corners",
    "render_corners_bgr",
    "move_view_corners",
    "decode_continuous_action",
    "compute_inscribed_circle_iou",
    "corners_inside_bounds",
    # dataset
    "TrajNewDataset",
    "DEFAULT_ANNO_DIR",
    "DEFAULT_SCENES_DIR",
    "KNOWN_SPLITS",
    # simulator
    "TrajNewSimulator",
    "ALL_ACTIONS",
]

_GEOMETRY_NAMES = (
    "M_PER_DEG",
    "DEFAULT_VIEW_SIZE",
    "MIN_ALTITUDE",
    "MAX_ALTITUDE",
    "get_direction",
    "heading",
    "edge_m",
    "edge_deg",
    "centre",
    "gps_to_img_coords",
    "render_corners",
    "render_corners_bgr",
    "move_view_corners",
    "decode_continuous_action",
    "compute_inscribed_circle_iou",
    "corners_inside_bounds",
)

_DATASET_NAMES = ("TrajNewDataset", "DEFAULT_ANNO_DIR", "DEFAULT_SCENES_DIR", "KNOWN_SPLITS")

_SIMULATOR_NAMES = ("TrajNewSimulator", "ALL_ACTIONS", "ALTITUDE_UP", "ALTITUDE_DOWN")

_EXPORT_MODULES: Dict[str, Tuple[str, ...]] = {
    "trajnew.geometry": _GEOMETRY_NAMES,
    "trajnew.dataset": _DATASET_NAMES,
    "trajnew.simulator": _SIMULATOR_NAMES,
}


def __getattr__(name: str) -> Any:
    """Import public objects on first access (keeps ``import trajnew`` cheap)."""
    if name in __all__ or name in _SIMULATOR_NAMES:
        for module_name, names in _EXPORT_MODULES.items():
            if name in names:
                import importlib

                module = importlib.import_module(module_name)
                value = getattr(module, name)
                globals()[name] = value
                return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list:
    """Expose the lazy public names to ``dir()``/tab completion."""
    return sorted(set(globals()) | set(__all__))
