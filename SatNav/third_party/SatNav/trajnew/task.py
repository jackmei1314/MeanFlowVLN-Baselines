#!/usr/bin/env python3
"""SatNav task adapter for the RemoteUAV ``traj_new`` dataset.

``TrajNewTask`` subclasses :class:`satnav.task.vln_task.VLNTask` and keeps the
SatNav sensor/metric/evaluator plumbing, replacing only what is dataset
specific:

* the simulator needs the episode before ``reset`` (to adopt the initial
  ground-truth footprint), so :meth:`TrajNewTask.reset` calls
  ``sim.set_episode(episode)`` first;
* ``step`` accepts both SatNav discrete string actions and continuous
  dict/list actions, and passes them through to the simulator unchanged;
* every metric comes from :mod:`trajnew.measures` (MeanflowVLN's success rule
  and centre-degree distance definitions), exposed flat under the 13 keys in
  :data:`trajnew.measures.METRIC_KEYS`.

``get_metrics`` is safe to call at any time, including right after ``reset``
and before the first ``step``.
"""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from satnav.core.episode import VLNEpisode
from satnav.core.simulator import Simulator
from satnav.task.actions import Action
from satnav.task.vln_task import VLNTask

from trajnew.measures import (
    DEFAULT_IOU_THRESHOLD,
    METRIC_KEYS,
    TRAJNEW_MEASURES,
    TrajNewMetricsState,
    _is_stop_action,
)

# Simulator-only actions that are not part of SatNav's four discrete actions.
_ALTITUDE_ACTIONS = {"MOVE_ALTITUDE_UP", "MOVE_ALTITUDE_DOWN"}
# Optional coarse actions added by TrajNewSimulator (configurable sizes):
# forward 50 m, ascend/descend 10 m of footprint edge.  They let a discrete
# policy change the footprint *size*, which the four upstream actions cannot.
_COARSE_ACTIONS = {
    "MOVE_FORWARD_LARGE",
    "MOVE_FORWARD_50",
    "MOVE_ALTITUDE_UP_SMALL",
    "MOVE_ALTITUDE_DOWN_SMALL",
    "ASCEND",
    "DESCEND",
}
_VALID_DISCRETE_ACTIONS = (
    frozenset(Action.ALL_ACTIONS) | _ALTITUDE_ACTIONS | _COARSE_ACTIONS
)


class TrajNewTask(VLNTask):
    """VLN task for ``traj_new`` episodes (lat/lon footprints, inscribed IoU)."""

    def __init__(self, config: Any, simulator: Simulator) -> None:
        task_config = getattr(config, "TASK", config)
        self.iou_threshold = float(
            getattr(task_config, "IOU_THRESHOLD", DEFAULT_IOU_THRESHOLD)
            or DEFAULT_IOU_THRESHOLD
        )
        self.require_stop = bool(getattr(task_config, "REQUIRE_STOP", False) or False)
        super().__init__(config, simulator)

    # -- metrics -----------------------------------------------------------
    def _init_measures(self, measurements: Any = None) -> None:
        """Instantiate every traj_new measure, all sharing one metric state.

        Sharing the state means the predicted path is recorded once per step
        even though every measure's ``update`` is called by :meth:`step`.
        The state collapses duplicate consecutive footprints, so the extra
        calls are metric-neutral.
        """

        state = TrajNewMetricsState(
            iou_threshold=self.iou_threshold,
            require_stop=self.require_stop,
        )
        self._metric_state = state
        measures: Dict[str, Any] = {}
        for name, measure_class in TRAJNEW_MEASURES:
            measures[name] = measure_class(
                simulator=self._sim,
                iou_threshold=self.iou_threshold,
                require_stop=self.require_stop,
                state=state,
            )
        self._measures_dict = measures
        self.measures: List[Any] = list(measures.values())

    def _setup_measure_dependencies(self) -> None:
        """All traj_new measures are independent; nothing to wire up."""

    # -- lifecycle ---------------------------------------------------------
    def reset(self, episode: VLNEpisode) -> Dict[str, Any]:
        set_episode = getattr(self._sim, "set_episode", None)
        if callable(set_episode):
            set_episode(episode)
        return super().reset(episode)

    def _normalise_action(self, action: Any) -> Any:
        """Validate discrete actions; pass continuous actions through as-is."""

        if isinstance(action, str):
            if action not in _VALID_DISCRETE_ACTIONS:
                raise ValueError(
                    f"invalid discrete action {action!r}; expected one of "
                    f"{sorted(_VALID_DISCRETE_ACTIONS)} or a continuous "
                    "dict/list action"
                )
            return action
        if isinstance(action, dict):
            # SatNav's legacy {"action": "<name>"} form -> discrete string.
            inner = action.get("action")
            if isinstance(inner, str) and set(action.keys()) <= {"action"}:
                return self._normalise_action(inner)
            # Continuous form {"forward": f, "right": r, "altitude": a} or
            # {"stop": True}; the simulator owns the geometry.
            return dict(action)
        if isinstance(action, np.ndarray):
            return action.tolist()
        if isinstance(action, (list, tuple)):
            return list(action)
        if isinstance(action, (int, np.integer)):
            return Action.get_action_from_index(int(action))
        raise TypeError(
            f"unsupported action type {type(action).__name__}: {action!r}"
        )

    def step(self, action: Any) -> Dict[str, Any]:
        normalised = self._normalise_action(action)
        if _is_stop_action(normalised):
            self.is_stop_called = True
        self._sim.step(normalised)
        for measure in self.measures:
            measure.update(self._sim, normalised, self._current_episode)
        return self.get_observations()

    # -- results -----------------------------------------------------------
    def get_metrics(self) -> Dict[str, float]:
        """Return the 13 traj_new metrics as flat floats (never ``None``)."""

        metrics = self._metric_state.metrics()
        return {key: float(metrics[key]) for key in METRIC_KEYS}

    @property
    def metric_state(self) -> TrajNewMetricsState:
        return self._metric_state


__all__ = ["TrajNewTask"]
