"""Shared prompt template + discrete action space for the PromptVLM navigation baselines.

This module is deliberately model-agnostic: every provider module
(``PromptDeepSeek.py`` / ``PromptGLM.py`` / ``PromptQwen.py``) only deals with
transport, while the wording of the prompt, the candidate action table, the
image annotation and the answer parsing all live here so that the three models
are compared under *exactly* the same instructions.

Image convention (important, matches ``env_mapdataset.SimulatorMapDataSet``):
    ``_get_obs`` warps the map crop such that ``corners[0] -> top-left`` and
    ``corners[1] -> top-right``.  ``move_view_corners`` rotates the view with the
    drone heading, therefore the **top edge of every frame is the current
    heading** (forward).  ``+x`` in the image = right of the drone and
    ``+y`` = down (backwards).  A clockwise relative action angle (0=forward,
    90=right) is passed straight to ``move_view_corners``.
"""

from __future__ import annotations

import base64
import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

# --------------------------------------------------------------------------- #
# discrete action space
# --------------------------------------------------------------------------- #

#: 8 discrete flight directions, clockwise, relative to the current heading.
DIRECTION_NAMES: Tuple[str, ...] = (
    "forward",              # D1  (up in the image)
    "forward-right",        # D2
    "right",                # D3
    "back-right",           # D4
    "backward",             # D5  (down in the image)
    "back-left",            # D6
    "left",                 # D7
    "forward-left",         # D8
)
DIRECTION_DEGREES: Tuple[int, ...] = tuple(45 * i for i in range(8))
#: candidate path lengths as a fraction of **half the current view edge**.
#: (1.0 == move by half a view, i.e. the new view overlaps the old one by 50%)
DEFAULT_LENGTH_RATIOS: Tuple[float, ...] = (0.1, 0.2, 1.0)
LENGTH_IDS: Tuple[str, ...] = ("L1", "L2", "L3")
#: optional zero-length column: no ground translation, only yaw/altitude change.
DEFAULT_LENGTH_RATIOS_L0: Tuple[float, ...] = (0.0, 0.1, 0.2, 1.0)
LENGTH_IDS_L0: Tuple[str, ...] = ("L0", "L1", "L2", "L3")

#: optional explicit altitude actions (used by --vlm_altitude_mode vlm).
#: The simulator represents altitude as the ground coverage (view edge), so a
#: "descend" action shrinks the view and an "ascend" action expands it.
ALTITUDE_IDS: Tuple[str, ...] = ("A0", "A1", "A2")
ALTITUDE_NAMES: Tuple[str, ...] = ("hold", "descend / zoom in", "ascend / zoom out")
ALTITUDE_FACTORS: Tuple[float, ...] = (1.0, 0.85, 1.15)

STOP_ID = "STOP"


@dataclass
class Candidate:
    """One selectable (direction, length) pair."""

    action_id: str          # e.g. "D3-L2"
    direction_index: int    # 0..7
    length_index: int       # 0..2
    direction_deg: int      # relative to heading, 0=forward, 90=right
    distance_ratio: float   # fraction of half the view edge (move_view_corners unit)
    distance_m: float       # human readable ground distance
    direction_name: str = ""

    @property
    def label(self) -> str:
        return "{} ({})".format(self.action_id, self.direction_name)


@dataclass
class ActionSpace:
    """Discrete direction x length grid that the VLM is asked to choose from."""

    num_directions: int = 8
    length_ratios: Sequence[float] = DEFAULT_LENGTH_RATIOS
    direction_degrees: Sequence[int] = DIRECTION_DEGREES
    direction_names: Sequence[str] = DIRECTION_NAMES
    include_l0: bool = False

    def __post_init__(self) -> None:
        n = int(self.num_directions)
        if n not in (4, 8):
            raise ValueError("num_directions must be 4 or 8, got {}".format(n))
        self.num_directions = n
        self.include_l0 = bool(self.include_l0)
        self.length_ratios = tuple(float(x) for x in self.length_ratios)
        if self.include_l0:
            if len(self.length_ratios) == 3:
                self.length_ratios = (0.0,) + self.length_ratios
            if len(self.length_ratios) != 4:
                raise ValueError("include_l0 needs 4 candidate lengths, got %r" % (self.length_ratios,))
            if abs(self.length_ratios[0]) > 1e-9:
                raise ValueError("L0 must have distance ratio 0.0, got %r" % (self.length_ratios,))
            self.length_ids = LENGTH_IDS_L0
        else:
            if len(self.length_ratios) != 3:
                raise ValueError("without L0 exactly 3 candidate lengths are supported, got %r" % (self.length_ratios,))
            self.length_ids = LENGTH_IDS
        self.direction_degrees = tuple(int(360 * i / n) for i in range(n))
        self.direction_names = tuple(self._name_for(i) for i in range(n))

    @staticmethod
    def _name_for(i: int) -> str:
        if i == 0:
            return "forward"
        if i == 1:
            return "forward-right"
        if i == 2:
            return "right"
        if i == 3:
            return "back-right"
        if i == 4:
            return "backward"
        if i == 5:
            return "back-left"
        if i == 6:
            return "left"
        return "forward-left"

    # -- table ------------------------------------------------------------- #
    def candidates(self, view_edge_m: float) -> List[Candidate]:
        """Enumerate all candidates for a view whose edge is ``view_edge_m`` meters."""
        half_m = max(float(view_edge_m), 1e-6) / 2.0
        out: List[Candidate] = []
        for di in range(self.num_directions):
            for li, ratio in enumerate(self.length_ratios):
                out.append(
                    Candidate(
                        action_id="D{}-{}".format(di + 1, self.length_ids[li]),
                        direction_index=di,
                        length_index=li,
                        direction_deg=self.direction_degrees[di],
                        distance_ratio=ratio,
                        distance_m=ratio * half_m,
                        direction_name=self.direction_names[di],
                    )
                )
        return out

    def resolve(self, action_id: str, view_edge_m: float) -> Candidate:
        key = str(action_id).strip().upper().replace(" ", "")
        for cand in self.candidates(view_edge_m):
            if cand.action_id.upper() == key:
                return cand
        raise ValueError("unknown action id {!r}; valid ids are D1-{} .. D{}-{} / STOP".format(
            action_id, self.length_ids[0], self.num_directions, self.length_ids[-1]))

    def table_markdown(self, view_edge_m: float) -> str:
        """Compact markdown table: one row per direction, one column per length."""
        half_m = max(float(view_edge_m), 1e-6) / 2.0
        headers = []
        for lid, ratio in zip(self.length_ids, self.length_ratios):
            if lid == "L0":
                headers.append("L0 = 0% (rotate/zoom only)")
            else:
                headers.append("{} = {:.0f}% half-view (~{:.0f} m)".format(
                    lid, ratio * 100, ratio * half_m))
        header = "| direction id | meaning (relative to heading) | " + " | ".join(headers) + " |"
        sep = "|" + "---|" * (2 + len(self.length_ids))
        rows = [header, sep]
        for di in range(self.num_directions):
            deg = self.direction_degrees[di]
            cells = " | ".join("D{}-{}".format(di + 1, lid) for lid in self.length_ids)
            rows.append("| D{} | {} ({:+d} deg, clockwise) | {} |".format(
                di + 1, self.direction_names[di], deg, cells))
        return "\n".join(rows)


# --------------------------------------------------------------------------- #
# prompt text
# --------------------------------------------------------------------------- #

SYSTEM_PROMPT = """\
You are a navigation expert for autonomous drones operating in dense,
high-altitude aerial scenes. You guide a drone flying above a city to the target
described in a natural-language instruction.
You receive that instruction and a short sequence of top-down (satellite /
aerial) images captured by the drone, and you must output ONE discrete movement
command per step.

How the images must be read:
- Every frame is a square top-down crop centred on the drone. The frame is
  ~224x224 pixels and the CURRENT frame covers roughly {edge_m:.0f} m on the ground.
- The frames are ordered from oldest to newest; each frame is immediately
  preceded by a caption giving the decision step it belongs to. The last frame
  is the CURRENT view. A frame from step N is the view at the START of decision
  step N, i.e. BEFORE the action listed for that step has been executed.
- Captions and the previous-action table also give each frame's age relative to
  now: t-3, t-2, t-1, ...; the CURRENT frame is t. Use this to reason about
  recency (t-1 is the immediately preceding view).
- The TOP edge of each frame points along the drone's CURRENT heading (the
  direction the drone is facing / the top of the camera). It is NOT north-up.
- "Left" and "right" in an image therefore mean left/right of the drone.
- The ground scale may change between steps when the altitude controller
  adjusts the view. Always use the CURRENT frame's coverage and the candidate
  table printed for this step; never reuse a distance from an earlier frame.
- Altitude is represented by ground coverage (the view edge): larger coverage
  means higher altitude, smaller coverage means a lower / closer view. The
  start, current and goal coverage values are printed in the user message and
  use the same meter scale.

How to act:
- Use the instruction's landmarks (buildings, roads, water, etc.) to locate the
  described target. If the target is not visible yet, move toward the region
  that best matches the described surroundings.
- The candidate actions are a fixed grid of 8 headings x 3 step lengths,
  optionally plus an L0 zero-translation column (plus an explicit STOP). You
  must answer with one EXACT candidate id such as "D3-L2"; never invent a new
  id, an angle or a distance.
- Use longer steps (L3) when the target/region is far and the path is clear,
  shorter steps (L1) when you are close or need a careful correction.
- If the candidate table contains L0, it means zero ground translation: rotate
  in place and/or adjust altitude only. Use it when you need to re-centre the
  view or correct coverage without moving; do not use it as a way to wait, and
  do not choose it twice in a row unless the previous action was blocked.
- Avoid aimless back-and-forth searching: if the last two non-blocked frames look
  identical and the target is NOT centred, change the heading or step length instead
  of repeating the same action. A small corrective move toward the target centre is
  fine; do not alternate between opposite directions without new information.
  If the target IS already centred, prefer STOP (subject to the STOP conditions)
  rather than moving away from it.
- If the user message says the previous action was blocked by the MAP BOUNDARY,
  the drone did not move. Do not repeat that direction; choose a different
  heading that moves back toward the interior of the map.
- The step budget is an upper limit, not a target. Do not fly extra steps just
  to "use up" the budget: as soon as the target is centred and the STOP
  conditions below hold, output STOP. Overshooting a clearly visible target is
  a failure.
- Output STOP only when all of these hold:
  (1) the described target is clearly visible and its centre is near the centre of
      the CURRENT view (inside the middle of the frame, not near an edge);
  (2) the altitude/coverage condition stated in the Altitude control section is
      met (in auto mode the controller handles it; in hold mode it is fixed; in
      vlm mode choose A1/A2 when coverage is clearly off);
  (3) the surrounding landmarks match the instruction.
  If the target is not clearly visible, keep flying toward the region that
  matches the described surroundings.

Answer format: JSON only, with a "choice" field and a short "reason" field.
Keep "reason" to at most 15 words; the choice is what matters. Return the complete JSON object (no markdown).
"""


def _fmt_history_table(history: Sequence[dict], current_step: Optional[int] = None) -> str:
    if not history:
        return "No previous actions yet (this is the first step)."
    rows = ["| step | relative | action | moved (m) | blocked | heading at this view (deg) |",
            "|---|---|---|---|---|---|"]
    for h in history:
        step = h.get("step", None)
        step_txt = "?" if step is None else str(int(step) + 1)
        if step is None or current_step is None:
            rel_txt = "?"
        else:
            age = max(0, int(current_step) - int(step))
            rel_txt = "t" if age == 0 else "t-{}".format(age)
        blocked = h.get("blocked")
        blocked_txt = "?" if blocked is None else ("yes" if blocked else "no")
        rows.append("| {} | {} | {} | {:.0f} | {} | {:.0f} |".format(
            step_txt, rel_txt, h.get("action_id", "?"),
            float(h.get("distance_m", 0.0)), blocked_txt,
            float(h.get("heading", 0.0))))
    return "\n".join(rows)


def build_observation(
    ob: dict,
    step: int,
    max_steps: int,
    heading_deg: float,
    initial_heading_deg: Optional[float] = None,
    traveled_m: float = 0.0,
    view_edge_m: float = 150.0,
    des_altitude: Optional[float] = None,
    altitude_mode: str = "auto",
    start_edge_m: Optional[float] = None,
    last_action_blocked: bool = False,
    range_hint_m: Optional[float] = None,
    range_hint_kind: str = "map",
) -> dict:
    """Collect the textual facts for one decision step out of an env observation."""
    return {
        "instruction": str(ob.get("instructions", "")).strip(),
        "des_object_name": str(ob.get("des_object_name", "")).strip(),
        "obj_description": str(ob.get("obj_description", "")).strip(),
        "des_altitude": des_altitude,
        "des_distance": ob.get("des_distance"),
        "step": int(step),
        "max_steps": int(max_steps),
        "heading_deg": float(heading_deg) % 360.0,
        "initial_heading_deg": float(initial_heading_deg if initial_heading_deg is not None else heading_deg) % 360.0,
        "traveled_m": float(traveled_m),
        "view_edge_m": float(view_edge_m),
        "start_edge_m": float(start_edge_m if start_edge_m is not None else view_edge_m),
        "last_action_blocked": bool(last_action_blocked),
        "range_hint_m": (float(range_hint_m) if range_hint_m not in (None, 0, "0") else None),
        "range_hint_kind": str(range_hint_kind).lower(),
        "altitude_mode": str(altitude_mode).lower(),
    }


def altitude_table_markdown(view_edge_m: float,
                            des_altitude: Optional[float] = None) -> str:
    """Three-way altitude choice table for ``--vlm_altitude_mode vlm``."""
    edge_m = max(float(view_edge_m), 1.0)
    rows = [
        "| altitude id | effect | resulting view coverage |",
        "|---|---|---|",
    ]
    for aid, name, factor in zip(ALTITUDE_IDS, ALTITUDE_NAMES, ALTITUDE_FACTORS):
        rows.append("| {} | {} | ~{:.0f} m |".format(aid, name, edge_m * factor))
    if des_altitude not in (None, 0, "0"):
        rows.append("")
        rows.append("Goal altitude annotated by the dataset: ~{:.0f} m.".format(float(des_altitude)))
    return "\n".join(rows)


def build_user_text(
    obs: dict,
    action_space: ActionSpace,
    history: Sequence[dict],
    include_candidate_table: bool = True,
) -> str:
    edge_m = obs["view_edge_m"]
    delta = (obs["heading_deg"] - obs["initial_heading_deg"] + 540.0) % 360.0 - 180.0
    alt = obs.get("des_altitude")
    alt_mode = str(obs.get("altitude_mode", "auto")).lower()
    alt_line = ("- hover altitude annotated for the goal in the dataset: ~{:.0f} m".format(float(alt))
                if alt not in (None, 0, "0") else "- hover altitude annotated for the goal: not provided")
    start_edge = float(obs.get("start_edge_m", edge_m))
    goal_alt_txt = ("~{:.0f} m".format(float(alt)) if alt not in (None, 0, "0")
                    else "not provided")
    boundary_line = (
        "- MAP BOUNDARY: your previous action was blocked by the map edge and the "
        "drone did NOT move. Do not repeat that direction; choose a heading that "
        "moves back toward the interior of the map."
        if obs.get("last_action_blocked") else "")
    range_line = ""
    range_hint = obs.get("range_hint_m")
    if range_hint not in (None, 0, "0"):
        if str(obs.get("range_hint_kind", "map")).lower() == "annotation":
            range_line = (
                "- search range (dataset annotation): the target is at most ~{:.0f} m "
                "from the start in a straight line. This is only a coarse range hint; "
                "do not use it as a progress measurement.".format(float(range_hint)))
        else:
            range_line = (
                "- search range (map geometry): the target lies inside the mapped area, "
                "so its straight-line distance from the start cannot exceed the map "
                "diagonal, ~{:.0f} m. This is a loose upper bound, not the actual target "
                "distance.".format(float(range_hint)))
    lines = [
        "## Navigation instruction",
        obs["instruction"] or "(missing instruction)",
        "",
        "- Direction hint: if the instruction says to proceed forward/backward/left/right, "
        "or names a clock bearing / compass bearing, that describes the FIRST leg relative "
        "to the START heading. It is not a command to repeat the same relative action every "
        "step. After the first move, re-evaluate where the target is in the CURRENT view.",
        "",
        "## Goal metadata (from the dataset annotation)",
        "- target object name: {}".format(obs["des_object_name"] or "unknown"),
        "- target surroundings: {}".format(obs["obj_description"] or "not provided"),
        alt_line,
        "",
        "## Current episode state",
        "- decision step: {} / {} (this is an UPPER BOUND, not a target; stop as soon "
        "as the target is reached and the STOP conditions hold)".format(
            obs["step"] + 1, obs["max_steps"]),
        "- current heading: {:.0f} deg (0=North, 90=East, 180=South, 270=West); "
        "initial heading was {:.0f} deg; net turn so far {:+.0f} deg".format(
            obs["heading_deg"], obs["initial_heading_deg"], delta),
        "- ground distance travelled so far: ~{:.0f} m (path length; this is NOT straight-line progress toward the goal)".format(obs["traveled_m"]),
        "- current frame ground coverage: ~{:.0f} m x {:.0f} m "
        "(half a view = ~{:.0f} m; lengths below are fractions of that half-view)".format(
            edge_m, edge_m, edge_m / 2.0),
        "- altitude proxy (ground coverage edge): start ~{:.0f} m; current ~{:.0f} m; goal {}".format(
            start_edge, edge_m, goal_alt_txt),
        "  (larger coverage = higher altitude; this is the same scale as the goal altitude annotation)",
        *([range_line] if range_line else []),
        *([boundary_line] if boundary_line else []),
        "",
        "## Previous actions (oldest first; step numbers and t-k match the frame captions)",
        _fmt_history_table(history, obs.get("step")),
        "",
        "## Candidate actions (choose exactly one id)",
        "- D1 = straight ahead (top of the image), D2 = 45 deg right, ..., D8 = 45 deg left "
        "(all angles are relative to the CURRENT heading).",
        "- If the table contains L0, it means zero ground translation: rotate in place "
        "and/or adjust altitude only, without moving the drone. L1 / L2 / L3 are three "
        "candidate path lengths; they are NOT absolute meters, the table converts them "
        "to approximate ground meters for this frame.",
    ]
    alt_lines = ["", "## Altitude control"]
    if alt_mode == "auto":
        alt_lines += [
            "- current ground coverage: ~{:.0f} m (the simulator uses coverage as the "
            "altitude proxy; a smaller coverage means a lower/closer view).".format(edge_m),
            "- the controller automatically zooms toward the annotated goal altitude as "
            "the drone progresses. You choose ONLY the horizontal Dx-Ly action; do not "
            "output an altitude field.",
            "- for STOP, altitude is handled by the controller: do not keep flying only "
            "because coverage is not yet exactly equal to the goal altitude.",
        ]
    elif alt_mode == "vlm":
        alt_lines += [
            "- current ground coverage: ~{:.0f} m; the goal altitude is the one annotated above.".format(edge_m),
            "- you must also choose an altitude action A0/A1/A2 with your Dx-Ly choice.",
            "- for STOP, if the target is centred but coverage is clearly off the goal "
            "altitude, choose A1/A2 to correct it before stopping.",
            "",
            altitude_table_markdown(edge_m, alt),
        ]
    else:  # hold
        alt_lines += [
            "- altitude is HELD CONSTANT for this run: current ground coverage stays "
            "~{:.0f} m. Ignore the goal altitude when choosing the horizontal action, "
            "and do not avoid STOP merely because coverage differs from the goal.".format(edge_m),
        ]
    if include_candidate_table:
        lines.append("")
        lines.append(action_space.table_markdown(edge_m))
    lines += alt_lines
    lines += [
        "",
        "## Answer contract",
        "STOP is valid only if the target is centred in the CURRENT frame AND the "
        "altitude condition in the Altitude control section is met; otherwise return "
        "one Dx-Ly candidate.",
        "Return one JSON object as the LAST line of your answer, for example:",
    ]
    if alt_mode == "vlm":
        lines += [
            '{"choice": "D3-L2", "altitude": "A1", "reason": "target is ahead-right and the view is too wide"}',
            'The "choice" field must be one Dx-Ly candidate; "altitude" must be A0, A1 or A2.',
        ]
    else:
        lines += [
            '{"choice": "D3-L2", "reason": "the described lakeshore is ahead-right and about 40 m away"}',
        ]
    lines += [
        'Use exactly "STOP" (no length) ONLY when the goal object is clearly visible, its '
        "centre is near the centre of the CURRENT view, the altitude condition in the Altitude "
        "control section is met, and its surrounding landmarks match the instruction. "
        "If the target is not clearly visible, keep flying toward the matching region.",
        "Do not output coordinates, angles or distances; only one candidate id" +
        (' and one altitude id.' if alt_mode == "vlm" else "."),
    ]
    return "\n".join(lines)


def build_messages(
    obs: dict,
    action_space: ActionSpace,
    history_images: Sequence[Tuple[dict, np.ndarray]],
    current_image: np.ndarray,
    annotate: bool = True,
    enhance: bool = True,
    annotate_style: str = "arrows",
) -> List[dict]:
    """Build the OpenAI-style ``messages`` list with interleaved images.

    ``history_images`` is a list of ``(history_record, bgr_image)`` oldest first;
    ``current_image`` is the frame at the current decision step.
    """
    system = SYSTEM_PROMPT.format(edge_m=obs["view_edge_m"])
    parts: List[dict] = [{"type": "text", "text": build_user_text(obs, action_space, [h for h, _ in history_images])}]
    parts.append({"type": "text", "text": "\n## Visual context (oldest frame first, current frame last)"})
    if history_images:
        for h, img in history_images:
            age = max(0, int(obs["step"]) - int(h.get("step", 0)))
            rel_txt = "t" if age == 0 else "t-{}".format(age)
            label = ("Frame from step {} ({}; view at the start of that step, before the action): "
                     "heading {:.0f} deg; the action taken from this view was {} "
                     "(moved ~{:.0f} m). This frame is HISTORY, not the current view.".format(
                         int(h.get("step", 0)) + 1, rel_txt, float(h.get("heading", 0.0)),
                         h.get("action_id", "?"), float(h.get("distance_m", 0.0))))
            parts.append({"type": "text", "text": label})
            parts.append({"type": "image_url", "image_url": {"url": image_to_data_url(img, enhance=enhance)}})
    else:
        parts.append({"type": "text", "text": "No history frames: this is the first decision step."})

    cur = (annotate_view(current_image, obs["heading_deg"], obs["step"], action_space,
                         style=annotate_style) if annotate else current_image)
    parts.append({"type": "text", "text": (
        "CURRENT frame (step {}, t): heading {:.0f} deg. The colored direction markers are the "
        "8 candidate headings, their labels are D1..D8; the top of the image is D1 (forward). "
        "Choose the best Dx-Ly from this view.".format(obs["step"] + 1, obs["heading_deg"]))})
    parts.append({"type": "image_url", "image_url": {"url": image_to_data_url(cur, enhance=enhance)}})
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": parts},
    ]


# --------------------------------------------------------------------------- #
# image helpers
# --------------------------------------------------------------------------- #

def ensure_bgr_uint8(image: np.ndarray) -> np.ndarray:
    img = np.asarray(image)
    if img.dtype != np.uint8:
        img = np.clip(img, 0, 255).astype(np.uint8)
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    return img


def enhance_contrast(image: np.ndarray, clip_limit: float = 2.5, tile: int = 8) -> np.ndarray:
    """CLAHE on the L channel: the aerial crops are often very dark.

    Purely a visual aid for the VLM; geometry and coordinates are untouched.
    """
    img = ensure_bgr_uint8(image)
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(int(tile), int(tile))).apply(l)
    return cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)


def image_to_data_url(image: np.ndarray, quality: int = 85, max_side: Optional[int] = None,
                      enhance: bool = True) -> str:
    img = ensure_bgr_uint8(image)
    if enhance:
        img = enhance_contrast(img)
    if max_side is not None:
        h, w = img.shape[:2]
        scale = min(1.0, float(max_side) / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (int(round(w * scale)), int(round(h * scale))), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), int(quality)])
    if not ok:
        raise RuntimeError("cv2.imencode failed for a {} frame".format(img.shape))
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def annotate_view(image: np.ndarray, heading_deg: float, step: int,
                  action_space: ActionSpace, style: str = "arrows") -> np.ndarray:
    """Draw the 8 candidate headings on the current frame (no GT information).

    ``arrows`` is the original center-to-edge arrow style.  ``ring`` keeps the
    image center clear: only short ticks/labels near the frame edge, plus a
    small bottom-left HUD instead of a full-width black bar.  ``off`` returns
    the raw frame.
    """
    img = ensure_bgr_uint8(image).copy()
    style = str(style or "arrows").lower()
    if style == "off":
        return img
    h, w = img.shape[:2]
    cx, cy = w // 2, h // 2
    colors = [(60, 220, 60), (60, 200, 120), (60, 180, 220), (60, 120, 220),
              (60, 60, 220), (120, 60, 200), (200, 60, 120), (220, 60, 60)]

    if style == "ring":
        radius = 0.38 * min(w, h)
        for di in range(action_space.num_directions):
            ang = math.radians(action_space.direction_degrees[di])
            dx, dy = math.sin(ang), -math.cos(ang)
            x0, y0 = int(cx + dx * (radius - 9)), int(cy + dy * (radius - 9))
            x1, y1 = int(cx + dx * radius), int(cy + dy * radius)
            col = colors[di % len(colors)]
            cv2.line(img, (x0, y0), (x1, y1), col, 2, cv2.LINE_AA)
            tx = int(np.clip(cx + dx * (radius + 10) - 9, 2, w - 24))
            ty = int(np.clip(cy + dy * (radius + 10) + 4, 11, h - 3))
            cv2.putText(img, "D{}".format(di + 1), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (0, 0, 0), 2, cv2.LINE_AA)
            cv2.putText(img, "D{}".format(di + 1), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.32, col, 1, cv2.LINE_AA)
        cv2.circle(img, (cx, cy), 2, (255, 255, 255), -1)
        cv2.circle(img, (cx, cy), 3, (0, 0, 0), 1)
        # No HUD in ring mode: heading/step are already in the text and a
        # top/bottom overlayed bar would hide the forward/backward direction.
        return img

    radius = 0.27 * min(w, h)
    for di in range(action_space.num_directions):
        ang = math.radians(action_space.direction_degrees[di])  # clockwise from up
        dx, dy = math.sin(ang), -math.cos(ang)
        ex, ey = int(cx + dx * radius), int(cy + dy * radius)
        col = colors[di % len(colors)]
        cv2.arrowedLine(img, (cx, cy), (ex, ey), col, 1, tipLength=0.14, line_type=cv2.LINE_AA)
        tx = int(np.clip(cx + dx * (radius + 11) - 9, 2, w - 26))
        ty = int(np.clip(cy + dy * (radius + 11) + 4, 11, h - 3))
        cv2.putText(img, "D{}".format(di + 1), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.putText(img, "D{}".format(di + 1), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.34, col, 1, cv2.LINE_AA)

    cv2.circle(img, (cx, cy), 3, (255, 255, 255), -1)
    cv2.circle(img, (cx, cy), 5, (0, 0, 0), 1)
    hud = "H {:03.0f}deg | step {}".format(float(heading_deg) % 360.0, int(step) + 1)
    cv2.rectangle(img, (0, 0), (w, 16), (0, 0, 0), -1)
    cv2.putText(img, hud, (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)
    return img


# --------------------------------------------------------------------------- #
# answer parsing
# --------------------------------------------------------------------------- #

_JSON_RE = re.compile(r"\{[^{}]*\"choice\"[^{}]*\}", re.IGNORECASE | re.DOTALL)
_DL_RE = re.compile(r"\bD\s*([1-8])\s*[-_/,\s]?\s*L\s*([0-3])\b", re.IGNORECASE)
_DL_LOOSE_RE = re.compile(r"\bD\s*([1-8])\b[^A-Z0-9]{0,12}\bL\s*([0-3])\b", re.IGNORECASE)
_CHOICE_RE = re.compile(r"\"?choice\"?\s*[:=]\s*\"?([A-Za-z0-9\-_/ ]{1,16})", re.IGNORECASE)




def _is_explicit_stop(raw: str) -> bool:
    """Return True only when the answer itself is STOP, not prose mentioning it."""
    stripped = raw.strip().strip("*`_ ")
    if re.fullmatch(r"(?i)stop[.!]?", stripped):
        return True
    if re.search(r"(?i)\b(?:final\s+answer|answer|choice|decision|action)\b\s*[:=]?\s*[\"']?STOP\b", raw):
        return True
    lines = [ln.strip().strip("*`_ ") for ln in raw.splitlines() if ln.strip()]
    if lines and re.fullmatch(r"(?i)stop[.!]?", lines[-1]):
        return True
    return False

def parse_choice(text: str, num_directions: int = 8,
                 allow_zero: bool = False) -> Tuple[Optional[str], str]:
    """Extract a candidate id from an arbitrary model answer.

    Returns ``(choice, method)`` where ``choice`` is ``"D3-L2"``, ``"STOP"`` or
    ``None``.  The parser is intentionally forgiving because the three providers
    wrap JSON differently (fences, thinking text, double quotes).
    """
    if not text:
        return None, "empty"
    raw = str(text).strip()

    # 1) explicit JSON object
    for m in _JSON_RE.finditer(raw):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        val = str(obj.get("choice", "")).strip()
        norm = _normalise_choice(val, num_directions, allow_zero)
        if norm:
            return norm, "json"

    # 2) choice: ... (no valid surrounding JSON)
    for m in _CHOICE_RE.finditer(raw):
        norm = _normalise_choice(m.group(1), num_directions, allow_zero)
        if norm:
            return norm, "choice_field"

    # 3) explicit STOP answer only.  A bare "stop" inside free-form reasoning
    # ("move D8-L2, then stop next turn") is NOT an answer; Qwen in particular
    # writes long prose and used to be parsed as STOP here.
    if _is_explicit_stop(raw):
        return STOP_ID, "stop_keyword"

    # 4) Dx-Ly anywhere (tight, then loose)
    m = _DL_RE.search(raw) or _DL_LOOSE_RE.search(raw)
    if m:
        di, li = int(m.group(1)), int(m.group(2))
        if 1 <= di <= num_directions and (allow_zero or li >= 1):
            return "D{}-L{}".format(di, li), "regex"

    # 4b) free-form STOP mention with no candidate id present
    if re.search(r"\bSTOP\b", raw, re.IGNORECASE):
        return STOP_ID, "stop_keyword"

    # 5) last resort: a bare Dx, paired with L2
    m = re.search(r"\bD\s*([1-8])\b", raw, re.IGNORECASE)
    if m and 1 <= int(m.group(1)) <= num_directions:
        return "D{}-L2".format(int(m.group(1))), "bare_direction"

    return None, "unparsed"


def parse_altitude(text: str, default: str = "A0") -> Tuple[str, str]:
    """Extract the optional altitude action (``A0``/``A1``/``A2``) from an answer.

    This is only used when ``--vlm_altitude_mode vlm``.  The altitude field is
    optional in the output contract, so a missing field defaults to ``A0``
    (hold), which keeps backward compatibility with horizontal-only answers.
    """
    if not text:
        return default, "empty"
    raw = str(text).strip()

    # 1) JSON object with an explicit altitude field
    for m in _JSON_RE.finditer(raw):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        val = str(obj.get("altitude", "")).strip()
        norm = _normalise_altitude(val)
        if norm:
            return norm, "json"

    # 2) altitude: ... without valid JSON
    for m in re.finditer(r'"??altitude"??\s*[:=]\s*"??(A\s*[0-2]|hold|descend|ascend|climb)"??',
                         raw, re.IGNORECASE):
        norm = _normalise_altitude(m.group(1))
        if norm:
            return norm, "altitude_field"

    # 3) A0/A1/A2 anywhere (also catches a combined D3-L2-A1 suffix)
    m = re.search(r"\bA\s*([0-2])\b", raw, re.IGNORECASE)
    if m:
        return "A{}".format(int(m.group(1))), "regex"

    # 4) natural-language aliases
    low = raw.lower()
    if "descend" in low or "zoom in" in low:
        return "A1", "keyword"
    if "ascend" in low or "climb" in low or "zoom out" in low:
        return "A2", "keyword"
    return default, "default"


def _normalise_altitude(value: str) -> Optional[str]:
    v = str(value).strip().strip('"\'`*.,;')
    if not v:
        return None
    m = re.fullmatch(r"(?i)A\s*([0-2])", v)
    if m:
        return "A{}".format(int(m.group(1)))
    low = v.lower()
    if low in ("hold", "hold-altitude", "keep", "same"):
        return "A0"
    if "descend" in low or "down" in low or "zoom in" in low or "closer" in low:
        return "A1"
    if "ascend" in low or "climb" in low or "up" in low or "zoom out" in low or "wider" in low:
        return "A2"
    return None


def _normalise_choice(value: str, num_directions: int = 8,
                      allow_zero: bool = False) -> Optional[str]:
    v = str(value).strip().strip('"\'`*.,;')
    if not v:
        return None
    if re.fullmatch(r"(?i)stop", v):
        return STOP_ID
    m = re.fullmatch(r"(?i)D\s*([1-8])\s*[-_/,\s]?\s*L\s*([0-3])(?:\s*[-_/,\s]?\s*A\s*[0-2])?", v)
    if m and 1 <= int(m.group(1)) <= num_directions and (allow_zero or int(m.group(2)) >= 1):
        return "D{}-L{}".format(int(m.group(1)), int(m.group(2)))
    m = re.fullmatch(r"(?i)([1-8])\s*[-_/,\s]?\s*([0-3])", v)
    if m and 1 <= int(m.group(1)) <= num_directions and (allow_zero or int(m.group(2)) >= 1):
        return "D{}-L{}".format(int(m.group(1)), int(m.group(2)))
    return None


def text_only_messages(messages: Sequence[dict]) -> List[dict]:
    """Copy of ``messages`` with images replaced by placeholders (for JSON logs)."""
    out: List[dict] = []
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str):
            out.append({"role": msg.get("role"), "content": content})
            continue
        parts = []
        for part in content or []:
            if part.get("type") == "image_url":
                parts.append({"type": "image_url", "image_url": {"url": "<image/jpeg base64 omitted>"}})
            else:
                parts.append(dict(part))
        out.append({"role": msg.get("role"), "content": parts})
    return out
