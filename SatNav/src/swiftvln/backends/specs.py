"""Dependency-free static semantics for supported navigation backends."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EnvironmentSpec:
    """Static backend semantics safe to use without importing a simulator."""

    name: str
    forward_step_m: float
    turn_angle_deg: float
    prompt_template: str
    config_argument: str
    supports_map_memory: bool = False
    reports_trajectory_types: bool = False
    action_symbols: tuple[str, ...] = ("STOP", "↑", "←", "→")

    @property
    def action_map(self) -> dict[int, str]:
        return dict(enumerate(self.action_symbols))

    @property
    def forward_distance_label(self) -> str:
        return f"{self.forward_step_m:g}m"

    def format_prompt(self, instruction: str) -> str:
        return self.prompt_template.format(instruction=instruction)


HABITAT_SPEC = EnvironmentSpec(
    name="habitat",
    forward_step_m=0.25,
    turn_angle_deg=15.0,
    config_argument="habitat_config_path",
    prompt_template=(
        "You are an autonomous navigation assistant. Your task is to {instruction}. "
        "Based on your observations, output a sequence of actions using: "
        "↑ (forward 0.25m), ← (turn left), → (turn right), or STOP (when goal is reached). "
        "Output actions directly without explanation."
    ),
)

SATNAV_SPEC = EnvironmentSpec(
    name="satnav",
    forward_step_m=10.0,
    turn_angle_deg=15.0,
    config_argument="satnav_config",
    supports_map_memory=True,
    reports_trajectory_types=True,
    prompt_template=(
        "You are an autonomous navigation assistant. Your task is to {instruction}. "
        "Based on your observations, output a sequence of actions using: "
        "↑ (forward 10m), ← (turn left), → (turn right), or STOP (when goal is reached). "
        "Output actions directly without explanation."
    ),
)

#: Seven-action RemoteUAV variant: the four upstream actions plus a 50 m
#: forward stride and a +/-10 m footprint-edge channel.  The edge channel is
#: what lets the agent match the *size* of the goal footprint, which the four
#: discrete actions cannot do (see ``SatNav/trajnew/README.md``, "七动作上限").
#: Order matches the training data written by
#: ``SwiftVLN/output/make_trajnew_dataset.py --action-space 7``.
SATNAV7_SPEC = EnvironmentSpec(
    name="satnav7",
    forward_step_m=10.0,
    turn_angle_deg=15.0,
    config_argument="satnav_config",
    supports_map_memory=True,
    reports_trajectory_types=True,
    action_symbols=("STOP", "\u2191", "\u2190", "\u2192", "\u23e9", "\u21e7", "\u21e9"),
    prompt_template=(
        "You are an autonomous navigation assistant. Your task is to {instruction}. "
        "Based on your observations, output a sequence of actions using: "
        "\u2191 (forward 10m), \u23e9 (forward 50m), \u2190 (turn left 15 degrees), "
        "\u2192 (turn right 15 degrees), \u21e7 (ascend 10m: enlarge the view), "
        "\u21e9 (descend 10m: shrink the view), or STOP (when the view matches the goal). "
        "Output actions directly without explanation."
    ),
)

_ENVIRONMENT_SPECS = {
    HABITAT_SPEC.name: HABITAT_SPEC,
    SATNAV_SPEC.name: SATNAV_SPEC,
    SATNAV7_SPEC.name: SATNAV7_SPEC,
}


def get_environment_spec(name: str) -> EnvironmentSpec:
    normalized = str(name).strip().lower()
    try:
        return _ENVIRONMENT_SPECS[normalized]
    except KeyError as exc:
        supported = ", ".join(sorted(_ENVIRONMENT_SPECS))
        raise ValueError(
            f"Unknown env_type: {name}. Supported backends: {supported}."
        ) from exc
