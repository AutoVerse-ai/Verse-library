from enum import Enum, auto
from typing import List
import copy

# The vehicle brakes when a yellow or red light is less than BRAKE_DIST ahead, accelerates when the light
# turns green, and cruises again at CRUISE_SPEED. The intersection spans INTERSECTION_HALF_WIDTH on each
# side of the light; being inside it on red is unsafe.
BRAKE_DIST = 60
CRUISE_SPEED = 5
INTERSECTION_HALF_WIDTH = 5


class VehicleMode(Enum):
    Normal = auto()
    Brake = auto()
    Accel = auto()


class TLMode(Enum):
    GREEN = auto()
    YELLOW = auto()
    RED = auto()


class State:
    x: float
    y: float
    theta: float
    v: float
    agent_mode: VehicleMode

    def __init__(self, x, y, theta, v, agent_mode: VehicleMode):
        pass


class LightState:
    x: float
    y: float
    theta: float
    v: float
    timer: float
    signal_mode: TLMode

    def __init__(self, x, y, theta, v, timer, signal_mode: TLMode):
        pass


def decisionLogic(ego: State, others: List[LightState]):
    output = copy.deepcopy(ego)
    if ego.agent_mode == VehicleMode.Normal:
        if any(
            other.signal_mode != TLMode.GREEN and 0 < other.x - ego.x and other.x - ego.x < BRAKE_DIST
            for other in others
        ):
            output.agent_mode = VehicleMode.Brake
    if ego.agent_mode == VehicleMode.Brake:
        if all(other.signal_mode == TLMode.GREEN for other in others):
            output.agent_mode = VehicleMode.Accel
    if ego.agent_mode == VehicleMode.Accel:
        if ego.v >= CRUISE_SPEED:
            output.agent_mode = VehicleMode.Normal
    assert not any(
        other.signal_mode == TLMode.RED
        and other.x - INTERSECTION_HALF_WIDTH < ego.x
        and ego.x < other.x + INTERSECTION_HALF_WIDTH
        for other in others
    ), "Vehicle in the intersection on red"
    return output
