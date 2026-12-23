"""Causal scheduler for LIBERO Object 0. All distances below are in metres."""
from dataclasses import dataclass
from math import isfinite


@dataclass(frozen=True)
class Rules:
    free: int = 40
    approach: int = 12
    grasp: int = 5
    carry: int = 25
    place: int = 5
    settle: int = 10
    flip_window: int = 12
    flip_trigger: int = 3
    near_in: float = 0.130
    near_out: float = 0.165
    lift: float = 0.045
    open_width: float = 0.071
    empty_width: float = 0.012
    width_loss: float = 0.012
    confirm: int = 2
    lookahead: int = 12
    timeout_s: float = 15.0

    def __post_init__(self):
        if not (1 <= self.grasp <= self.approach <= self.carry <= self.free <= 50 and
                1 <= self.place <= self.settle <= self.approach and 2 <= self.confirm <= self.grasp and
                1 <= self.flip_trigger < self.flip_window and
                1 <= self.lookahead <= 50 and 0 < self.empty_width < self.open_width and
                self.near_in < self.near_out and min(self.timeout_s, self.width_loss, self.lift) > 0):
            raise ValueError("inconsistent scheduler thresholds")


@dataclass(frozen=True)
class Feedback:
    z: float
    width: float

    def __post_init__(self):
        if not (isfinite(self.z) and isfinite(self.width) and 0 <= self.width <= 0.10):
            raise ValueError("invalid proprioception")


@dataclass(frozen=True)
class Request:
    task: int
    episode: str
    plan: int
    observation: int
    state: Feedback


def reject_reason(request, current, elapsed_s, rules, *, protected=False, done=False):
    if protected:
        return "protection"
    if done:
        return "terminal"
    if request != current:
        return "stale"
    if not 0 <= elapsed_s <= rules.timeout_s:
        return "timeout"
    return None


class Scheduler:
    """One instance per episode. Only accepted actions advance the filters."""
    def __init__(self, rules=Rules()):
        self.r = rules
        self.near = self.closing = self.carrying = self.lost = False
        self.lift_hits = self.loss_hits = 0
        self.start_z = self.held_width = 0.0
        self.grip_signs = []

    def phase(self, feedback, predicted_grip):
        # Look only at commands in the already returned chunk, never future observations.
        window = predicted_grip[:self.r.lookahead]
        # Let a single prediction run a little longer during command chatter.
        # Prefix never extends an in-flight plan. Width alerts still preempt.
        if sum(a*b < 0 for a,b in zip(self.grip_signs,self.grip_signs[1:])) >= self.r.flip_trigger:
            return "settle"
        if self.closing:
            if any(x < 0 for x in window):
                return "place"
            if self.lost:
                return "approach"  # avoid repeated 5-step retries on the same empty closure
            return "carry" if self.carrying else "grasp"
        if feedback.width < self.r.open_width:
            return "place" if predicted_grip[0] < 0 else "grasp"
        if predicted_grip[0] > 0:
            return "grasp"
        if self.near or feedback.z <= self.r.near_in or any(x > 0 for x in window):
            return "approach"
        return "free"

    def accepted(self, before, grip, after):
        r = self.r
        self.grip_signs.append((grip > 0) - (grip < 0))
        self.grip_signs = self.grip_signs[-r.flip_window:]
        self.near = after.z < r.near_out if self.near else after.z <= r.near_in
        if grip < 0:
            self.closing = self.carrying = self.lost = False
            self.lift_hits = self.loss_hits = 0
            return None
        if grip > 0 and not self.closing:
            self.closing, self.start_z = True, before.z
        if not self.closing or self.lost:
            return None
        empty = after.width <= r.empty_width
        changed = self.carrying and abs(after.width - self.held_width) >= r.width_loss
        self.loss_hits = self.loss_hits + 1 if empty or changed else 0
        if self.loss_hits >= r.confirm:
            self.lost = True
            return "width_shift" if self.carrying else "empty_closure"
        lifted = after.z - self.start_z >= r.lift and r.empty_width < after.width < r.open_width
        self.lift_hits = self.lift_hits + 1 if lifted else 0
        if not self.carrying and self.lift_hits >= r.confirm:
            self.carrying, self.held_width = True, after.width
        return None


@dataclass
class Prefix:
    planned: int
    adaptive: bool
    sent: int = 0

    @classmethod
    def for_arm(cls, arm, fixed_h, phase_h):
        # S and C share the phase at dispatch. Only C may shorten later.
        if arm in ("S", "C"):
            return cls(phase_h, arm == "C")
        if arm not in ("A", "B", "D") or fixed_h is None:
            raise ValueError("unknown or unconfigured arm")
        return cls(fixed_h, False)

    def __post_init__(self):
        if not 1 <= self.planned <= 50:
            raise ValueError("bad prefix")
        self.limit = self.planned

    def before_send(self, phase_limit, *, protected=False, done=False):
        if protected:
            return "protection"
        if done:
            return "terminal"
        if self.adaptive:
            self.limit = min(self.limit, phase_limit)
        if self.sent >= self.limit:
            return "phase_cap" if self.limit < self.planned else "prefix"
        return None

    def accepted(self, event, *, terminal=False):
        if self.sent >= self.limit:
            raise RuntimeError("attempted to reuse expired command")
        self.sent += 1
        if terminal:
            return "terminal"
        if self.adaptive and event:
            return event
        if self.sent == self.limit:
            return "phase_cap" if self.limit < self.planned else "prefix"
        return None
