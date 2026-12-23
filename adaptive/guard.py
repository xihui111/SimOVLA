"""Short prefixes with selective extension during confirmed transport."""
from dataclasses import dataclass
from scheduler import Prefix, Rules


@dataclass(frozen=True)
class GuardRules:
    short: int = 8
    long: int = 16
    drift: float = 0.003  # metres, relative to the start of this action chunk
    confirm: int = 2

    def __post_init__(self):
        if not (1 <= self.short < self.long <= 50 and 0 < self.drift < 0.08
                and 1 <= self.confirm <= self.short):
            raise ValueError("invalid guard parameters")


class Guard:
    """T commits to the selected prefix. G can revoke only the extension."""
    def __init__(self, arm, rules=GuardRules(), phases=Rules()):
        if arm not in ("G", "T"):
            raise ValueError("unknown arm")
        self.arm, self.rules, self.phases = arm, rules, phases

    def start(self, phase, before, grip):
        self.start_state = before
        self.hits = 0
        self.peak_z = before.z
        self.extend = (phase == "carry" and before.z >= self.phases.near_out
                       and self.phases.empty_width < before.width < self.phases.open_width
                       and len(grip) >= self.rules.long
                       and all(g > 0 for g in grip[:self.rules.long]))
        return Prefix(self.rules.long if self.extend else self.rules.short, False)

    def observe(self, after, sent, end_reason):
        if not self.extend or end_reason is not None:
            return end_reason, None
        self.peak_z = max(self.peak_z, after.z)
        drift = abs(after.width - self.start_state.width) >= self.rules.drift
        self.hits = self.hits + 1 if drift else 0
        if sent < self.rules.short:
            return None, None
        signal = None
        if self.hits >= self.rules.confirm:
            signal = "carry_width"
        elif self.peak_z - after.z >= self.phases.lift:
            signal = "carry_descent"
        return (signal if self.arm == "G" else None), signal
