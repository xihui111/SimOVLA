"""Focused CPU regression tests for the frozen execution rules."""
import unittest
from dataclasses import replace
from guard import Guard, GuardRules
from scheduler import Feedback, Prefix, Request, Rules, Scheduler, reject_reason


class Scheduling(unittest.TestCase):
    def setUp(self):
        self.s = Scheduler()
        self.far = Feedback(.22, .079)
        self.low = Feedback(.09, .079)
        self.hold = Feedback(.15, .045)

    def test_hysteresis(self):
        s = self.s
        s.accepted(self.far, -1, self.low)
        middle = Feedback(.145, .078)
        self.assertEqual(s.phase(middle, [-1]), "approach")
        s.accepted(middle, -1, self.far)
        self.assertEqual(s.phase(middle, [-1]), "free")

    def test_planned_grip_window(self):
        self.assertEqual(self.s.phase(self.far, [-1]*12+[1]), "free")
        self.assertEqual(self.s.phase(self.far, [-1]*11+[1]), "approach")
        self.assertEqual(self.s.phase(self.far, [1]), "grasp")

    def test_lift_two_steps_then_release(self):
        s = self.s
        s.accepted(self.low, 1, self.hold)
        self.assertEqual(s.phase(self.hold, [1]), "grasp")
        s.accepted(self.hold, 1, self.hold)
        self.assertEqual(s.phase(self.hold, [1]), "carry")
        self.assertEqual(s.phase(self.hold, [1, -1]), "place")
        s.accepted(self.hold, -1, self.far)
        self.assertFalse(s.carrying)

    def test_single_sample_does_not_interrupt(self):
        gap = Feedback(.11, .008)
        for state in (gap, self.hold, gap):
            self.assertIsNone(self.s.accepted(self.low, 1, state))
        self.assertEqual(self.s.accepted(gap, 1, gap), "empty_closure")
        self.assertIsNone(self.s.accepted(gap, 1, gap))

    def test_width_shift_latches(self):
        for x in (self.low, self.hold):
            self.s.accepted(x, 1, self.hold)
        shifted = Feedback(.17, .03)
        self.assertIsNone(self.s.accepted(self.hold, 1, shifted))
        self.assertEqual(self.s.accepted(shifted, 1, shifted), "width_shift")
        self.assertIsNone(self.s.accepted(shifted, 1, shifted))

    def test_cap_before_dispatch(self):
        p = Prefix(40, True)
        for _ in range(14):
            self.assertIsNone(p.accepted(None))
        self.assertEqual(p.before_send(12), "phase_cap")
        self.assertEqual(p.sent, 14)
        with self.assertRaises(RuntimeError):
            p.accepted(None)

    def test_cap_never_expands(self):
        p = Prefix(40, True)
        p.before_send(5)
        for _ in range(4):
            self.assertIsNone(p.accepted(None))
            self.assertIsNone(p.before_send(40))
        self.assertEqual(p.accepted(None), "phase_cap")

    def test_baseline_ignores_events(self):
        p = Prefix(50, False)
        for _ in range(49):
            self.assertIsNone(p.before_send(5))
            self.assertIsNone(p.accepted("empty_closure"))
        self.assertEqual(p.accepted(None), "prefix")

    def test_soft_interrupt(self):
        self.assertEqual(Prefix(5, True).accepted("width_shift"), "width_shift")

    def test_stage_only_uses_same_h_without_early_replan(self):
        s = Prefix.for_arm("S",None,40)
        c = Prefix.for_arm("C",None,40)
        self.assertEqual(c.planned, s.planned)
        self.assertIsNone(s.accepted("empty_closure"))
        self.assertEqual(c.accepted("empty_closure"),"empty_closure")
        s.before_send(5)
        self.assertEqual(s.limit,40)
        self.assertEqual(Prefix.for_arm("B",8,40).planned,8)

    def test_grip_flips_expire_and_cannot_extend_current_plan(self):
        for command in (1,-1,1,-1):
            self.s.accepted(self.low, command, self.low)
        self.assertEqual(self.s.phase(self.low, [1]), "settle")
        p = Prefix(5, True)
        p.before_send(self.s.r.settle)
        self.assertEqual(p.limit, 5)
        for _ in range(12):
            self.s.accepted(self.low, -1, self.low)
        self.assertEqual(self.s.phase(self.low, [1]), "grasp")

    def test_safety_priority(self):
        p = Prefix(5, True)
        self.assertEqual(p.before_send(5, protected=True, done=True), "protection")
        self.assertEqual(p.before_send(5, done=True), "terminal")
        self.assertEqual(p.sent, 0)
        self.assertEqual(p.accepted("width_shift", terminal=True), "terminal")

    def test_plan_id_timeout_and_state_guard(self):
        req = Request(0, "case", 1, 0, self.far)
        for field, value in (("episode","a"), ("observation",1), ("plan",2),
                             ("state",self.low), ("task",1)):
            self.assertEqual(reject_reason(req, replace(req, **{field:value}), .1, Rules()), "stale")
        self.assertEqual(reject_reason(req, req, 16, Rules()), "timeout")
        self.assertIsNone(reject_reason(req, req, 0.1, Rules()))

    def test_invalid_sensors(self):
        for z,w in ((.1, float("nan")), (float("inf"),.08), (.1,.12)):
            with self.assertRaises(ValueError):
                Feedback(z,w)

    def test_limits(self):
        for kw in (dict(free=51), dict(grasp=0), dict(near_in=.2)):
            with self.assertRaises(ValueError):
                Rules(**kw)


def write(path, obj):
    path.write_text(json.dumps(obj)+"\n")


class GuardTest(unittest.TestCase):
    start = Feedback(.25,.05)

    def test_short_by_default(self):
        g = Guard("G")
        for phase,state,signs in [("grasp",self.start,[1]*16),
                                ("carry",Feedback(.14,.05),[1]*16),
                                ("carry",Feedback(.25,.005),[1]*16),
                                ("carry",self.start,[1]*15+[-1])]:
            self.assertEqual(g.start(phase,state,signs).planned,8)
        self.assertEqual(g.start("carry",self.start,[1]*16).planned,16)
        with self.assertRaises(ValueError):
            GuardRules(long=7)

    def test_confirm_and_floor(self):
        for a in "TG":
            g=Guard(a)
            g.start("carry",self.start,[1]*16)
            bad=Feedback(.25,.04)
            for k in range(1,8):
                self.assertEqual(g.observe(bad,k,None),(None,None))
            self.assertEqual(g.observe(bad,8,None),
                             ("carry_width" if a=="G" else None,"carry_width"))
            g.start("carry",self.start,[1]*16)
            self.assertEqual(g.observe(bad,8,None),(None,None))
            self.assertEqual(g.observe(self.start,9,None),(None,None))

    def test_descent_from_peak_and_terminal_priority(self):
        g=Guard("G")
        g.start("carry",self.start,[1]*16)
        g.observe(Feedback(.30,.05),4,None)
        self.assertEqual(g.observe(self.start,8,None),("carry_descent","carry_descent"))
        self.assertEqual(g.observe(self.start,9,"terminal"),("terminal",None))
        self.assertEqual(g.observe(self.start,16,"prefix"),("prefix",None))


if __name__ == "__main__":
    unittest.main()
