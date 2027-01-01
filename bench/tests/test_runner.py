"""What a run of the tracer is said to cost, on commands whose cost is known."""
from __future__ import annotations

import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from inkvec_bench import runner  # noqa: E402

CAN_MEASURE = hasattr(os, "wait4")


def python(code: str, timeout: float = 60) -> runner.Cost:
    return runner.run([sys.executable, "-I", "-S", "-c", code], timeout)


class RunnerTests(unittest.TestCase):
    def test_exit_status_and_last_words(self):
        cost = python("import sys; sys.stderr.write('x' * 1000 + 'why'); sys.exit(3)")
        self.assertEqual(cost.code, 3)
        self.assertEqual(len(cost.stderr), 300)
        self.assertTrue(cost.stderr.endswith("why"))
        self.assertEqual(python("").code, 0)

    def test_a_command_past_its_time_is_stopped(self):
        cost = python("import time; time.sleep(60)", timeout=0.3)
        self.assertIsNone(cost.code)
        self.assertLess(cost.wall, 30)

    @unittest.skipUnless(CAN_MEASURE, "no os.wait4 here")
    def test_sleeping_costs_no_cpu_and_working_does(self):
        slept = python("import time; time.sleep(0.5)")
        worked = python("import time\nt = time.process_time()\n"
                        "while time.process_time() - t < 0.5: pass")
        self.assertGreater(slept.wall, 0.5)
        self.assertLess(slept.cpu, 0.4)
        self.assertGreater(worked.cpu, 0.5)
        self.assertEqual(worked.seconds, worked.cpu)

    @unittest.skipUnless(CAN_MEASURE, "no os.wait4 here")
    def test_peak_memory_is_the_commands_own_and_not_its_callers(self):
        held = bytearray(os.urandom(1 << 20) * 200)         # 200 MB in this process
        small = python("")
        large = python("b = bytearray(150 << 20)\nb[::4096] = b'x' * len(b[::4096])")
        self.assertLess(small.peak_mb, 60)
        self.assertGreater(large.peak_mb, 150)
        del held


if __name__ == "__main__":
    unittest.main()
