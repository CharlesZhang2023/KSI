import json
import os
import unittest
from unittest.mock import patch

from ksi.benchmarks.arc_session import ArcSessionEvaluator
from ksi.models import TaskSpec
from ksi.runtime.container_host import SilentAgentRuntimeError, _complete_arc_trials, _finalize_runner_result
from ksi.tokens import TokenUsage


def trial(x, index=0):
    return [
        dict(
            type="tool_call", tool_name="arc_set_output_grid", tool_input={"grid": [[x]]}, tool_output='{"status":"ok"}'
        ),
        dict(
            type="tool_call",
            tool_name="arc_submit_trial",
            tool_input={},
            tool_output=json.dumps({"status": "ok", "test_index": index}),
        ),
    ]


class CompletedTrials(unittest.TestCase):
    def setUp(self):
        self.task = TaskSpec(
            id="test", metadata={"task_source": "arc", "arc_test_pairs": [{"input": [[2]], "output": [[1]]}]}
        )

    def finish(self, trace, error="400 The request could not be completed."):
        return _finalize_runner_result(
            dict(
                runtime_meta={"status": "error", "error": error}, tool_trace=trace, output="", token_usage=TokenUsage()
            ),
            generation=2,
            agent_id="a",
            task=self.task,
            trace_dir="",
        )

    @patch.dict(os.environ, KSI_SCORE_COMPLETE_ARC_TRIALS="1")
    def test_blind_scoring(self):
        for x in [0, 1]:
            r = self.finish(trial(0) + trial(x))
            self.assertTrue(r.runtime_meta["arc_recovered_trials"])
            self.assertEqual(r.runtime_meta["status"], "error")
            score = ArcSessionEvaluator().evaluate(
                task=self.task, model_output="", runtime_meta=r.runtime_meta, tool_trace=r.tool_trace
            )
            self.assertEqual(score["native_score"], x)

    @patch("ksi.runtime.container_host.append_trace_event")
    def test_reject_other_cases(self, _):
        with patch.dict(os.environ, KSI_SCORE_COMPLETE_ARC_TRIALS="0"), self.assertRaises(SilentAgentRuntimeError):
            self.finish(trial(1) * 2)
        with patch.dict(os.environ, KSI_SCORE_COMPLETE_ARC_TRIALS="1"):
            for trace in [[], trial(1), trial(1) * 3, trial(1) + trial(0)[1:]]:
                with self.assertRaises(SilentAgentRuntimeError):
                    self.finish(trace)
            with self.assertRaises(SilentAgentRuntimeError):
                self.finish(trial(1) * 2, "invalid prompt")
            self.task.metadata["task_source"] = "other"
            with self.assertRaises(SilentAgentRuntimeError):
                self.finish(trial(1) * 2)

    def test_multiple_inputs(self):
        self.task.metadata["arc_test_pairs"] *= 2
        self.assertFalse(_complete_arc_trials(self.task, trial(0) * 2))
        step = dict(
            type="tool_call",
            tool_name="arc_next_test_input",
            tool_input={},
            tool_output='{"status":"ok","current_test_index":1}',
        )
        self.assertTrue(_complete_arc_trials(self.task, trial(0) * 2 + [step] + trial(1, 1) * 2))
