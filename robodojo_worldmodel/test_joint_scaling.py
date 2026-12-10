import json
import tempfile
import unittest
from pathlib import Path
import joint_scaling as j


class ProtocolTests(unittest.TestCase):
    def test_nested_and_disjoint(self):
        ids = ['e1', 'e2', 'e3', 'e4']
        order = j.evidence_order(ids, 2)
        self.assertEqual(set(order), set(ids))
        self.assertEqual(order[:1], order[:2][:1])
        with self.assertRaises(ValueError):
            j.validate_split(ids, ['e4'])

    def test_public_allowlist(self):
        frame = {'frame': 0, 'time_s': 0, 'robot_state': {'left_ee_pose': [1]},
                 'cameras': {'cam_head': {'intrinsic_matrix': [[1]], 'extrinsic_matrix': [[2]],
                                        'secret_object_pose': [999]}}, 'positions': [888]}
        packet = {'task': 't', 'objects': {'a': 'a'}, 'initial': frame,
                  'actions': [{'dt_s': .04, 'left_ee_pose': [1], 'secret': 777}],
                  'query_steps': [1], 'labels': 666}
        public = j.public_packet(packet)
        text = json.dumps(public)
        for sentinel in ['999', '888', '777', '666', 'secret', 'labels']:
            self.assertNotIn(sentinel, text)
        self.assertEqual(j.expand_actions(public['action_segments']),
                         [{'dt_s': .04, 'left_ee_pose': [1]}])

    def test_python_no_file_access(self):
        self.assertTrue(j.python_tool('def calculate(data):\n return 2+3', {})['valid'])
        self.assertFalse(j.python_tool('def calculate(data):\n return open("secret").read()', {})['valid'])
        self.assertFalse(j.python_tool('import os\ndef calculate(data):\n return os.getcwd()', {})['valid'])

    def test_python_allows_predictor_helper_names(self):
        result = j.python_tool('def _helper(x):\n return x+1\ndef calculate(data):\n return _helper(4)', {})
        self.assertEqual(result['result'], 5)

    def test_freeze_detects_mutation(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'x'; p.write_text('a')
            hashes = {str(p): j.sha(p)}
            j.check_hashes(hashes)
            p.write_text('b')
            with self.assertRaises(ValueError): j.check_hashes(hashes)

    def test_cost_separates_extraction(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, tokens in [('call_0', 100), ('heldout/t/extract', 900)]:
                p = root / name / 'model/calls/submit/metadata.json'
                p.parent.mkdir(parents=True)
                p.write_text(json.dumps({'usage': [{'input_tokens': tokens, 'output_tokens': 20}], 'seconds': 2}))
            result = j.version_cost(root)
            self.assertEqual(result['construction']['input_tokens'], 100)
            self.assertEqual(result['test_extraction']['input_tokens'], 900)

    def test_tool_replay_is_immutable(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'tool.json'
            response = {'python_code': 'def calculate(data):\n return data["x"]'}
            one = j.archived_tool(p, response, {'x': 3})
            two = j.archived_tool(p, response, {'x': 3})
            self.assertEqual(one, two)
            with self.assertRaises(ValueError): j.archived_tool(p, response, {'x': 4})

    def test_failed_attempt_cost_unknown_is_not_zero(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'call_0/model/calls/submit'
            p.mkdir(parents=True)
            (p/'error.json').write_text(json.dumps({'kind': 'timeout', 'seconds': 600}))
            result = j.version_cost(Path(d))['construction']
            self.assertEqual(result['attempts'], 1)
            self.assertEqual(result['seconds'], 600)
            self.assertEqual(result['unknown_usage_attempts'], 1)

    def test_budget_violation_retained_as_invalid(self):
        result = j.finish_version({'mode': 'python', 'submission': {}}, {})
        self.assertFalse(result['valid'])
        self.assertIn('budget', result['error'])

    def test_budget_invalid_cannot_enter_heldout_scoring(self):
        gate = j.evaluation_gate({'protocol_valid': False})
        self.assertFalse(gate['valid'])
        self.assertIsNone(j.evaluation_gate({'protocol_valid': True, 'valid': False}))


if __name__ == '__main__': unittest.main()
