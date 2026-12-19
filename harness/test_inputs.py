"""No model calls: verify authorized evidence, A1 3-axis dimensions, and single-call handling."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import agent_runner
import inputs
import make_harbor_tasks
import run_agent
import run_batch


class InputTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.task = self.root / 'task'
        (self.task / 'views').mkdir(parents=True)
        (self.task / 'parts_labeled').mkdir()
        self.meta = {
            'source_blend': '/secret/gt.blend',
            'parts': [
                {
                    'name': 'body',
                    'materials': ['secret_metal', 'anodized_alu', 'rubber_seal'],
                    'dims': [9.87, 1, 1],
                    'center': [99, 99, 99],
                },
                {
                    'name': 'handle',
                    'materials': ['secret_plastic'],
                    'dims': [0.005, 0.02, 0.3],
                },
            ],
        }
        (self.task / 'meta.json').write_text(json.dumps(self.meta), encoding='utf-8')
        for view in inputs.VIEWS:
            (self.task / 'views' / f'{view}.png').write_bytes(b'fixture')
        for part in self.meta['parts']:
            (self.task / 'parts_labeled' / f"{part['name']}.png").write_bytes(b'fixture')

    def test_both_settings_three_axis_dims_all_materials_and_no_visual_hint_leak(self):
        for track, image_count in [('A1', 3), ('A2', 5)]:
            desc, _ = inputs.build_input_desc(self.task, track, self.meta)
            public = inputs.public_meta(self.meta, track)
            serialized = json.dumps(public)
            self.assertNotIn('/secret/', serialized)
            self.assertNotIn('center', serialized)
            self.assertEqual(len(inputs.input_images(self.task, track, self.meta)), image_count)
            for hint in ('secret_metal', 'anodized_alu', 'rubber_seal', '9.87', '约 9.87 × 1.00 × 1.00 m', '约 0.005 × 0.02 × 0.30 m'):
                if track == 'A1':
                    self.assertIn(hint, desc)
                else:
                    self.assertNotIn(hint, desc)
            for field_val in ('secret_metal', 'rubber_seal', '9.87'):
                if track == 'A1':
                    self.assertIn(field_val, serialized)
                else:
                    self.assertNotIn(field_val, serialized)
            if track == 'A2':
                self.assertEqual(public['parts'], [{'name': 'body'}, {'name': 'handle'}])
        (self.task / 'parts_labeled' / 'body.png').unlink()
        with self.assertRaises(FileNotFoundError):
            inputs.input_images(self.task, 'A2', self.meta)

    def test_extract_code_supports_python_python3_py_and_plain_fences(self):
        self.assertEqual(run_agent.extract_code('text\n```python3\nimport bpy\nx = 3\n```\n'), 'import bpy\nx = 3')
        self.assertEqual(run_agent.extract_code('text\n```py\nimport bpy\nx = 2\n```\n'), 'import bpy\nx = 2')
        self.assertEqual(run_agent.extract_code('text\n```\nimport bpy\nx = 1\n```\n'), 'import bpy\nx = 1')

    def test_agent_workspace_is_sanitized(self):
        workspace = self.root / 'workspace'
        workspace.mkdir()
        with patch.object(agent_runner.tempfile, 'mkdtemp', return_value=str(workspace)), \
             patch.object(agent_runner, '_prepare_agent_homes', return_value={}), \
             patch.object(agent_runner, 'run_cli', return_value=1):
            agent_runner.run_task(str(self.task), 'gpt-test', 'A2', str(self.root / 'agent-out'))
        payload = (workspace / 'meta.json').read_text(encoding='utf-8') + (workspace / 'TASK.md').read_text(encoding='utf-8')
        self.assertNotIn('secret_metal', payload)
        self.assertNotIn('rubber_seal', payload)
        self.assertNotIn('9.87', payload)
        self.assertEqual(len(list((workspace / 'parts_labeled').glob('*.png'))), 2)

    def test_single_call_failure_has_no_model_retry_and_records_effective_effort(self):
        out = self.root / 'single-out'
        with patch.object(run_agent.client, 'chat', return_value=('```python\nraise ValueError()\n```', {}, {'latency_s': 0, 'effective_reasoning_effort': 'max'})) as chat, \
             patch.object(run_agent, 'run_blender', return_value=(False, 'error', 1, [])) as execute:
            self.assertFalse(run_agent.run_task(str(self.task), 'gpt-test', 'A2', str(out), reasoning_effort='max'))
        self.assertEqual(chat.call_count, 1)
        self.assertEqual(chat.call_args.kwargs['max_retries'], 8)
        self.assertEqual(chat.call_args.kwargs['max_tokens'], 65536)
        self.assertEqual(chat.call_args.kwargs['extra']['reasoning_effort'], 'max')
        messages = chat.call_args.args[1]
        self.assertEqual(len(messages), 1)
        self.assertEqual(len(messages[0]['content']), 6)
        self.assertEqual(execute.call_count, 1)
        self.assertNotIn('secret_metal', (out / 'prompt.md').read_text(encoding='utf-8'))
        log = json.loads((out / 'run_log.json').read_text(encoding='utf-8'))
        self.assertEqual(log['execution_track'], 'single-call')
        self.assertEqual(log['effective_reasoning_effort'], 'max')
        self.assertEqual(len(log['rounds']), 1)

        # Default GPT reasoning_effort=None still records effective_reasoning_effort='high' and artifact_sha256
        out_ok = self.root / 'single-ok'
        def ok_blender(script_path, workdir, timeout=300):
            Path(workdir, 'output.blend').write_bytes(b'valid-blend-bytes')
            return True, 'ok', 0, ['gen.py', 'output.blend']

        with patch.object(run_agent.client, 'chat', return_value=('```py\nimport bpy\n```', {}, {'latency_s': 0.2})), \
             patch.object(run_agent, 'run_blender', side_effect=ok_blender):
            self.assertTrue(run_agent.run_task(str(self.task), 'gpt-test', 'A1', str(out_ok)))
        ok_log = json.loads((out_ok / 'run_log.json').read_text(encoding='utf-8'))
        self.assertIsNone(ok_log['reasoning_effort'])
        self.assertEqual(ok_log['effective_reasoning_effort'], 'high')
        self.assertEqual(ok_log['artifact_sha256'], hashlib.sha256(b'valid-blend-bytes').hexdigest())

        with self.assertRaises(ValueError):
            run_agent.run_task(str(self.task), 'gpt-test', 'A1', str(out), rounds=2)

    def test_single_call_rejects_empty_comment_only_or_invalid_syntax_without_running_blender(self):
        for idx, response in enumerate([
            '',
            '```python\n# comment only\n```',
            '```python\n"""docstring only"""\n```',
            '```python\ndef broken(:\n```',
        ]):
            out_case = self.root / f'non-exec-{idx}'
            (out_case / 'parts').mkdir(parents=True)
            (out_case / 'parts' / 'prior.png').write_bytes(b'prior')
            with patch.object(run_agent.client, 'chat', return_value=(response, {}, {'latency_s': 0.1})), \
                 patch.object(run_agent, 'run_blender') as execute:
                self.assertFalse(run_agent.run_task(str(self.task), 'gpt-test', 'A1', str(out_case)))
            execute.assert_not_called()
            self.assertFalse((out_case / 'parts').exists())
            log = json.loads((out_case / 'run_log.json').read_text(encoding='utf-8'))
            self.assertFalse(log['success'])
            self.assertFalse(log['rounds'][0]['exec_ok'])

    def test_batch_does_not_regenerate_single_call_failure(self):
        job = {'task': str(self.task), 'model': 'gpt-test', 'track': 'A2',
               'mode': 'single-call', 'out': str(self.root / 'batch-out')}
        with patch('time.sleep'), patch.object(run_batch.run_agent, 'run_task', return_value=False) as execute:
            result = run_batch.run_one(job, rounds=1, max_attempts=4)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(result['status'], 'failed')

    def test_harbor_visual_instruction_and_evaluator_dependency(self):
        text = make_harbor_tasks.build_instruction(str(self.task), 'a2', self.meta)
        self.assertNotIn('secret_metal', text)
        self.assertNotIn('9.87', text)
        self.assertEqual(
            make_harbor_tasks.EVAL_LIB_FILES,
            ("run_eval.py", "alignment.py", "geometry.py",
             "materials.py", "headline.py", "export_glb.py", "evaluation_protocol.py"),
        )


if __name__ == '__main__':
    unittest.main()
