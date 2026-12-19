"""Offline protocol regressions: budgets, artifact verification, lifecycle, and cache checks."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import agent_runner
import client
import protocol
import run_agent
import run_batch


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def _make_task(self, name='task'):
        task = self.root / name
        (task / 'views').mkdir(parents=True)
        for view in ('front', 'side', 'top'):
            (task / 'views' / f'{view}.png').write_bytes(b'fixture')
        (task / 'meta.json').write_text(json.dumps({'parts': [{'name': 'body'}]}), encoding='utf-8')
        return task

    def test_failed_requests_retry_identical_prompt_eight_times(self):
        error = HTTPError('https://example.test', 429, 'busy', {}, io.BytesIO(b'private'))
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test-placeholder'}, clear=True), \
             patch.object(client.urllib.request, 'urlopen', side_effect=error) as request, \
             patch.object(client.time, 'sleep') as sleep:
            with self.assertRaisesRegex(RuntimeError, '9 attempts'):
                client.chat('gpt-test', [{'role': 'user', 'content': 'same input'}])
        self.assertEqual(request.call_count, 9)
        self.assertEqual(sleep.call_count, 8)
        self.assertEqual(len({call.args[0].data for call in request.call_args_list}), 1)
        self.assertEqual([c.args[0] for c in sleep.call_args_list], [5, 10, 20, 40, 60, 60, 60, 60])

    def test_unsupported_reasoning_does_not_silently_change_condition(self):
        error = HTTPError('https://example.test', 400, 'unsupported', {}, io.BytesIO(b'private'))
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test-placeholder'}, clear=True), \
             patch.object(client.urllib.request, 'urlopen', side_effect=error) as request:
            with self.assertRaisesRegex(RuntimeError, '^HTTP 400$'):
                client.chat('gpt-test', [], extra={'reasoning_effort': 'max'})
        self.assertEqual(request.call_count, 1)

    def test_task_initialization_consumes_wall_budget(self):
        task = self._make_task('task')
        with patch.object(agent_runner, '_prepare_agent_homes', return_value={}), \
             patch.object(agent_runner, 'run_cli', return_value=1) as execute, \
             patch.object(agent_runner.time, 'monotonic', side_effect=[100, 120, 125, 126]):
            self.assertFalse(agent_runner.run_task(str(task), 'test-model', 'A1', str(self.root / 'out'), timeout=60))
        self.assertEqual(execute.call_args.args[4], 40)
        log = json.loads((self.root / 'out' / 'run_log.json').read_text(encoding='utf-8'))
        self.assertEqual(log['wall_s'], 26)
        self.assertIsNone(log['total_tokens'])
        self.assertFalse(log['protocol_verified'])
        self.assertFalse(log['cli_completed'])
        self.assertEqual(len(log['run_id']), 32)

    def test_parallel_preview_claims_share_one_cap(self):
        protocol.write_contract(self.root, 'test', ['body'], protocol.condition(visual_rounds=3))

        def claim(_):
            try:
                return protocol.claim_preview(self.root)
            except RuntimeError:
                return None

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(claim, range(12)))
        self.assertEqual(sorted(x for x in results if x is not None), [1, 2, 3])

    def test_workflow_switches_and_skill_copy(self):
        with self.assertRaises(ValueError):
            protocol.condition('full-skill', 3, 2)
        with self.assertRaises(ValueError):
            protocol.condition('full-skill')
        config = protocol.condition('plan-review')
        self.assertFalse(config['parallel_builders'])
        self.assertTrue(config['fresh_review'])
        contract = protocol.write_contract(self.root, 'test', ['body'], config, model='test-model')
        self.assertEqual(contract['skill_sha256'], protocol.skill_sha256())
        self.assertTrue((self.root / 'partground-multi-agent' / 'scripts' / 'check_plan.py').is_file())
        instruction = protocol.workflow_instruction(config)
        self.assertIn('并行 builders：禁用', instruction)
        self.assertIn('Fresh reviewer：启用', instruction)

    def test_batch_never_restarts_failed_agent_budget(self):
        job = {'task': str(self.root / 'task'), 'model': 'test-model', 'track': 'A1',
               'out': str(self.root / 'out'), 'visual_rounds': 3}
        with patch('time.sleep'), patch.object(run_batch.subprocess, 'run',
             return_value=SimpleNamespace(returncode=1, stdout='FAILED', stderr='')) as execute:
            result = run_batch.run_one(job, rounds=1, max_attempts=4)
        self.assertEqual(execute.call_count, 1)
        self.assertEqual(result['job_attempts'], 1)
        args = execute.call_args.args[0]
        self.assertEqual(args[args.index('--visual-rounds') + 1], '3')

    def test_cli_timeout_is_bounded(self):
        with self.assertRaises(subprocess.TimeoutExpired):
            agent_runner._run_cli_process([sys.executable, '-c', 'import time; time.sleep(2)'],
                                          timeout=0.03, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    def test_single_call_has_separate_api_and_blender_slots(self):
        class StageSlot:
            active = False

            def __enter__(self):
                self.active = True

            def __exit__(self, *_):
                self.active = False

        api, blender = StageSlot(), StageSlot()
        task = self._make_task('task')

        def request(*args, **kwargs):
            self.assertTrue(api.active)
            self.assertFalse(blender.active)
            return 'raise ValueError()', {}, {'latency_s': 0}

        def execute(*args, **kwargs):
            self.assertFalse(api.active)
            self.assertTrue(blender.active)
            return False, 'fixture failure', 1, []

        with patch.object(run_agent.client, 'chat', side_effect=request), \
             patch.object(run_agent, 'run_blender', side_effect=execute):
            self.assertFalse(run_agent.run_task(str(task), 'test-model', 'A1', str(self.root / 'out'),
                                                api_semaphore=api, blender_semaphore=blender))
        self.assertFalse(api.active)
        self.assertFalse(blender.active)
        log = json.loads((self.root / 'out' / 'run_log.json').read_text(encoding='utf-8'))
        self.assertEqual(log['wall_s'], log['total_s'])

    def test_batch_forwards_single_call_stage_slots(self):
        api, blender = object(), object()
        job = {'task': str(self.root / 'task'), 'model': 'test-model', 'track': 'A1',
               'mode': 'single-call', 'out': str(self.root / 'out')}
        with patch('time.sleep'), patch.object(run_batch.run_agent, 'run_task', return_value=True) as runner:
            result = run_batch.run_one(job, 1, api_semaphore=api, blender_semaphore=blender)
        self.assertEqual(result['status'], 'success')
        self.assertIs(runner.call_args.kwargs['api_semaphore'], api)
        self.assertIs(runner.call_args.kwargs['blender_semaphore'], blender)

    def test_single_call_cache_rejects_mismatched_protocol_fields(self):
        out = self.root / 'out'
        out.mkdir()
        blend_bytes = b'nonempty-blend-fixture'
        (out / 'output.blend').write_bytes(blend_bytes)
        blend_sha = hashlib.sha256(blend_bytes).hexdigest()
        task_path = str(self.root / 'task')
        job = {'task': task_path, 'model': 'test-model', 'track': 'A1',
               'mode': 'single-call', 'out': str(out)}
        current = {'task': os.path.abspath(task_path), 'model': 'test-model', 'track': 'A1',
                   'success': True, 'artifact_sha256': blend_sha,
                   'execution_track': 'single-call', 'input_protocol': run_batch.INPUT_PROTOCOL,
                   'output_token_allowance': 65536, 'request_timeout_s': 7200,
                   'max_request_retries': 8}
        variants = [
            ({}, 'skip_done'),
            ({'input_protocol': 'mismatched'}, 'success'),
            ({'output_token_allowance': 64000}, 'success'),
            ({'request_timeout_s': 3600}, 'success'),
            ({'max_request_retries': 1}, 'success'),
            ({'output_token_allowance': None}, 'success'),
            ({'artifact_sha256': None}, 'success'),
            ({'artifact_sha256': ''}, 'success'),
        ]
        for changes, expected in variants:
            with self.subTest(changes=changes):
                (out / 'run_log.json').write_text(json.dumps({**current, **changes}), encoding='utf-8')
                with patch('time.sleep'), patch.object(run_batch.run_agent, 'run_task', return_value=True) as runner:
                    result = run_batch.run_one(job, 1)
                self.assertEqual(result['status'], expected)
                self.assertEqual(runner.call_count, 0 if expected == 'skip_done' else 1)

    def test_agent_cache_requires_current_input_protocol_task_skill_and_artifact(self):
        out = self.root / 'out'
        out.mkdir()
        blend_bytes = b'nonempty-agent-blend'
        blend_sha = hashlib.sha256(blend_bytes).hexdigest()
        (out / 'output.blend').write_bytes(blend_bytes)
        task_path = str(self.root / 'task')
        job = {'task': task_path, 'model': 'test-model', 'track': 'A2', 'out': str(out)}
        current = {
            'task': os.path.abspath(task_path),
            'model': 'test-model',
            'track': 'A2',
            'success': True,
            'artifact_sha256': blend_sha,
            'execution_track': 'agent',
            'input_protocol': run_batch.INPUT_PROTOCOL,
            'requested_protocol': {
                'workflow': 'baseline',
                'max_visual_reviews': 1,
                'max_workers': 1,
                'wall_limit_s': 7200,
            },
        }
        for input_version, expected in [(run_batch.INPUT_PROTOCOL, 'skip_done'), ('mismatched', 'success'), (None, 'success')]:
            with self.subTest(input_version=input_version):
                (out / 'run_log.json').write_text(
                    json.dumps({**current, 'input_protocol': input_version}), encoding='utf-8')
                with patch('time.sleep'), patch.object(run_batch.subprocess, 'run',
                     return_value=SimpleNamespace(returncode=0, stdout='SUCCESS', stderr='')) as runner:
                    result = run_batch.run_one(job, 1)
                self.assertEqual(result['status'], expected)
                self.assertEqual(runner.call_count, 0 if expected == 'skip_done' else 1)

        # Different task path must NOT trigger skip_done
        (out / 'run_log.json').write_text(
            json.dumps({**current, 'task': str(self.root / 'other-task')}), encoding='utf-8')
        self.assertFalse(run_batch.skip_done(job, 1))

        # Missing or mismatched artifact_sha256 must NOT trigger skip_done
        (out / 'run_log.json').write_text(
            json.dumps({**current, 'artifact_sha256': None}), encoding='utf-8')
        self.assertFalse(run_batch.skip_done(job, 1))
        (out / 'run_log.json').write_text(
            json.dumps({**current, 'artifact_sha256': '0' * 64}), encoding='utf-8')
        self.assertFalse(run_batch.skip_done(job, 1))

        # Zero-byte or deleted output.blend must NOT trigger skip_done
        (out / 'run_log.json').write_text(json.dumps(current), encoding='utf-8')
        (out / 'output.blend').write_bytes(b'')
        self.assertFalse(run_batch.skip_done(job, 1))
        (out / 'output.blend').unlink()
        self.assertFalse(run_batch.skip_done(job, 1))

        # Restore artifact and verify skill_sha256 matching for full-skill workflow
        (out / 'output.blend').write_bytes(blend_bytes)
        skill_job = {**job, 'workflow': 'full-skill', 'max_workers': 3}
        skill_log = {
            **current,
            'requested_protocol': {
                'workflow': 'full-skill',
                'max_visual_reviews': 1,
                'max_workers': 3,
                'wall_limit_s': 7200,
                'skill_sha256': 'mismatched-skill-digest',
            },
        }
        (out / 'run_log.json').write_text(json.dumps(skill_log), encoding='utf-8')
        self.assertFalse(run_batch.skip_done(skill_job, 1))

        skill_log['requested_protocol']['skill_sha256'] = protocol.skill_sha256()
        (out / 'run_log.json').write_text(json.dumps(skill_log), encoding='utf-8')
        self.assertTrue(run_batch.skip_done(skill_job, 1))

    def test_agent_verify_artifacts_rejects_empty_blend_and_syntax_error_gen_py(self):
        task = self._make_task('verify-task')

        # 1) Valid gen.py + 0-byte output.blend -> False
        out_empty = self.root / 'out-empty-blend'
        def cli_zero_blend(cli, model, ws, prompt_file, timeout, log_file, **kwargs):
            Path(ws, 'gen.py').write_text('import bpy\n', encoding='utf-8')
            Path(ws, 'output.blend').write_bytes(b'')
            return 0

        with patch.object(agent_runner, '_prepare_agent_homes', return_value={}), \
             patch.object(agent_runner, 'run_cli', cli_zero_blend):
            self.assertFalse(agent_runner.run_task(str(task), 'gpt-test', 'A1', str(out_empty)))
        log_empty = json.loads((out_empty / 'run_log.json').read_text(encoding='utf-8'))
        self.assertFalse(log_empty['success'])
        self.assertTrue(log_empty['cli_completed'])
        self.assertFalse(log_empty['artifact_present'])
        self.assertFalse((out_empty / 'output.blend').exists())

        # 2) Syntax-error gen.py + non-empty output.blend -> False
        out_bad_py = self.root / 'out-bad-py'
        def cli_bad_syntax(cli, model, ws, prompt_file, timeout, log_file, **kwargs):
            Path(ws, 'gen.py').write_text('def invalid_syntax(:\n', encoding='utf-8')
            Path(ws, 'output.blend').write_bytes(b'fixture-blend')
            return 0

        with patch.object(agent_runner, '_prepare_agent_homes', return_value={}), \
             patch.object(agent_runner, 'run_cli', cli_bad_syntax):
            self.assertFalse(agent_runner.run_task(str(task), 'gpt-test', 'A1', str(out_bad_py)))
        log_bad_py = json.loads((out_bad_py / 'run_log.json').read_text(encoding='utf-8'))
        self.assertFalse(log_bad_py['success'])
        self.assertTrue(log_bad_py['cli_completed'])
        self.assertTrue(log_bad_py['artifact_present'])
        self.assertIsNone(log_bad_py['artifact_sha256'])

        # 3) Valid gen.py + non-empty fixture output.blend -> True (offline without Blender)
        out_valid = self.root / 'out-valid'
        def cli_valid(cli, model, ws, prompt_file, timeout, log_file, **kwargs):
            Path(ws, 'gen.py').write_text('import bpy\nx = 1\n', encoding='utf-8')
            Path(ws, 'output.blend').write_bytes(b'fixture-blend')
            return 0

        with patch.object(agent_runner, '_prepare_agent_homes', return_value={}), \
             patch.object(agent_runner, 'run_cli', cli_valid):
            self.assertTrue(agent_runner.run_task(str(task), 'gpt-test', 'A1', str(out_valid)))
        log_valid = json.loads((out_valid / 'run_log.json').read_text(encoding='utf-8'))
        self.assertTrue(log_valid['success'])
        self.assertTrue(log_valid['cli_completed'])
        self.assertTrue(log_valid['artifact_present'])
        self.assertEqual(log_valid['artifact_sha256'], hashlib.sha256(b'fixture-blend').hexdigest())

        # 4) Standard BLENDER header invokes headless Blender check when blender is on PATH
        ws_blend = self.root / 'ws-blend-header'
        ws_blend.mkdir()
        (ws_blend / 'gen.py').write_text('import bpy\n', encoding='utf-8')
        blend_file = ws_blend / 'output.blend'
        blend_file.write_bytes(b'BLENDER-v402testpayload')
        with patch.object(agent_runner.shutil, 'which', return_value='/usr/bin/blender'), \
             patch.object(agent_runner.subprocess, 'run', return_value=SimpleNamespace(returncode=1)) as bproc:
            self.assertFalse(agent_runner.verify_artifacts(str(ws_blend), str(blend_file), 30))
        self.assertEqual(bproc.call_count, 1)

    def test_rerun_backs_up_prior_scores_and_resets_status_on_init_failure(self):
        # Verify both agent_runner and run_agent lifecycle on reused --out directories
        for kind in ('agent', 'single-call'):
            with self.subTest(kind=kind):
                task = self._make_task(f'task-{kind}')
                out = self.root / f'rerun-{kind}'
                out.mkdir()
                prior_score_bytes = b'{"headline": {"iou_global": 0.88}}'
                prior_digest = hashlib.sha256(prior_score_bytes).hexdigest()[:12]
                (out / 'scores.json').write_bytes(prior_score_bytes)
                (out / 'eval_error.json').write_text('{"error": "prior"}', encoding='utf-8')

                if kind == 'agent':
                    def ok_cli(cli, model, ws, prompt_file, timeout, log_file, **kwargs):
                        Path(ws, 'gen.py').write_text('import bpy\n', encoding='utf-8')
                        Path(ws, 'output.blend').write_bytes(b'new-blend')
                        return 0
                    with patch.object(agent_runner, '_prepare_agent_homes', return_value={}), \
                         patch.object(agent_runner, 'run_cli', ok_cli):
                        self.assertTrue(agent_runner.run_task(str(task), 'gpt-test', 'A1', str(out)))
                else:
                    def ok_blender(script_path, workdir, timeout=300):
                        Path(workdir, 'output.blend').write_bytes(b'new-single-blend')
                        return True, 'ok', 0, ['gen.py', 'output.blend']
                    with patch.object(run_agent.client, 'chat',
                                      return_value=('```py\nimport bpy\n```', {}, {'latency_s': 0.1, 'effective_reasoning_effort': 'high'})), \
                         patch.object(run_agent, 'run_blender', side_effect=ok_blender):
                        self.assertTrue(run_agent.run_task(str(task), 'gpt-test', 'A1', str(out)))

                self.assertFalse((out / 'scores.json').exists())
                self.assertFalse((out / 'eval_error.json').exists())
                backup = out / f'scores.previous-{prior_digest}.json'
                self.assertTrue(backup.is_file())
                self.assertEqual(backup.read_bytes(), prior_score_bytes)
                first_log = json.loads((out / 'run_log.json').read_text(encoding='utf-8'))
                self.assertTrue(first_log['success'])

                # Now break task input so initialization raises FileNotFoundError;
                # run_log.json must immediately reflect failure rather than retaining success=True!
                (task / 'views' / 'front.png').unlink()
                runner_fn = agent_runner.run_task if kind == 'agent' else run_agent.run_task
                with self.assertRaises(FileNotFoundError):
                    runner_fn(str(task), 'gpt-test', 'A1', str(out))
                failed_log = json.loads((out / 'run_log.json').read_text(encoding='utf-8'))
                self.assertFalse(failed_log['success'])
                self.assertEqual(failed_log['status'], 'failed')
                self.assertNotEqual(failed_log['run_id'], first_log['run_id'])
                self.assertFalse((out / 'output.blend').exists())

    def test_check_plan_enforces_single_owner_when_parallel_builders_disabled(self):
        import importlib.util
        skill_script = Path(__file__).resolve().parent.parent / 'skills' / 'partground-multi-agent' / 'scripts' / 'check_plan.py'
        spec = importlib.util.spec_from_file_location('partground_check_plan', skill_script)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        plan_multi = {
            'task_id': 'chair-01',
            'revision': 'p1',
            'max_workers': 1,
            'visual_reviews': 1,
            'corrections': 1,
            'parts': [
                {'name': 'Seat', 'owner': 'coordinator', 'depends_on': []},
                {'name': 'Leg', 'owner': 'builder-b', 'depends_on': ['Seat']},
            ],
        }
        # Minimal manual contract without parallel_builders remains accepted
        minimal_contract = {
            'task_id': 'chair-01',
            'required_names': ['Seat', 'Leg'],
            'max_workers': 2,
            'max_visual_reviews': 1,
            'max_corrections': 1,
        }
        self.assertEqual(mod.validate(minimal_contract, plan_multi), ['Seat', 'Leg'])

        # Non-parallel contract (e.g. plan-review / shared-plan) rejects multiple owners
        non_parallel_contract = {**minimal_contract, 'max_workers': 1, 'parallel_builders': False}
        with self.assertRaisesRegex(ValueError, 'parallel_builders is disabled; all parts must share one owner'):
            mod.validate(non_parallel_contract, plan_multi)

        # Single owner succeeds under parallel_builders=False
        plan_single = {
            **plan_multi,
            'parts': [
                {'name': 'Seat', 'owner': 'coordinator', 'depends_on': []},
                {'name': 'Leg', 'owner': 'coordinator', 'depends_on': ['Seat']},
            ],
        }
        self.assertEqual(mod.validate(non_parallel_contract, plan_single), ['Seat', 'Leg'])

    def test_preview_helper_syntax_and_batch_boolean_and_report_guards(self):
        import ast
        ws = self.root / 'preview-ws'
        ws.mkdir()
        agent_runner.write_preview_py(str(ws))
        preview_src = (ws / 'preview.py').read_text(encoding='utf-8')
        ast.parse(preview_src)
        self.assertIn('os.path.abspath(argv[0])', preview_src)
        self.assertIn('No mesh geometry found in scene', preview_src)
        self.assertIn('cam_d.clip_start', preview_src)
        self.assertIn('cam_d.clip_end', preview_src)

        # skip_done requires strict boolean True (rejects string "true")
        out = self.root / 'strict-bool-out'
        out.mkdir()
        blend_bytes = b'blend-payload'
        (out / 'output.blend').write_bytes(blend_bytes)
        task_path = str(self.root / 'task')
        (out / 'run_log.json').write_text(json.dumps({
            'task': os.path.abspath(task_path),
            'model': 'test-model',
            'track': 'A1',
            'success': 'true',
            'artifact_sha256': hashlib.sha256(blend_bytes).hexdigest(),
            'execution_track': 'single-call',
            'input_protocol': run_batch.INPUT_PROTOCOL,
            'output_token_allowance': 65536,
            'request_timeout_s': 7200,
            'max_request_retries': 8,
        }), encoding='utf-8')
        self.assertFalse(run_batch.skip_done({
            'task': task_path, 'model': 'test-model', 'track': 'A1',
            'mode': 'single-call', 'out': str(out),
        }, 1))

        # Default report path for jobs.json never overwrites jobs.json
        jobs_json = self.root / 'jobs.json'
        jobs_payload = json.dumps({
            'task': task_path, 'model': 'test-model', 'track': 'A1',
            'mode': 'single-call', 'out': str(self.root / 'batch-json-out'),
        }) + '\n'
        jobs_json.write_text(jobs_payload, encoding='utf-8')
        with patch('sys.argv', ['run_batch.py', '--jobs', str(jobs_json)]), \
             patch('time.sleep'), \
             patch.object(run_batch.run_agent, 'run_task', return_value=True):
            run_batch.main()
        self.assertEqual(jobs_json.read_text(encoding='utf-8'), jobs_payload)
        self.assertTrue((self.root / 'jobs_report.json').is_file())

        # Invalid execution mode is rejected in skip_done, run_one, and main before dispatch
        (out / 'run_log.json').write_text(json.dumps({
            'task': os.path.abspath(task_path),
            'model': 'test-model',
            'track': 'A1',
            'success': True,
            'artifact_sha256': hashlib.sha256(blend_bytes).hexdigest(),
            'execution_track': 'single-call',
            'input_protocol': run_batch.INPUT_PROTOCOL,
            'output_token_allowance': 65536,
            'request_timeout_s': 7200,
            'max_request_retries': 8,
        }), encoding='utf-8')
        bad_job = {'task': task_path, 'model': 'test-model', 'track': 'A1',
                   'mode': 'invalid-mode', 'out': str(out)}
        self.assertFalse(run_batch.skip_done(bad_job, 1))
        with patch('time.sleep'):
            with self.assertRaisesRegex(ValueError, 'Unknown execution mode'):
                run_batch.run_one(bad_job, 1)
        bad_jobs_file = self.root / 'bad_mode.jsonl'
        bad_jobs_file.write_text(json.dumps(bad_job) + '\n', encoding='utf-8')
        with patch('sys.argv', ['run_batch.py', '--jobs', str(bad_jobs_file)]):
            with self.assertRaisesRegex(ValueError, 'Unknown execution mode'):
                run_batch.main()


if __name__ == '__main__':
    unittest.main()
