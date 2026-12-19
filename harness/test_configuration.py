"""Offline checks for caller-owned endpoints/configuration and Harbor exports."""
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import agent_runner
import client
import make_harbor_tasks
import run_batch


class ConfigurationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_client_uses_caller_endpoint_and_key(self):
        payload = {'choices': [{'message': {'content': 'done'}}], 'usage': {}}
        with patch.dict(os.environ, {'OPENAI_BASE_URL': 'https://example.com/api/',
                                     'OPENAI_API_KEY': 'test-placeholder'}, clear=True), \
             patch.object(client.urllib.request, 'urlopen',
                          return_value=io.BytesIO(json.dumps(payload).encode())) as request:
            result = client.chat('test-model', [], max_retries=1)
        sent = request.call_args.args[0]
        self.assertEqual(sent.full_url, 'https://example.com/api/chat/completions')
        self.assertEqual(sent.get_header('Authorization'), 'Bearer test-placeholder')
        self.assertEqual(result[0], 'done')
        self.assertEqual(json.loads(sent.data)['max_tokens'], 65536)
        self.assertEqual(request.call_args.kwargs['timeout'], 7200)

    def test_client_missing_key_and_error_body_privacy(self):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(RuntimeError, 'OPENAI_API_KEY'):
                client._key()
        error = HTTPError('https://example.com/api', 401, 'Unauthorized', {},
                          io.BytesIO(b'private response fixture'))
        with patch.dict(os.environ, {'OPENAI_API_KEY': 'test-placeholder'}, clear=True), \
             patch.object(client.urllib.request, 'urlopen', side_effect=error):
            with self.assertRaisesRegex(RuntimeError, '^HTTP 401$'):
                client.chat('test-model', [], max_retries=1)

    def test_empty_cli_home_does_not_discover_configuration(self):
        for cli, variable in [('codex', 'CODEX_HOME'), ('kimi', 'KIMI_CODE_HOME')]:
            with patch.dict(os.environ, {}, clear=True), patch('builtins.open') as opened:
                result = agent_runner._prepare_agent_homes(cli, 'test-model', str(self.root))
            opened.assert_not_called()
            self.assertTrue(Path(result[variable]).is_dir())
            self.assertFalse((Path(result[variable]) / 'config.toml').exists())

    def test_explicit_configuration_preserved_and_effort_optional(self):
        source = self.root / 'provided.toml'
        original = '[thinking]\neffort = "low"\n[example]\nvalue = 1\n'
        source.write_text(original, encoding='utf-8')
        for cli, variable in [('codex', 'CODEX_HOME'), ('kimi', 'KIMI_CODE_HOME')]:
            with patch.dict(os.environ, {f'PARTGROUND_{cli.upper()}_CONFIG': str(source)}, clear=True):
                result = agent_runner._prepare_agent_homes(cli, 'test-model', str(self.root))
                self.assertEqual((Path(result[variable]) / 'config.toml').read_text(encoding='utf-8'), original)
                if cli == 'kimi':
                    agent_runner._prepare_agent_homes(cli, 'test-model', str(self.root), 'max')
                    changed = (Path(result[variable]) / 'config.toml').read_text(encoding='utf-8')
                    self.assertIn('effort = "max"', changed)
                    self.assertIn('[example]\nvalue = 1', changed)
        self.assertEqual(source.read_text(encoding='utf-8'), original)

    def test_cli_passes_model_unchanged_skip_git_repo_check_and_explicit_effort(self):
        prompt = self.root / 'TASK.md'
        prompt.write_text('test task', encoding='utf-8')
        with patch.object(agent_runner, 'cli_bin', side_effect=lambda name: name), \
             patch.object(agent_runner, '_run_cli_process', return_value=SimpleNamespace(returncode=0)) as execute:
            result = agent_runner.run_cli('codex', 'caller/model', str(self.root), str(prompt),
                                          20, str(self.root / 'log.txt'), reasoning_effort='high')
        args = execute.call_args.args[0]
        self.assertEqual(result, 0)
        self.assertIn('--skip-git-repo-check', args)
        self.assertEqual(args[args.index('-m') + 1], 'caller/model')
        self.assertIn('model_reasoning_effort="high"', args)

    def test_batch_forwards_agent_configuration(self):
        job = {'task': str(self.root / 'task'), 'model': 'test-model', 'track': 'A2',
               'mode': 'agent', 'out': str(self.root / 'out'), 'cli': 'kimi',
               'reasoning_effort': 'max', 'workflow': 'full-skill', 'max_workers': 3}
        with patch('time.sleep'), patch.object(run_batch.subprocess, 'run',
             return_value=SimpleNamespace(stdout='SUCCESS', stderr='', returncode=0)) as execute:
            result = run_batch.run_one(job, rounds=1, max_attempts=1)
        args = execute.call_args.args[0]
        self.assertEqual(result['status'], 'success')
        self.assertEqual(args[args.index('--cli') + 1], 'kimi')
        self.assertEqual(args[args.index('--reasoning-effort') + 1], 'max')
        self.assertEqual(args[args.index('--workflow') + 1], 'full-skill')
        self.assertEqual(args[args.index('--max-workers') + 1], '3')

    def test_harbor_export_uses_explicit_reference_and_updated_verifier(self):
        data = self.root / 'data'
        task = data / 'tasks' / 'example'
        (task / 'views').mkdir(parents=True)
        meta = {'parts': [{'name': 'body', 'materials': ['metal'], 'dims': [1, 2, 3]}]}
        for view in ['front', 'side', 'top']:
            (task / 'views' / f'{view}.png').write_bytes(b'fixture')
        gt = data / 'gt' / 'example'
        gt.mkdir(parents=True)
        for name in ['gt.blend', 'manifest.json']:
            (gt / name).write_text('fixture', encoding='utf-8')
        reference = self.root / 'references' / 'example' / 'A1'
        reference.mkdir(parents=True)
        (reference / 'gen.py').write_text('# caller-provided reference\n', encoding='utf-8')
        evaluators = self.root / 'evaluators'
        evaluators.mkdir()
        self.assertEqual(
            make_harbor_tasks.EVAL_LIB_FILES,
            ("run_eval.py", "alignment.py", "geometry.py",
             "materials.py", "headline.py", "export_glb.py", "evaluation_protocol.py"),
        )
        for name in make_harbor_tasks.EVAL_LIB_FILES:
            (evaluators / name).write_text('# fixture\n', encoding='utf-8')
        out = self.root / 'export'
        quoted_info = {'name': 'GAZ 13 "Chaika" / "Grande Scrivania"', 'cat': 'car"s'}
        result = make_harbor_tasks.make_one('example', 'a1', meta, quoted_info, str(out), False,
                 reference_root=str(self.root / 'references'), data_root=str(data), eval_root=str(evaluators))
        self.assertEqual(result[-1], 'ok')
        exported = out / 'tasks' / 'example-a1'
        self.assertEqual((exported / 'solution' / 'gen.py').read_text(encoding='utf-8'), '# caller-provided reference\n')
        solve_sh = (exported / 'solution' / 'solve.sh').read_text(encoding='utf-8')
        self.assertIn('--python-exit-code 1', solve_sh)
        test_sh = (exported / 'tests' / 'test.sh').read_text(encoding='utf-8')
        self.assertIn('from evaluation_protocol import EVALUATION_VERSION', test_sh)
        self.assertIn('workflow_status.json', test_sh)
        self.assertIn('ast.parse', test_sh)
        self.assertIn('s["headline"].get("error")', test_sh)
        self.assertIn('s.get("evaluation_protocol") != EVALUATION_VERSION', test_sh)
        self.assertIn('math.isfinite(h[k])', test_sh)
        self.assertIn('"chamfer": l1.get("chamfer")', test_sh)
        self.assertIn('"contact_f_auc": h.get("contact_f_auc")', test_sh)
        task_toml = (exported / 'task.toml').read_text(encoding='utf-8')
        try:
            import tomllib
        except ModuleNotFoundError:
            self.assertIn('GAZ 13 \\"Chaika\\"', task_toml)
            self.assertIn('"其他"', task_toml)
        else:
            parsed_toml = tomllib.loads(task_toml)
            self.assertIn('GAZ 13 "Chaika"', parsed_toml['task']['description'])
            self.assertIn('其他', parsed_toml['metadata']['tags'])
        self.assertIn('author_name = ""', task_toml)
        self.assertIn('八项重建指标', task_toml)
        self.assertIn('[agent]\ntimeout_sec = 7200.0', task_toml)
        self.assertIn('FROM ${BASE_IMAGE}', (exported / 'environment' / 'Dockerfile').read_text(encoding='utf-8'))
        self.assertIn('https://pypi.org/simple', (exported / 'environment' / 'Dockerfile').read_text(encoding='utf-8'))
        self.assertIn('COPY inputs /app/', (exported / 'environment' / 'Dockerfile').read_text(encoding='utf-8'))
        self.assertIn('--python preview.py -- output.blend', (exported / 'instruction.md').read_text(encoding='utf-8'))
        self.assertTrue((exported / 'environment' / 'inputs' / 'task_contract.json').is_file())
        self.assertTrue((exported / 'environment' / 'inputs' / 'protocol.py').is_file())
        self.assertTrue((exported / 'tests' / 'eval_lib' / 'evaluation_protocol.py').is_file())
        missing = make_harbor_tasks.make_one('missing', 'a1', meta, {}, str(out), False,
                  reference_root=str(self.root / 'references'), data_root=str(data), eval_root=str(evaluators))
        self.assertEqual(missing[-1], 'no_gen')
        self.assertFalse((out / 'tasks' / 'missing-a1').exists())

        # Incomplete source view images fail before creating any half-populated export directory
        incomplete_task = data / 'tasks' / 'incomplete'
        (incomplete_task / 'views').mkdir(parents=True)
        (incomplete_task / 'views' / 'front.png').write_bytes(b'fixture')
        inc_ref = self.root / 'references' / 'incomplete' / 'A1'
        inc_ref.mkdir(parents=True)
        (inc_ref / 'gen.py').write_text('# ref\n', encoding='utf-8')
        with self.assertRaises(FileNotFoundError):
            make_harbor_tasks.make_one('incomplete', 'a1', meta, {}, str(out), False,
                     reference_root=str(self.root / 'references'), data_root=str(data), eval_root=str(evaluators))
        self.assertFalse((out / 'tasks' / 'incomplete-a1').exists())

        # Skill export checks skill_sha256 when skipping without --force
        skill_out = self.root / 'skill-export'
        make_harbor_tasks.make_one('example', 'a1', meta, {}, str(skill_out), False,
                 reference_root=str(self.root / 'references'), data_root=str(data),
                 eval_root=str(evaluators), workflow='plan-review')
        contract_file = skill_out / 'tasks' / 'example-a1' / 'environment' / 'inputs' / 'task_contract.json'
        contract_data = json.loads(contract_file.read_text(encoding='utf-8'))
        contract_data['skill_sha256'] = 'different-skill-sha'
        contract_file.write_text(json.dumps(contract_data), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'skill revision'):
            make_harbor_tasks.make_one('example', 'a1', meta, {}, str(skill_out), False,
                     reference_root=str(self.root / 'references'), data_root=str(data),
                     eval_root=str(evaluators), workflow='plan-review')

        # make_jobs_v2 validates --tracks, --timeout, # comments, and rejects single-call --max-workers
        import make_jobs_v2
        ids_file = self.root / 'ids.txt'
        ids_file.write_text('# comment line\n\nexample\n', encoding='utf-8')
        good_jobs = self.root / 'good.jsonl'
        with patch('sys.argv', ['make_jobs_v2.py', '--models', 'm1', '--ids', str(ids_file),
                                '--tracks', 'A1', '--out', str(good_jobs)]), \
             patch('sys.stdout', io.StringIO()):
            make_jobs_v2.main()
        rows = [json.loads(line) for line in good_jobs.read_text(encoding='utf-8').splitlines()]
        self.assertEqual(len(rows), 1)
        self.assertTrue(rows[0]['task'].endswith('example'))

        for bad_argv in [
            ['make_jobs_v2.py', '--models', 'm1', '--ids', str(ids_file), '--tracks', 'A1,A3', '--out', str(self.root / 'bad.jsonl')],
            ['make_jobs_v2.py', '--models', 'm1', '--ids', str(ids_file), '--mode', 'single-call', '--max-workers', '2', '--out', str(self.root / 'bad2.jsonl')],
            ['make_jobs_v2.py', '--models', 'm1', '--ids', str(ids_file), '--timeout', '0', '--out', str(self.root / 'bad3.jsonl')],
            ['make_jobs_v2.py', '--models', 'm1', '--ids', str(ids_file), '--timeout', '9000', '--out', str(self.root / 'bad4.jsonl')],
        ]:
            with patch('sys.argv', bad_argv), patch('sys.stderr', io.StringIO()):
                with self.assertRaises(SystemExit):
                    make_jobs_v2.main()


if __name__ == '__main__':
    unittest.main()
