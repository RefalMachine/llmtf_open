import os
import argparse
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import requests
import time
from benchmark.config import build_evaluate_command, load_benchmark_config
from llmtf.evaluator import Evaluator
from llmtf.task_selection import resolve_task_names
from llmtf.tasks import TASK_REGISTRY


def group_outputs(config):
    owners = {}
    outputs = []
    for group in config.tasks:
        names = []
        for name in resolve_task_names(group.datasets, TASK_REGISTRY):
            entry = TASK_REGISTRY[name]
            params = dict(entry.get('params', {}))
            params.setdefault('name_suffix', group.evaluation.get('name_suffix'))
            output = entry['class'](**params).run_name().replace('/', '_')
            if output in owners:
                raise ValueError(f"Groups {owners[output]} and {group.name} share output {output}")
            owners[output] = group.name
            names.append(output)
        outputs.append(names)
    return outputs


def run_eval(args, config, task, output_dir):
    """Запускает один таск оценки модели через API."""
    if 'batch_size' not in task.evaluation:
        task = type(task)(task.name, task.datasets, task.enable_thinking,
                          {**task.evaluation, 'batch_size': 10000000}, task.generation)
    command = build_evaluate_command(
        config, task, model_name=args.model_name, output_dir=output_dir,
        api=True, base_url=args.base_url, force_recalc=args.force_recalc,
        api_profile=args.api_profile,
    )

    command[0] = sys.executable
    command = [str(c) for c in command]
    print(f"[worker] Running command: {' '.join(command)}", flush=True)

    try:
        env = os.environ.copy()
        if args.api_key:
            env['OPENAI_API_KEY'] = args.api_key
        subprocess.run(command, check=True, env=env)
    except subprocess.CalledProcessError as e:
        print(f"[worker] Error executing task '{task.name}': {e}", flush=True)
        return False

    return True


def run_groups(args, config, output_dir):
    if args.num_workers == 1:
        return all(run_eval(args, config, group, output_dir) for group in config.tasks)
    outputs = group_outputs(config)
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    stop = Event()

    def run_group(group, names):
        if stop.is_set():
            return
        try:
            # Each evaluator scans its directory for totals and writes its own report.
            with TemporaryDirectory(dir=root, prefix='.worker-') as directory:
                work = Path(directory)
                (work / 'evaluation_log.txt').symlink_to(root / 'evaluation_log.txt')
                for name in names:
                    total = root / f'{name}_total.jsonl'
                    if total.exists():
                        (work / total.name).symlink_to(total)
                if not run_eval(args, config, group, directory):
                    stop.set()
                for name in names:
                    total = work / f'{name}_total.jsonl'
                    if total.is_symlink():
                        continue
                    if args.force_recalc:
                        (root / total.name).unlink(missing_ok=True)
                    for suffix in ('_params', '', '_aggregation_details', '_total'):
                        artifact = work / f'{name}{suffix}.jsonl'
                        if artifact.exists():
                            artifact.replace(root / artifact.name)
        except Exception:
            stop.set()
            raise

    with ThreadPoolExecutor(max_workers=args.num_workers) as pool:
        futures = [pool.submit(run_group, group, names) for group, names in zip(config.tasks, outputs)]
        for future in as_completed(futures):
            future.result()
    return not stop.is_set()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Run tasks evaluation with an OpenAI-compatible API")

    parser.add_argument('--model_name', required=True)
    parser.add_argument('--base_url', required=True)
    parser.add_argument('--api_profile', choices=['auto', 'openai', 'vllm'],
                        default=None,
                        help='Overrides model.api_profile from benchmark YAML')
    parser.add_argument('--api_key', default=None,
                        help='Compatibility option; prefer OPENAI_API_KEY')
    parser.add_argument('--benchmark_config', required=True)
    parser.add_argument('--output_dir', default=None)
    parser.add_argument('--force_recalc', action='store_true')
    parser.add_argument('--num_workers', type=int, default=1, help='Concurrent evaluation groups')
    args = parser.parse_args()
    if args.num_workers < 1:
        parser.error('--num_workers must be positive')

    retries = 100
    while retries > 0:
        try:
            # Проверяем health-эндпоинт или просто доступность
            requests.get(args.base_url.replace("/v1", "/health"), timeout=5)
            print(f"Server is available")
            break
        except requests.ConnectionError:
            time.sleep(10)
            retries -= 1
            if retries == 0:
                print(f"Failed to connect to the server!")
                exit(1)
    
    config = load_benchmark_config(args.benchmark_config)

    output_dir = args.output_dir or os.path.join(os.getcwd(), 'llmtf_eval')
    succeeded = run_groups(args, config, output_dir)
    if os.path.isdir(output_dir):
        Evaluator().create_report(output_dir)
    if not succeeded:
        raise SystemExit(1)
    print("\nAll evaluation tasks completed.")
