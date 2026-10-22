"""One-session Colab execution record; all outputs stay inside /content."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile

os.chdir('/content')
os.environ['PYTHONPATH'] = '/content/src'
pending = Path('/proc/14511/stat')
while pending.exists() and pending.read_text().split()[2] != 'Z':
    time.sleep(3)

def run(arguments):
    print('RUN', arguments, flush=True)
    subprocess.check_call([sys.executable, '-u', *arguments])

run(['src/estimation/distill_optional_srs.py', 'search', '--data-dir', '/content',
     '--prefix', '/content/distill_pruned28', '--architectures', '28:4:flat',
     '--prune-student', '/content/distill_refine32_32_4_flat.pt', '--epochs', '250',
     '--learning-rate', '0.0001', '--kd-weight', '0.3', '--srs-dropout', '0.75',
     '--max-train-seconds', '400'])
checks = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'],
                        capture_output=True, text=True)
Path('distill_final_tests.log').write_text(checks.stdout + checks.stderr)
assert checks.returncode == 0, (checks.stdout + checks.stderr)[-5000:]
reports = sorted(Path('/content').glob('distill_*_search.json'))
run(['src/estimation/select_optional_student.py', '--data-dir', '/content',
     '--prefix', '/content/distill_final', '--reports', *map(str, reports), '--timing-runs', '2000'])
run(['src/estimation/distill_optional_srs.py', 'evaluate', '--data-dir', '/content',
     '--prefix', '/content/distill_final', '--device', 'cpu', '--timing-runs', '2000'])
selection = json.loads(Path('distill_final_search.json').read_text())
selected = selection['selected']
run(['src/benchmarks/benchmark_distilled_optional_srs.py', '--student', selected + '.onnx',
     '--data-dir', '/content', '--runs', '2000', '--output', '/content/distill_host_benchmark.json'])
run(['src/benchmarks/benchmark_best_training.py', '--student-checkpoint', selected + '.pt',
     '--output', '/content/distill_precision_benchmark.json'])
test = json.loads(Path('distill_final_test.json').read_text())
summary = {'status': test['status'], 'selected': selected,
           'validation_confidence_pass': selection['selection_passed'],
           'accuracy_gates': test['accuracy_gates'], 'metrics': test['metrics'],
           'timing': test['timing'], 'candidates': len(selection['candidates']),
           'total_training_seconds': sum(c['training']['training_seconds'] for c in selection['candidates']),
           'teacher_cache_seconds': sum(json.loads(p.read_text()).get('cache_seconds', 0) for p in reports),
           'tests': (checks.stdout + checks.stderr)[-200:]}
Path('distill_completion.json').write_text(json.dumps(summary, indent=2))
with zipfile.ZipFile('/content/optional_student_results.zip', 'w', zipfile.ZIP_DEFLATED) as archive:
    for path in sorted(Path('/content').glob('distill_*')):
        if path.is_file() and path.suffix in ('.json', '.pt', '.onnx', '.log', '.npz'):
            archive.write(path, path.name)
    for root in ('src', 'tests'):
        for path in sorted(Path(root).rglob('*.py')):
            archive.write(path, 'source_snapshot/' + path.as_posix())
    archive.write('finish_optional_distillation.py', 'source_snapshot/finish_optional_distillation.py')
print('COMPLETE', json.dumps(summary), flush=True)
