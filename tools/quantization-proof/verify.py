"""Run the same article, Python and Lean checks locally and in CI.

Run from this directory.

    uv run --locked python verify.py --backend
    uv run --locked python verify.py --python-only

The full check needs the pinned Lean toolchain and Mathlib cache. --backend also
needs g++ and network access to the pinned gemmlowp headers.
"""

import argparse
from pathlib import Path
import re
import subprocess
import sys

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parent.parent
ARTICLE = ROOT / '_posts/2026-09-05-quantization-unit-tests-proof.md'

# Keep this inventory independent of the #print commands that produce the reports.
AXIOM_FREE = frozenset({'correct_iff_fake', 'quantizer_interval_enclosure', 'quantizer_interval_certificate'})
REQUIRED_REPORTS = AXIOM_FREE | {
    'Affine.encode_decode', 'Affine.decode_injective', 'Affine.decoded_difference',
    'Affine.correct_iff_fake_affine', 'Affine.relu_correct', 'centered_dot_expansion',
    'decoded_dot', 'requantize_argument', 'matmul_reference_entry', 'error_decomposition',
    'rounding_stable_in_cell', 'quantized_eq_of_error_bound', 'quantized_paths_eq_of_error_bounds',
    'quantized_paths_eq_of_estimated_center', 'reference_test_iff_in_cell', 'clip_nonexpansive',
    'quantized_difference_le_one', 'nearestEven_int', 'nearestEven_in_cell',
    'nearestEven_error_le_half', 'nearestEven_monotone', 'Affine.encode_monotone',
    'nearestEvenAffine_interval_certificate', 'one_unit_endpoint_can_differ_by_two',
    'ties_even_not_translation_invariant', 'exact_sum_and_half_round_differ',
}


def run(*args, cwd=ROOT):
    subprocess.run(args, cwd=cwd, check=True)


def check_python():
    run(sys.executable, '-m', 'unittest', 'discover', '-s', str(PROJECT), '-p', 'test_*.py', '-v')
    run(sys.executable, str(PROJECT / 'leimao_gemm_counterexample.py'))
    run(sys.executable, str(PROJECT / 'demo_oracle.py'))
    blocks = re.findall(r'^```python\n(.*?)^```\s*$', ARTICLE.read_text(), re.M | re.S)
    if not blocks:
        raise AssertionError('no article Python examples found')
    for i, block in enumerate(blocks, 1):
        print(f'Checking article Python example {i}', flush=True)
        run(sys.executable, '-c', block)


def audit_axioms(output, declarations=REQUIRED_REPORTS):
    reports = dict(re.findall(
        r"'([^']+)' (does not depend on any axioms|depends on axioms:\s*\[[^\]]*\])",
        output))
    missing = {f'QuantizationProof.{name}' for name in declarations} - reports.keys()
    if missing:
        raise AssertionError(f'missing axiom audits: {sorted(missing)}')
    allowed = {'propext', 'Classical.choice', 'Quot.sound'}
    for name, report in reports.items():
        if report.startswith('depends'):
            entries = report.split('[', 1)[1][:-1].split(',')
            dependencies = {dep.strip() for dep in entries if dep.strip()}
            if name.removeprefix('QuantizationProof.') in AXIOM_FREE and dependencies:
                raise AssertionError(f'{name} must be axiom-free: {dependencies}')
            unexpected = dependencies - allowed
            if unexpected:
                raise AssertionError(f'unexpected axioms for {name}: {unexpected}')
    return len(reports)


def check_lean():
    manifest = PROJECT / 'lake-manifest.json'
    locked = manifest.read_bytes()
    run('lake', 'build', cwd=PROJECT)
    result = subprocess.run(['lake', 'env', 'lean', '-DwarningAsError=true',
                             'QuantizationProof.lean'], cwd=PROJECT, text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    print(result.stdout, end='', flush=True)
    result.check_returncode()
    if manifest.read_bytes() != locked:
        raise AssertionError('verification changed the dependency lockfile')
    count = audit_axioms(result.stdout)
    print(f'Lean checked; {count} axiom reports accepted.', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--python-only', action='store_true', help='skip Lean verification')
    parser.add_argument('--backend', action='store_true', help='also compare pinned upstream C++')
    args = parser.parse_args()
    if not __debug__:
        parser.error('verification must run without Python -O or PYTHONOPTIMIZE')
    check_python()
    if not args.python_only:
        check_lean()
    if args.backend:
        run(sys.executable, str(PROJECT / 'check_gemmlowp.py'))


if __name__ == '__main__':
    main()
