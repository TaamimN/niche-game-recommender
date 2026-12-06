"""Reusable orchestration for Chat 1 benchmarks; no gameplay processing."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[2]))

import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import zipfile

from config.workspace_paths import ROOT, artifact, catalog, output
EXP = ROOT / 'experiments' / 'recommendation'
CAT = catalog('xavier')
ALEX = catalog('alex')
PROFILES = artifact('multi_interest_01','recommendation') / 'profiles.csv'
GUARD_DEPS = ['benchmark_niche_guardrails.py', 'benchmark_metadata_baselines.py', 'benchmark_multi_interest.py', 'benchmark_niche_calibration.py', 'benchmark_niche_ranking.py']
GUARD_OUTPUT = 'config.json summary.csv metrics_by_profile.csv metrics_by_triple.csv mask_audit.csv unmasked_examples.csv'.split()
FEEDBACK_DEPS = ['benchmark_feedback.py', 'benchmark_metadata_baselines.py', 'benchmark_multi_interest.py', 'benchmark_niche_calibration.py', 'benchmark_niche_ranking.py']
FEEDBACK_OUTPUT = 'config.json summary.csv by_round.csv metrics_by_profile.csv metrics_by_round.csv metrics_by_triple.csv paired_deltas.csv rankings.csv mask_audit.csv'.split()
VIS_INPUT = 'steam_visual_profiles.csv batch_config.json raw_clip_cosine.csv centered_clip_cosine.csv zero_shot_cosine.csv logistic_cosine.csv'.split()
VIS_OUTPUT = 'coverage.csv experiment.json family_coverage.csv mask_audit.csv tag_assignments.csv tag_predictions.csv retrieval_by_query.csv retrieval_rankings.csv tag_recovery_by_family.csv tag_recovery_summary.csv retrieval_by_family.csv retrieval_summary.csv retrieval_by_training_status.csv'.split()


def name(value):
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_-]{0,100}', value):
        raise argparse.ArgumentTypeError('Use an artifact directory name, not a path (letters, digits, underscores, hyphens).')
    return value


def require(paths):
    missing = [str(p) for p in paths if not p.is_file() or p.stat().st_size == 0]
    if missing:
        raise ValueError('Missing or empty required files:\n' + '\n'.join(missing))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def archive(out):
    dest = out.with_suffix('.zip')
    # Exclusive creation avoids replacing any previously produced archive.
    with dest.open('xb') as raw:
        try:
            with zipfile.ZipFile(raw, 'w', compression=zipfile.ZIP_DEFLATED) as z:
                for p in sorted(out.rglob('*')):
                    if p.is_symlink():
                        raise ValueError(f'Unexpected symbolic link: {p}')
                    if p.is_file():
                        z.write(p, p.relative_to(out.parent).as_posix())
            raw.flush()
            with zipfile.ZipFile(dest) as check:
                if check.testzip() is not None:
                    raise ValueError('Archive CRC validation failed')
        except BaseException:
            raw.close()
            dest.unlink(missing_ok=True)  # Only the archive created in this call.
            raise
    print(f'\nSUCCESS: {dest.relative_to(ROOT)}', flush=True)
    print(f'After upload (or if upload is unnecessary): del "{dest.relative_to(ROOT)}"')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='task', required=True)
    g = sub.add_parser('guardrails', help='Run niche relevance safeguards with Alex catalog and existing profiles')
    g.add_argument('--output', type=name, default='niche_guardrails_01')
    g.add_argument('--k', type=int, default=5)
    f = sub.add_parser('feedback', help='Evaluate repeated requests and explicit dislikes')
    f.add_argument('--output', type=name, default='feedback_01')
    f.add_argument('--k', type=int, default=5)
    f.add_argument('--rounds', type=int, default=3)
    m = sub.add_parser('multimodal', help='Evaluate a versioned Chat 2 export without modifying it')
    m.add_argument('--batch', type=name, required=True)
    m.add_argument('--output', type=name, required=True)
    m.add_argument('--k', type=int, default=2)
    m.add_argument('--visual-weight', type=float, default=.5)
    m.add_argument('--metadata-weighting', choices=['uniform', 'tfidf'], default='uniform')
    m.add_argument('--note', default='', help='Additional recording-quality or evaluation caveat')
    z = sub.add_parser('package', help='Repackage a completed guardrails or multimodal run without rerunning it')
    z.add_argument('--output', type=name, required=True)
    z.add_argument('--kind', choices=['guardrails', 'multimodal', 'feedback'], required=True)
    a = p.parse_args()
    out = artifact(a.output,'recommendation') if a.task == 'package' else output(a.output,'recommendation')
    dest = out.with_suffix('.zip')
    if dest.exists():
        raise FileExistsError(f'Archive already exists: {dest}. Upload it if appropriate; nothing overwritten.')
    if a.task == 'package':
        expected = {'guardrails': GUARD_OUTPUT, 'multimodal': VIS_OUTPUT, 'feedback': FEEDBACK_OUTPUT}[a.kind]
        require([out / x for x in expected] + ([out / 'PROVENANCE.txt'] if a.kind == 'multimodal' else []))
        archive(out)
        return
    if out.exists():
        raise FileExistsError(f'Output already exists: {out}. Use a new output name, or package a completed run.')
    if a.task == 'guardrails':
        deps = [EXP / x for x in GUARD_DEPS] + [ALEX, PROFILES]
        cmd = [EXP / GUARD_DEPS[0], '--catalog', ALEX, '--profiles', PROFILES, '--k', a.k]
        expected = GUARD_OUTPUT
        note = None
    elif a.task == 'feedback':
        deps = [EXP / x for x in FEEDBACK_DEPS] + [ALEX, PROFILES]
        cmd = [EXP / FEEDBACK_DEPS[0], '--catalog', ALEX, '--profiles', PROFILES, '--k', a.k, '--rounds', a.rounds]
        expected = FEEDBACK_OUTPUT
        note = None
    else:
        batch = artifact(a.batch,'profiles')
        deps = [EXP / 'benchmark_missing_metadata_v2.py', CAT] + [batch / x for x in VIS_INPUT]
        cmd = [EXP / 'benchmark_missing_metadata_v2.py', '--catalog', CAT, '--batch-dir', batch, '--k', a.k, '--visual-weight', a.visual_weight, '--metadata-weighting', a.metadata_weighting]
        expected = VIS_OUTPUT
        note = f'Input batch: {a.batch}\nRecording quality has not been independently verified by this runner.\n'
        source = batch / 'PROVENANCE.txt'
        if source.is_file():
            note += '\nSource provenance (verbatim):\n' + source.read_text(encoding='utf-8-sig') + '\n'
        else:
            note += '\nNo standalone source PROVENANCE.txt was found; verify recording quality before interpreting results.\n'
        # The earlier Civ VI warning must survive even if the source was omitted on disk.
        if batch.is_dir() and (batch / 'steam_visual_profiles.csv').is_file():
            import csv
            with (batch / 'steam_visual_profiles.csv').open(encoding='utf-8-sig', newline='') as f:
                civ = any(row.get('game_id') == 'civilization_6' or row.get('steam_app_id') == '289070' for row in csv.DictReader(f))
            if civ:
                note += '\nCivilization VI present: the original all-frame Civ VI export contains promotional, cinematic and older-title footage. Treat as exploratory unless a different representative source is explicitly documented.\n'
        if a.note:
            note += '\nOperator note: ' + a.note + '\n'
    require(deps)
    command = [sys.executable, '-u', *map(str, cmd), '--output', str(out)]
    manifest = {'task': a.task, 'command': command, 'input_sha256': {str(x.relative_to(ROOT)): sha(x) for x in deps}, 'arguments': vars(a)}
    print('Running:', subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, cwd=ROOT, check=True)
    if note is not None and out.is_dir():
        with (out / 'PROVENANCE.txt').open('x', encoding='utf-8') as f:
            f.write(note)
    # Some benchmark scripts exit normally with coverage only. Never package these as complete.
    require([out / x for x in expected])
    # Parse the benchmark's configuration and ensure summary contains a data row.
    json.loads((out / ('config.json' if a.task != 'multimodal' else 'experiment.json')).read_text(encoding='utf-8'))
    summary = out / ('summary.csv' if a.task != 'multimodal' else 'retrieval_summary.csv')
    with summary.open(encoding='utf-8-sig') as f:
        if not f.readline().strip() or not f.readline().strip():
            raise ValueError('No evaluated results in summary')
    with (out / 'workflow_run.json').open('x', encoding='utf-8') as f:
        json.dump(manifest, f, indent=2)
    archive(out)


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        print(f'ERROR: {exc}\nStopped; existing research outputs preserved.', file=sys.stderr)
        sys.exit(1)
