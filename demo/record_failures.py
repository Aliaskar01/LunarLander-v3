"""Replay three recorded test crashes without changing models or evaluation data.

Run from the project folder: python -B demo/record_failures.py
Requires requirements-artifacts.txt. Output is a diagnostic selection, not an
unbiased sample of policy performance. Existing outputs are not overwritten.
"""
import csv
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiment import setup, load_agent, environment, episode

FPS = 50
CASES = [(22, 9000015), (33, 9000014), (33, 9000025)]
NAVY = '#142B3E'
MUTED = '#B9CCD8'
TEAL = '#83D0CB'
RED = '#FF947F'


def font(size, bold=False):
    try:
        return ImageFont.truetype('arialbd.ttf' if bold else 'arial.ttf', size)
    except OSError:
        return ImageFont.truetype('DejaVuSans.ttf', size)


def card(title, lines):
    canvas = Image.new('RGB', (1280, 720), NAVY)
    draw = ImageDraw.Draw(canvas)
    draw.text((70, 95), 'LUNARLANDER-v3 | RL26', font=font(24, True), fill=TEAL)
    draw.text((70, 175), title, font=font(48, True), fill='white')
    for index, line in enumerate(lines):
        draw.text((70, 280 + index * 63), line, font=font(27), fill=MUTED)
    return np.asarray(canvas)


def main():
    output = ROOT / 'demo' / 'failed_landings.mp4'
    if output.exists() or output.with_suffix('.json').exists():
        raise FileExistsError('Failure recording already exists; choose a new output filename.')
    setup(0)
    results = []
    frame_count = 0
    with imageio.get_writer(str(output), fps=FPS, codec='libx264', quality=8,
                            macro_block_size=1, pixelformat='yuv420p') as writer:
        def append(frame, count=1):
            nonlocal frame_count
            for _ in range(count):
                writer.append_data(frame)
            frame_count += count

        append(card('Observed failed landings', [
            'Three actual crashes from validation-selected DQN checkpoints.',
            'Greedy policy | Original physics | Real-time playback (50 FPS)',
            'Cases selected after evaluation to illustrate failure modes.',
            'This compilation does not estimate the overall failure rate.'
        ]), 2 * FPS)

        for index, (training_seed, scenario) in enumerate(CASES, 1):
            model_path = ROOT / 'runs' / f'seed_{training_seed}' / 'best_model.pth'
            csv_path = model_path.parent / 'test_episodes.csv'
            with csv_path.open(newline='', encoding='utf-8') as stream:
                reference = next(row for row in csv.DictReader(stream)
                                 if int(row['environment_seed']) == scenario)
            assert reference['outcome'] == 'crash'
            agent, metadata = load_agent(model_path)
            checkpoint = metadata['checkpoint_episode']
            env = environment('rgb_array')
            start_frame = frame_count
            last_frame = None

            def render(frame, total, step, terminal=False):
                nonlocal last_frame
                canvas = Image.new('RGB', (1280, 720), NAVY)
                simulation = Image.fromarray(frame).resize((960, 640), Image.Resampling.NEAREST)
                canvas.paste(simulation, (160, 80))
                draw = ImageDraw.Draw(canvas)
                draw.text((22, 10), f'DQN FAILURE CASE {index} / {len(CASES)}',
                          font=font(26, True), fill='white')
                draw.text((22, 47), f'Training seed {training_seed}  |  Checkpoint episode {checkpoint}  |  Test scenario {scenario}',
                          font=font(20), fill=MUTED)
                draw.text((20, 177), 'STEP', font=font(18, True), fill=MUTED)
                draw.text((20, 207), str(step), font=font(29, True), fill='white')
                draw.text((20, 292), 'RETURN', font=font(18, True), fill=MUTED)
                draw.text((20, 322), f'{total:.1f}', font=font(29, True), fill='white')
                draw.text((1139, 177), 'GREEDY', font=font(18, True), fill=TEAL)
                draw.text((1139, 209), 'POLICY', font=font(18, True), fill=TEAL)
                draw.text((1139, 292), '50 FPS', font=font(18), fill=MUTED)
                if terminal:
                    draw.text((1139, 420), 'CRASH', font=font(23, True), fill=RED)
                    draw.text((1139, 456), 'End frame', font=font(16), fill=MUTED)
                last_frame = np.asarray(canvas)
                return last_frame

            try:
                result = episode(env, agent, scenario,
                                 frame_callback=lambda frame, total, step: append(render(frame, total, step)))
                assert result['outcome'] == reference['outcome'] == 'crash'
                assert result['length'] == int(reference['length'])
                assert abs(result['return'] - float(reference['return'])) < 1e-5
                terminal_frame = frame_count
                append(render(env.render(), result['return'], result['length'], True), 2 * FPS)
            finally:
                env.close()
            results.append({
                'training_seed': training_seed, 'checkpoint_episode': checkpoint,
                'model': model_path.relative_to(ROOT).as_posix(),
                'reference_csv': csv_path.relative_to(ROOT).as_posix(),
                'start_seconds': start_frame / FPS,
                'terminal_hold_seconds': terminal_frame / FPS,
                'end_seconds': frame_count / FPS,
                'matches_saved_evaluation': True, **result
            })
            print(json.dumps(results[-1]), flush=True)

        lines = [f'Case {i}: training seed {r["training_seed"]}, return {r["return"]:.2f}, CRASH'
                 for i, r in enumerate(results, 1)]
        lines.append('Illustrative failure cases; see the report for aggregate results.')
        append(card('Failure-case summary', lines), 3 * FPS)
    output.with_suffix('.json').write_text(json.dumps({
        'selection': 'Three crash rows from saved test CSV files, selected after evaluation for illustration only. No checkpoint changes or retraining.',
        'fps': FPS, 'resolution': [1280, 720], 'frame_count': frame_count,
        'duration_seconds': frame_count / FPS, 'playback': 'real-time; 2-second terminal holds',
        'audio': 'none', 'episodes': results
    }, indent=2), encoding='utf-8')
    print(f'Saved {output.name}: {frame_count / FPS:.2f} seconds', flush=True)


if __name__ == '__main__':
    main()
