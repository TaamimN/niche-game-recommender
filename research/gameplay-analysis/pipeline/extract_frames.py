"""Sample timestamped video frames and build contact sheets for annotation."""

# Direct-file and module invocation share the same project root.
import sys as _layout_sys
from pathlib import Path as _LayoutPath
_layout_sys.path.insert(0, str(_LayoutPath(__file__).resolve().parents[1]))

import argparse
import math
from pathlib import Path

import cv2
from PIL import Image, ImageDraw, ImageFont


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--video', type=Path, required=True)
    parser.add_argument('--interval', type=int, default=30, help='Seconds between frames (default 30).')
    parser.add_argument('--output', type=Path, help='New output directory; defaults to samples/VIDEO_STEM_analysis next to this script.')
    parser.add_argument('--no-contact-sheets', action='store_true', help='Extract frames only; batch sheets are generated on demand.')
    args = parser.parse_args()
    if args.interval < 1:
        parser.error('--interval must be a positive integer.')
    if not args.video.is_file():
        parser.error(f'Video not found: {args.video}')
    from config.workspace_paths import ROOT as project_dir
    output = args.output or project_dir / 'samples' / (args.video.stem + '_analysis')
    if output.exists():
        parser.error(f'Output directory already exists: {output}. Use --output with a new directory to avoid mixing frames.')
    cap = cv2.VideoCapture(str(args.video))
    try:
        if not cap.isOpened():
            raise RuntimeError(f'OpenCV could not decode {args.video}')
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if not math.isfinite(fps) or not math.isfinite(count) or fps <= 0 or count <= 0:
            raise RuntimeError('Could not determine video duration from metadata.')
        duration = count / fps
        frames_dir = output / 'frames'
        sheets_dir = output / 'contact_sheets'
        frames_dir.mkdir(parents=True)
        if not args.no_contact_sheets: sheets_dir.mkdir()
        print(f'Video duration: {duration/60:.2f} minutes; sampling every {args.interval} seconds.', flush=True)
        paths = []
        missed = []
        for t in range(0, math.ceil(duration), args.interval):
            if not cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000):
                missed.append(t)
                continue
            ok, frame = cap.read()
            if not ok:
                missed.append(t)
                continue
            path = frames_dir / f'frame_{t:05d}.jpg'
            if not cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise RuntimeError(f'Could not write {path}')
            paths.append((t, path))
            print(f'Extracted frame at {t}s', flush=True)
    finally:
        cap.release()
    if not paths:
        raise RuntimeError('No frames could be extracted.')
    if args.no_contact_sheets:
        print(f'Saved {len(paths)} frames; no contact sheets. Missed timestamps: {missed}')
        return
    w, h, header = 640, 360, 30
    try:
        font = ImageFont.truetype('DejaVuSans.ttf', 16)
    except OSError:
        font = ImageFont.load_default()
    for start in range(0, len(paths), 9):
        sheet = Image.new('RGB', (3*w, 3*(h+header)), 'black')
        draw = ImageDraw.Draw(sheet)
        for i, (t, path) in enumerate(paths[start:start+9]):
            with Image.open(path) as src:
                image = src.convert('RGB')
            image.thumbnail((w,h))
            x,y = (i%3)*w, (i//3)*(h+header)
            sheet.paste(image, (x+(w-image.width)//2,y+header+(h-image.height)//2))
            draw.text((x+8,y+6), f'{path.stem} | {t//60:02d}:{t%60:02d}', font=font, fill='white')
        sheet.save(sheets_dir / f'sheet_{start//9:03d}.jpg', quality=95)
    print(f'Saved {len(paths)} frames and {math.ceil(len(paths)/9)} contact sheets.')
    if missed:
        print(f'Warning: could not extract these timestamps (seconds): {missed}')
    print(f'Frames: {frames_dir.resolve()}\nContact sheets: {sheets_dir.resolve()}')


if __name__ == '__main__':
    main()
