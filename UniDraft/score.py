"""Reuse the existing image scorer, saving results without editing experiment tables."""
if __package__ in (None, ''):
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import score_pixel

import UniDraft

score_pixel.__doc__ = __doc__


def main():
    if '--help' in sys.argv or '-h' in sys.argv:
        return score_pixel.main()
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--image-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path)
    args, _ = parser.parse_known_args()
    manifest = json.loads(args.image_dir.with_name(args.image_dir.name+'.pixel_run.json').read_text())
    prompts = dict(score_pixel.PROMPTS)
    prompts[manifest['benchmark']] = Path(manifest['prompts'])
    if args.output_dir is None:
        sys.argv.extend(['--output-dir', str(args.image_dir.parent/'scores')])
    with patch.object(score_pixel, 'PROMPTS', prompts), patch.object(score_pixel, 'DATA', UniDraft.ROOT/'Benchmark'), \
         patch.object(score_pixel, '_record_score_row', return_value=None), patch.object(score_pixel, 'update_record'):
        score_pixel.main()


if __name__ == '__main__':
    main()
