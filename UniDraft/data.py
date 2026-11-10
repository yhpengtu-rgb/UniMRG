"""Versioned paired teacher states; no benchmark data is selected implicitly."""
import json
import os
import math
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch
from torch.utils.data import Dataset
from .protocol import DATA_SCHEMA, validate_target, validate_protocol,validate_text_teacher


@lru_cache(maxsize=8)
def _read(path):
    return torch.load(path, map_location='cpu', weights_only=False)


class Trajectories(Dataset):
    def __init__(self, manifest, split='train', task='joint', dynamic_text_anchors=False, text_anchors_per_step=1,text_manifest=None,
                 pool_shuffle_seed=None,text_per_image=1):
        if task not in ('joint', 'text', 'image'):
            raise ValueError('Unknown training task')
        self.path = Path(manifest)
        self.dynamic_text_anchors = dynamic_text_anchors
        self.text_anchors_per_step = text_anchors_per_step
        if text_anchors_per_step < 1:
            raise ValueError('text_anchors_per_step must be positive')
        self.tasks = ('text', 'image') if task == 'joint' else (task,)
        if text_per_image<1 or (task!='joint' and text_per_image!=1):
            raise ValueError('text_per_image requires a positive ratio and joint training')
        task_pattern=('text',)*text_per_image+('image',) if task=='joint' else self.tasks
        task_counts=Counter(task_pattern)
        self.metadata, teacher = self._load(self.path, split, 'native_teacher')
        self.text_teacher_protocol_differences={}
        if text_manifest:
            extra_meta,extra=self._load(Path(text_manifest),split,'native_teacher')
            validate_target(self.metadata['target'],extra_meta['target'])
            self.text_teacher_protocol_differences=validate_text_teacher(extra_meta['inference_protocol'],self.metadata['inference_protocol'])
            if self.metadata['text_layers']!=extra_meta['text_layers'] or self.metadata['upstream']!=extra_meta['upstream']:
                raise ValueError('Text teacher definition differs from the image teacher')
            teacher=[r for r in teacher if r['task']!='text']+[r for r in extra if r['task']=='text']
        pools = {key: [r for r in teacher if r['task'] == key] for key in self.tasks}
        if pool_shuffle_seed is not None:
            rng = random.Random(pool_shuffle_seed)
            for rows in pools.values():
                rng.shuffle(rows)
        if any(not rows for rows in pools.values()):
            raise ValueError(f'Teacher data lacks one of the requested tasks: {self.tasks}')
        world = int(os.environ.get('WORLD_SIZE', 1))
        cycles = max(math.ceil(len(rows)/(world*task_counts[key])) for key, rows in pools.items())
        self.expected_trajectory_files = {f'{key}/native_teacher': {r['_path'] for r in rows}
                                          for key, rows in pools.items()}
        self.rows = []
        used = Counter()
        # Rank-striding preserves task order while dividing each teacher pool.
        for _ in range(cycles):
            for key in task_pattern:
                pool = pools[key]
                for rank in range(world):
                    self.rows.append(pool[(used[key]*world+rank) % len(pool)])
                used[key] += 1
        self.schedule = dict(tasks=list(self.tasks), on_policy_ratio=0.,
            task_pattern=list(task_pattern), text_per_image=text_per_image,
            pool_shuffle_seed=pool_shuffle_seed,
            pool_records={f'teacher/{key}':len(rows) for key,rows in pools.items()},
            pool_unique_files={key:len(files) for key,files in self.expected_trajectory_files.items()},
            cycle_length_per_rank=len(self.rows)//world,
            counts_per_rank=dict(Counter(f"{r['task']}/{r['source']}" for r in self.rows[::world])))

    @staticmethod
    def _load(path, split, expected_source):
        meta = json.loads((path.parent / 'dataset.json').read_text())
        if meta.get('schema') != DATA_SCHEMA:
            raise ValueError('Legacy/incompatible trajectories; recollect with the repaired v2 sampler')
        if meta['split'] != split or not meta.get('completed'):
            raise ValueError('Trajectory split mismatch or collection incomplete')
        validate_target(meta['target'], meta['target'])
        validate_protocol(meta['inference_protocol'], meta['inference_protocol'])
        rows = [json.loads(x) for x in path.read_text().splitlines() if x.strip()]
        if not rows or any(r['split'] != split or r.get('source') != expected_source for r in rows):
            raise ValueError('Missing or mixed split/trajectory sources')
        for row in rows:
            row['_path'] = str((path.parent / row['file']).resolve())
        return meta, rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        item = _read(row['_path'])
        if row['task'] == 'text':
            if self.text_anchors_per_step > 1:
                available = item['answer'].shape[1]-1
                anchors = torch.randperm(available)[:self.text_anchors_per_step]
                return dict(task='text',source=row['source'],features=item['features'],
                            answer=item['answer'],prefix_length=item['prefix_length'],anchors=anchors,trajectory_file=row['_path'])
            anchor, count = row['anchor'], row['count']
            if self.dynamic_text_anchors:
                # Re-sample only from the legal teacher continuation.
                anchor = int(torch.randint(item['answer'].shape[1]-1, (1,)))
                count = min(self.metadata['inference_protocol']['block_size'],
                            item['answer'].shape[1]-anchor-1)
            end = item['prefix_length'] + anchor
            return dict(task='text', source=row['source'], features=item['features'][:, :end],
                        anchor_id=item['answer'][:, anchor:anchor+1],
                        labels=item['answer'][:, anchor+1:anchor+1+count], anchor_position=anchor,trajectory_file=row['_path'])
        return dict(item, task='image', source=row['source'],trajectory_file=row['_path'])


def collate_one(rows):
    if len(rows) != 1:
        raise ValueError('Variable-shape trajectory microbatch is 1; use gradient accumulation/DDP')
    return dict(data=rows[0])
