"""Native 4k target; set UNIDRAFT_MODEL_ROOT to your pretrained asset directory."""
import os
from mmengine.config import read_base
from src.models.harmon_dev import HarmonDev

with read_base():
    from ...Harmon.configs.models.qwen2_5_1_5b_kl16_mar_h import model

model_root = os.environ.get('UNIDRAFT_MODEL_ROOT', 'Harmon/checkpoints')
model.update(type=HarmonDev, pretrained_pth=model_root + '/harmon_1.5b.pth',
             freeze_llm=False, freeze_mar_encoder=False, freeze_proj_in=False,
             freeze_mar_decoder=False, freeze_proj_out=False,
             loss_weights=dict(image2text=1., depth=1., recon=1., mask=1.))
model['vae']['ckpt_path'] = model_root + '/kl16.ckpt'
model['llm'].update(pretrained_model_name_or_path=model_root + '/Qwen2.5-1.5B-Instruct',
                    attn_implementation='sdpa')
model['tokenizer']['pretrained_model_name_or_path'] = model_root + '/Qwen2.5-1.5B-Instruct'
