_base_ = [
    __import__('gplqdet.config_defaults', fromlist=['mmdet_config']).mmdet_config(
        'mask-rcnn_swin-s-p4-w7_fpn_amp-ms-crop-3x_coco.py')
]

custom_imports = dict(imports=['gplqdet'], allow_failed_imports=False)

_os = __import__('os')
_ast = __import__('ast')
data_root = _os.environ.get('GPLQDET_DATA_ROOT')
if data_root is None:
    _defaults = __import__('gplqdet.config_defaults', fromlist=['default_coco_root'])
    data_root = _defaults.default_coco_root()
if not data_root.endswith('/'):
    data_root = data_root + '/'
allow_train_fallback = _os.environ.get('GPLQDET_ALLOW_TRAIN_FALLBACK', '0') == '1'
attn_bits = int(_os.environ.get('GPLQDET_ATTN_BITS', '8'))
final_pred_bits = int(_os.environ.get('GPLQDET_FINAL_PRED_BITS', '8'))

if not 2 <= attn_bits <= 8:
    raise ValueError(f'GPLQDET_ATTN_BITS must be in [2, 8], got {attn_bits}.')
if not 2 <= final_pred_bits <= 8:
    raise ValueError(
        f'GPLQDET_FINAL_PRED_BITS must be in [2, 8], got {final_pred_bits}.')

if _os.path.isdir(data_root + 'train2017'):
    train_img_prefix = 'train2017/'
else:
    train_img_prefix = 'images/train2017/'

if _os.path.isdir(data_root + 'val2017'):
    _val_img_prefix = 'val2017/'
else:
    _val_img_prefix = 'images/val2017/'

has_val_images = _os.path.isdir(data_root + _val_img_prefix)
if has_val_images:
    val_img_prefix = _val_img_prefix
    val_ann_file = data_root + 'annotations/instances_val2017.json'
elif allow_train_fallback:
    val_img_prefix = train_img_prefix
    val_ann_file = data_root + 'annotations/instances_train2017.json'
else:
    raise FileNotFoundError(
        f'Expected COCO val2017 images under {data_root + _val_img_prefix}. '
        'Set GPLQDET_ALLOW_TRAIN_FALLBACK=1 only for smoke-path debugging.')

compensation_images = int(_os.environ.get('GPLQDET_COMP_IMAGES', '512'))
max_tokens_per_batch = int(_os.environ.get('GPLQDET_QWT_MAX_TOKENS_PER_BATCH', '0'))
max_compensation_blocks = int(_os.environ.get('GPLQDET_QWT_MAX_BLOCKS', '0'))
calibration_indices_raw = _os.environ.get('GPLQDET_CALIB_INDICES', '')
calibration_indices = (
    _ast.literal_eval(calibration_indices_raw) if calibration_indices_raw else None)

final_pred_modules = (
    'rpn_head.rpn_cls',
    'rpn_head.rpn_reg',
    'roi_head.bbox_head.fc_cls',
    'roi_head.bbox_head.fc_reg',
    'roi_head.mask_head.conv_logits',
)

train_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        data_prefix=dict(img=train_img_prefix),
        indices=calibration_indices))
val_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img=val_img_prefix)))
test_dataloader = dict(
    dataset=dict(
        data_root=data_root,
        ann_file=val_ann_file,
        data_prefix=dict(img=val_img_prefix)))
val_evaluator = dict(ann_file=val_ann_file)
test_evaluator = val_evaluator

custom_hooks = [
    dict(
        type='GPLQDetectionStage2Hook',
        act_skip_modules=(),
        act_channel_wise=True,
        act_quant_cfg=dict(
            nbits=4,
            signed=True,
            offset=False,
            learned=True,
            mixpre=False,
            module_overrides=[
                dict(match='.attn.qkv', nbits=attn_bits, channel_wise=True),
                *[
                    dict(match=module_name, nbits=final_pred_bits)
                    for module_name in final_pred_modules
                ],
            ],
            window_msa_overrides=dict(
                qkv_nbits=attn_bits,
                qkv_channel_wise=True,
                proj_nbits=attn_bits,
                proj_channel_wise=True,
                matmul_nbits=attn_bits,
                matmul_channel_wise=False,
            ),
        ),
        weight_skip_modules=(),
        weight_quant_cfg=dict(
            n_bits=4,
            channel_wise=True,
            module_overrides=[
                *[
                    dict(match=module_name, n_bits=final_pred_bits, channel_wise=True)
                    for module_name in final_pred_modules
                ],
            ],
        ),
        compensation_cfg=dict(
            enabled=True,
            images=compensation_images,
            max_tokens_per_batch=max_tokens_per_batch,
            max_blocks=max_compensation_blocks,
            ridge_lambda=1e-4,
        ))
]
