from .agent.preprocess import MERGE_THRESHOLDS


_MERGE_DEFAULT = MERGE_THRESHOLDS["viclip"]
_MERGE_ENCODERS = [("极速 · CPUBone-Nano", "mobilenet"), ("精细 · CPUBone-Nano + ViCLIP", "viclip")]
_MERGE_LABELS = {key: label for label, key in _MERGE_ENCODERS}
_PREP_SLIDERS = {
    'scene_th': (.1, .9, .05, .7), 'smart_th': (.2, .8, .05, .5),
    'min_clip_d': (.5, 5, .5, 1.), 'max_clip_d': (0, 60, 5, 0.),
    'black_th': (.02, .3, .01, .10), 'freeze_d': (.5, 10, .5, 1.5),
    'blur_th': (.05, .4, .01, .15), 'motion_sensitivity': (0, 1, .05, .5),
    'repeat_strength': (0, 1, .05, 0.), 'merge_threshold': (0, 1, .001, _MERGE_DEFAULT),
}
_PREP_CHECKS = {'use_black': True, 'use_freeze': True, 'use_blur': True, 'use_motion': False,
                'merge_continuity': False}
