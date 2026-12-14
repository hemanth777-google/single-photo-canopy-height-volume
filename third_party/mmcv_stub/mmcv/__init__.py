"""Stub package.

Metric3D's ``mono.utils.comm`` does ``from mmcv.utils import collect_env``
at import time even though it never calls the result during inference. The
real ``mmcv`` requires a CUDA-matched compiled build that has no wheel for
very new torch versions, so this stub provides just enough surface for the
import to succeed on CPU-only inference.
"""
