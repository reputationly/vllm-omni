"""Run the upstream text_to_video example with a longer stage-init budget.

The 273 GiB checkpoint needs more than the 300 s default to build its
host-weight mmap plan, so raise the stage init / engine init timeouts before
the example constructs its Omni engine.
"""

import runpy
import sys

import vllm_omni.entrypoints.omni_base as omni_base

_original_init = omni_base.OmniBase.__init__


def _patched_init(self, *args, **kwargs):
    # The example passes these explicitly, so override rather than setdefault.
    kwargs["stage_init_timeout"] = 3600
    kwargs["init_timeout"] = 3600
    print(
        f"[wrap] stage_init_timeout={kwargs['stage_init_timeout']}s "
        f"init_timeout={kwargs['init_timeout']}s",
        flush=True,
    )
    return _original_init(self, *args, **kwargs)


omni_base.OmniBase.__init__ = _patched_init

sys.argv = ["text_to_video.py"] + sys.argv[1:]
runpy.run_path(
    "/app/vllm-omni/examples/offline_inference/text_to_video/text_to_video.py",
    run_name="__main__",
)
