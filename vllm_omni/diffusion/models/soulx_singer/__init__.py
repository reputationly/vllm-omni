# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""SoulX-Singer SVS / SVC flow-matching singing models for vLLM-Omni."""

__all__ = [
    "FlowMatchingAudioPipeline",
    "PipelineSoulXSingerSVS",
    "PipelineSoulXSingerSVC",
    "get_soulxsinger_post_process_func",
    "get_soulxsinger_pre_process_func",
    "get_soulxsinger_svc_pre_process_func",
]


def __getattr__(name: str):
    if name == "FlowMatchingAudioPipeline":
        from vllm_omni.diffusion.models.soulx_singer.pipeline_soulx_singer_base import (
            FlowMatchingAudioPipeline,
        )

        return FlowMatchingAudioPipeline
    if name == "get_soulxsinger_post_process_func":
        # Lives in the SVS module, not the base one -- importing it from base made this lazy
        # export raise ImportError the moment anything touched it.
        from vllm_omni.diffusion.models.soulx_singer.pipeline_soulx_singer_svs import (
            get_soulxsinger_post_process_func,
        )

        return get_soulxsinger_post_process_func
    if name in {"PipelineSoulXSingerSVC", "get_soulxsinger_svc_pre_process_func"}:
        from vllm_omni.diffusion.models.soulx_singer.pipeline_soulx_singer_svc import (
            PipelineSoulXSingerSVC,
            get_soulxsinger_svc_pre_process_func,
        )

        return {
            "PipelineSoulXSingerSVC": PipelineSoulXSingerSVC,
            "get_soulxsinger_svc_pre_process_func": get_soulxsinger_svc_pre_process_func,
        }[name]
    if name in {"PipelineSoulXSingerSVS", "get_soulxsinger_pre_process_func"}:
        from vllm_omni.diffusion.models.soulx_singer.pipeline_soulx_singer_svs import (
            PipelineSoulXSingerSVS,
            get_soulxsinger_pre_process_func,
        )

        return {
            "PipelineSoulXSingerSVS": PipelineSoulXSingerSVS,
            "get_soulxsinger_pre_process_func": get_soulxsinger_pre_process_func,
        }[name]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
