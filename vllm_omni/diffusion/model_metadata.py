# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class DiffusionModelMetadata:
    # Keep serving-facing capability metadata in a lightweight shared module so
    # config/model plumbing can read it without importing concrete pipelines.
    supports_multimodal_inputs: bool = False
    max_multimodal_image_inputs: int | None = None
    supports_mixed_reference_inputs: bool = False
    supports_multiview_reference_inputs: bool = False
    # Multipart controls are exposed as ``control_reference`` plus
    # ``control_type`` by the video API.  A pipeline that opts in receives the
    # persisted upload through ``extra_args[control_type]["control_path"]``.
    supported_control_upload_types: tuple[str, ...] = ()
    attention_mask_free: bool = False
    # Whether a reference image is put onto the generated canvas before it
    # reaches the pipeline. True is the historical serving behaviour and stays
    # the default; a model whose reference images carry a geometry of their own
    # sets it False, or the canvas silently rewrites the reference's aspect
    # ratio. See `reference_images_bind_output_canvas` below, which lets a
    # startup-level contract override it for models that have one.
    reference_images_bind_output_canvas: bool = True

    default_attention_backends: tuple[tuple[int | None, str], ...] = ()
    final_output_type: str | None = None
    # Additional generation outputs for the default topology (e.g. Cosmos3
    # can return images even though its default output is video).
    additional_output_types: tuple[str, ...] = ()
    # Whether a standalone audio output is served through /v1/audio/generate.
    supports_audio_generation: bool = False
    # Whether ``/v1/videos`` accepts source media plus per-token video/audio
    # noise masks for latent initialization. Unknown pipelines must remain
    # opted out so uploaded files never reach a model that cannot consume them.
    supports_latent_mask_editing: bool = False
    # Whether ``/v1/videos`` accepts the ``timeline_guides`` manifest plus
    # ``guide_files`` uploads, forwarded as ``multi_modal_data["timeline_guides"]``.
    supports_timeline_guides: bool = False
    # Whether the pipeline keeps finished clips' latents under
    # ``extra_args["latent_cache_key"]`` and accepts ``extra_args["continue_from"]``
    # to continue one; the video API tags requests with their job id.
    supports_latent_continuation: bool = False
    # Whether ``/v1/images/segmentations`` may serve this model: it takes one
    # image plus text/box prompts and returns a ``segmentation`` payload.
    supports_segmentation: bool = False
    # Whether ``/v1/videos/segmentations`` may serve this model: it takes one
    # video path plus text prompts and returns a ``video_segmentation`` payload.
    supports_video_segmentation: bool = False
    # Whether ``/v1/videos/depth`` may serve this model: it takes one video path
    # and returns a ``video_depth`` payload of per-frame depth maps.
    supports_video_depth: bool = False
    supports_video_bodies: bool = False
    # Frame rate at which the worker muxes a pre-encoded MP4. When set, the video
    # API's complete-MP4 requests pre-encode on the worker unless they opt out,
    # ask for another frame rate, or enable frame interpolation.
    preencode_mp4_default_fps: float | None = None
    # Leave seconds-to-frames conversion to the pipeline when FPS is omitted.
    uses_model_fps_for_video_duration: bool = False

    def default_attention_backend(self, capability_major: int | None) -> str | None:
        """This model's default attention backend for a CUDA ``capability_major``, or platform-wide for ``None``."""
        mapping = dict(self.default_attention_backends)
        if capability_major is not None and capability_major in mapping:
            return mapping[capability_major]
        return mapping.get(None)


# ``extra_args`` keys that only name a request (the video API's job-id tag for
# ``supports_latent_continuation``) and never change its forward schedule, so
# requests differing only in them may share a DLO data-parallel wave.
REQUEST_IDENTITY_EXTRA_ARGS = frozenset({"latent_cache_key"})


# FLUX.2 Klein supports up to four reference images.
FLUX2_KLEIN_MAX_INPUT_IMAGES = 4
QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES = 4
# Qwen-Image 2.1 image-conditioned generation accepts up to 10 reference images,
# matching the official model card. Each condition image adds its own latent block to
# the joint sequence, so the prefix KV cache grows linearly with the count. Measured on
# 4xA100-40G with Ulysses SP4 at the default 1024-px condition resolution: ~10.7 GiB of
# peak memory per extra image, summed over the four ranks (93.7 / 115.3 / 136.3 / 157.8
# GiB at N=2/4/6/8). That matches the arithmetic -- 32 layers x 4096 latent tokens x
# 32 heads x 128 dim x 2 (K+V) x 2 bytes = 2.0 GiB per rank, and Ulysses replicates the
# prefix on every rank instead of sharding it -- plus activations. Callers that hit the
# ceiling should lower `condition_resolution`; the engine no longer caps them at 4.
QWEN_IMAGE_21_MAX_INPUT_IMAGES = 10
# Upstream HunyuanImage-3.0 "Multi-Image Fusion" caps reference images at 3.
HUNYUAN_IMAGE3_MAX_INPUT_IMAGES = 3
# Boogu-Image editing (TI2I) supports a single reference image for now.
BOOGU_IMAGE_MAX_INPUT_IMAGES = 1
FLUX3_MAX_INPUT_IMAGES = 10
# SenseNova-U1 / U1.5 img2img takes several reference images: the pipeline emits
# the upstream ``Image-1:<image>`` ... prefix and splits a pixel budget across
# them (``_prepare_input_images``). Upstream states no maximum -- its reference
# harness takes ``--image`` with ``nargs="+"`` and never validates the count --
# so this is purely a serving-side admission limit. Nine leaves each reference
# ~1365x1365 of the budget, well above the 512x512 min_pixels floor; the largest
# example in upstream's u1.5 best-practices doc uses five.
SENSENOVA_U1_MAX_INPUT_IMAGES = 9


_DIFFUSION_MODEL_METADATA: dict[str, DiffusionModelMetadata] = {
    "ViduS3Pipeline": DiffusionModelMetadata(
        final_output_type="video",
        default_attention_backends=((None, "TORCH_SDPA"),),
    ),
    "StableAudioPipeline": DiffusionModelMetadata(final_output_type="audio", supports_audio_generation=True),
    "StableAudio3Pipeline": DiffusionModelMetadata(final_output_type="audio", supports_audio_generation=True),
    "LTX2TextToAudioPipeline": DiffusionModelMetadata(final_output_type="audio", supports_audio_generation=True),
    "Praxis1Pipeline": DiffusionModelMetadata(final_output_type="actions"),
    "HyNomasPipeline": DiffusionModelMetadata(final_output_type="video"),
    "HyNomasModularPipeline": DiffusionModelMetadata(final_output_type="video"),
    "SeedVR2Pipeline": DiffusionModelMetadata(supports_multimodal_inputs=True, final_output_type="video"),
    "Sam3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        supports_segmentation=True,
        supports_video_segmentation=True,
    ),
    "VideoDepthAnythingPipeline": DiffusionModelMetadata(supports_video_depth=True),
    "DepthAnything3Pipeline": DiffusionModelMetadata(supports_video_depth=True),
    "Sam3DBodyPipeline": DiffusionModelMetadata(supports_video_bodies=True),
    "Flux2KleinPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=FLUX2_KLEIN_MAX_INPUT_IMAGES,
    ),
    "QwenImageEditPlusPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=QWEN_IMAGE_EDIT_PLUS_MAX_INPUT_IMAGES,
    ),
    # Qwen-Image 2.1 handles both text-to-image (no image) and
    # image-conditioned requests through the same pipeline class.
    "QwenImage21Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=QWEN_IMAGE_21_MAX_INPUT_IMAGES,
    ),
    "HunyuanImage3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=HUNYUAN_IMAGE3_MAX_INPUT_IMAGES,
    ),
    # Shared by the Base (text-to-image) and Edit (TI2I) checkpoints, which use
    # the same ``BooguImagePipeline`` class. Text-to-image requests simply carry
    # no reference image.
    "BooguImagePipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=BOOGU_IMAGE_MAX_INPUT_IMAGES,
    ),
    "MiniMaxH3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=9,
        supports_mixed_reference_inputs=True,
        supported_control_upload_types=("canny", "depth", "hed", "mlsd", "pose", "inpaint"),
        supports_latent_mask_editing=True,
        supports_timeline_guides=True,
        supports_latent_continuation=True,
        preencode_mp4_default_fps=24.0,
        final_output_type="video",
        # H3 represents alignment padding as a second packed sequence.  The
        # packed TRTLLM backend consumes cu_seqlens and isolates that padding.
        attention_mask_free=True,
        default_attention_backends=((10, "FLASHINFER_ATTN"),),
    ),
    # The modular alias is served by MiniMaxH3Pipeline and has the same
    # Ref2VA request contract and packed-sequence layout. Every field must stay
    # in sync with it: the repository root ``model_index.json`` declares this
    # alias, so serving the checkpoint by repo id resolves here rather than to
    # ``MiniMaxH3Pipeline``.
    "MiniMaxH3ModularPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=9,
        supports_mixed_reference_inputs=True,
        supported_control_upload_types=("canny", "depth", "hed", "mlsd", "pose", "inpaint"),
        supports_latent_mask_editing=True,
        supports_timeline_guides=True,
        supports_latent_continuation=True,
        preencode_mp4_default_fps=24.0,
        final_output_type="video",
        attention_mask_free=True,
        default_attention_backends=((10, "FLASHINFER_ATTN"),),
    ),
    # MiniMax-H3-Image: t2i without references, edit with ordered references
    # ("Picture i"); it shares H3's packed layout and padding document.
    "MiniMaxH3ImagePipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        # MINIMAX_H3_IMAGE_MAX_REFERENCES in pipeline_minimax_h3_image.py.
        max_multimodal_image_inputs=16,
        final_output_type="image",
        attention_mask_free=True,
    ),
    # TaoMate-H3 is a text-prompted streaming model on the MiniMax-H3 packed
    # layout; alignment padding is a second packed document, as for H3.
    "TaoMateH3Pipeline": DiffusionModelMetadata(
        final_output_type="video",
        attention_mask_free=True,
    ),
    # Shared by U1 and U1.5 (both resolve from ``model_type == "neo_chat"``).
    # Without an entry here the serving layer read the dataclass default as "one
    # input image maximum" and rejected every multi-reference edit at the HTTP
    # boundary, before the pipeline's multi-image path could run.
    "SenseNovaU1Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=SENSENOVA_U1_MAX_INPUT_IMAGES,
    ),
    "Magi2Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "KyutaiAuraPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "SenseNovaRealitaPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
        # The 26-segment 768p sample's host-side frame array exceeds the node's
        # RAM once four ranks copy it back.  Worker-side MP4 pre-encoding keeps
        # the frames in a per-request memmap and returns a small MP4 instead.
        preencode_mp4_default_fps=24.0,
        # Realita applies its own aspect-safe "match" resize to the reference
        # image.  Do not let the serving layer stretch that geometry first.
        reference_images_bind_output_canvas=False,
    ),
    # Joint text/image-to-video-and-audio, same shape as MiniMaxH3Pipeline
    # above (an MP4 with both tracks) — declared "video" for the same reason:
    # the final container is a video file, so /v1/videos* is the right API
    # surface even though the model also produces audio.
    "Kandinsky6TI2VAPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "WanPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "Flux3Pipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=FLUX3_MAX_INPUT_IMAGES,
        final_output_type="image",
    ),
    "WanImageToVideoPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "WanVACEPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "WanS2VPipeline": DiffusionModelMetadata(
        attention_mask_free=True,
        final_output_type="video",
    ),
    "CausVidWanPipeline": DiffusionModelMetadata(final_output_type="video"),
    "WanT2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "WanI2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2DistilledPipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2T2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "LTX2I2VDMD2Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "HeliosPipeline": DiffusionModelMetadata(final_output_type="video"),
    "HeliosPyramidPipeline": DiffusionModelMetadata(final_output_type="video"),
    "HunyuanVideo15Pipeline": DiffusionModelMetadata(final_output_type="video"),
    "HunyuanVideo15ImageToVideoPipeline": DiffusionModelMetadata(final_output_type="video"),
    # One pipeline serves text-to-video and, with a first frame, image-to-video.
    "PAN2ModularPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "LingBotVideoPipeline": DiffusionModelMetadata(
        final_output_type="video",
        additional_output_types=("image",),
    ),
    # World requires causal multi-frame blocks and does not support Video's T2I mode.
    "LingBotWorldCausalDMDPipeline": DiffusionModelMetadata(final_output_type="video"),
    "LongCatVideoAvatarPipeline": DiffusionModelMetadata(final_output_type="video"),
    "MagiHumanPipeline": DiffusionModelMetadata(final_output_type="video"),
    "DreamIDOmniPipeline": DiffusionModelMetadata(final_output_type="video"),
    "Cosmos3OmniDiffusersPipeline": DiffusionModelMetadata(
        supported_control_upload_types=("edge", "blur", "depth", "seg", "wsm"),
        final_output_type="video",
        additional_output_types=("image",),
    ),
    "Cosmos3OmniPipeline": DiffusionModelMetadata(
        supported_control_upload_types=("edge", "blur", "depth", "seg", "wsm"),
        final_output_type="video",
        additional_output_types=("image",),
    ),
    "Cosmos3MultiviewPipeline": DiffusionModelMetadata(
        supports_multiview_reference_inputs=True,
        final_output_type="video",
    ),
    "Cosmos3NanoSimAutoPipeline": DiffusionModelMetadata(
        supports_multiview_reference_inputs=True,
        uses_model_fps_for_video_duration=True,
        final_output_type="video",
    ),
    "SanaVideoPipeline": DiffusionModelMetadata(final_output_type="video"),
    "SanaImageToVideoPipeline": DiffusionModelMetadata(final_output_type="video"),
    "SanaWmPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
        final_output_type="video",
    ),
    "Cosmos3NanoSimBimanualPipeline": DiffusionModelMetadata(
        supports_multimodal_inputs=True,
        max_multimodal_image_inputs=1,
    ),
}

_DIFFUSION_MODEL_METADATA_ALIASES = {
    "WanDMDPipeline": "WanPipeline",
    "LTX2TwoStagePipeline": "LTX2Pipeline",
    "LTX2DistilledOneStagePipeline": "LTX2DistilledPipeline",
    "LTX2DistilledTwoStagePipeline": "LTX2DistilledPipeline",
    "BooguImageTurboPipeline": "BooguImagePipeline",
}


def get_diffusion_model_metadata(model_class_name: str | None) -> DiffusionModelMetadata:
    # Unknown models fall back to "no special multimodal capabilities" so new
    # pipelines do not accidentally inherit limits meant for other models.
    if model_class_name is None:
        return DiffusionModelMetadata()
    metadata = _DIFFUSION_MODEL_METADATA.get(model_class_name)
    if metadata is not None:
        return metadata
    canonical_name = _DIFFUSION_MODEL_METADATA_ALIASES.get(model_class_name)
    if canonical_name is not None:
        return _DIFFUSION_MODEL_METADATA[canonical_name]
    # Some checkpoints report the HF architecture name diff from internal pipeline class name
    # (e.g. HunyuanImage3ForCausalMM, WanVACEPipeline, OmniVoice ...).
    from vllm_omni.diffusion.registry import _DIFFUSION_MODELS

    entry = _DIFFUSION_MODELS.get(model_class_name)
    if entry is not None:
        # Unpack instead of indexing so a future change to the registry tuple
        # shape fails loudly instead of silently reading the wrong element.
        _, _, pipeline_cls_name = entry
        # Note: the registry ``cls_name`` and the metadata keys are two separate
        # key spaces. Aliases whose pipeline class has no metadata entry (e.g.
        # Wan22VACEPipeline, OmniVoicePipeline) still fall back to the defaults;
        # that is not a regression, it just means no capability override.
        canonical_name = _DIFFUSION_MODEL_METADATA_ALIASES.get(pipeline_cls_name, pipeline_cls_name)
        return _DIFFUSION_MODEL_METADATA.get(canonical_name, DiffusionModelMetadata())
    return DiffusionModelMetadata()


_MINIMAX_H3_PIPELINES = ("MiniMaxH3Pipeline", "MiniMaxH3ModularPipeline")

# FL2VA keyframe resize modes that need the source aspect to reach
# ``prepare_fl2va_keyframes`` intact — a route-level prestretch would make the
# release-conditioned crop a no-op.
_FL2VA_SOURCE_ASPECT_MODES = frozenset({"official_cover_crop", "source_center_crop"})


def _minimax_h3_strategy(od_config: object | None) -> Any | None:
    """The contract this instance serves, as the serving layer can see it.

    ``None`` when the contract cannot be resolved. Every caller treats that as
    "answer what this model has always answered": an unusable contract fails
    loudly where it is *applied*, in the pipeline, with the pipeline's own
    message. Masking it here would replace a startup diagnostic with a 400 that
    blames the caller's references.

    Resolved from exactly what the pipeline resolves from — config fields plus
    ``contract_environ``, which is where the stage-scoped environment the
    serving process never had is laid back on top. Anything less makes this
    answer for a contract the worker is not running.
    """
    # Imported lazily: the serving layer must not pull a model package in just
    # to answer a capability question for a model it is not serving.
    from vllm_omni.diffusion.models.minimax_h3.strategy import contract_environ, resolve_strategy

    try:
        return resolve_strategy(
            inference_contract=getattr(od_config, "minimax_h3_inference_contract", None),
            admission_policy=getattr(od_config, "minimax_h3_admission_policy", None),
            environ=contract_environ(od_config),
        )
    except ValueError:
        return None


def reference_images_bind_output_canvas(
    model_class_name: str | None,
    od_config: object | None = None,
    *,
    task_type: str | None = None,
) -> bool:
    """Whether the serving layer should put reference images on the canvas.

    Default True, which is what every model has always done. MiniMax-H3 answers
    False for every aspect-preserving H3 policy: official short-edge, Base's
    fixed-area ceiling, and Turbo's ``match``. Stretching a reference onto the
    canvas would destroy any of those policies before the model applies it.

    The contract is resolved from the same startup inputs the pipeline reads, so
    this answers identically in an inline or an out-of-process deployment.

    Args:
        model_class_name: The resolved pipeline class name.
        od_config: The diffusion config, when the caller has one.
        task_type: The request's resolved image role when the serving layer can
            distinguish it. This matters for a combined H3 instance: FL2VA
            keyframes and Ref2VA references have independent resize policies.

    Returns:
        Whether reference images are bound to the generated canvas.
    """
    metadata = get_diffusion_model_metadata(model_class_name)
    if not metadata.reference_images_bind_output_canvas:
        return False
    if model_class_name not in _MINIMAX_H3_PIPELINES:
        return True

    strategy = _minimax_h3_strategy(od_config)
    if strategy is None:
        return True
    if str(task_type or "").lower() == "fl2va" and strategy.fl2va_keyframe_resize_mode in _FL2VA_SOURCE_ASPECT_MODES:
        # The keyframes must reach ``prepare_fl2va_keyframes`` with their source
        # aspect ratio intact. A route-level stretch makes them equal the output
        # canvas and turns the release-conditioned crop into a no-op.
        return False
    return strategy.reference_image_geometry_mode == "legacy_canvas_prestretch"


def honours_explicit_reference_order(model_class_name: str | None, od_config: object | None = None) -> bool:
    """Whether this instance can serve a caller-ordered heterogeneous reference list.

    The second capability probe of its kind, and it exists because the first one
    was not enough: an instance's contract is decided at startup, in the worker,
    while the decision to *build* an order is taken at the HTTP boundary, in a
    process that may not be the same one. ``/v1/tasks/video/`` derives
    ``reference_order`` from every non-empty ``references`` list, and a
    ``legacy`` pipeline rejects any explicit order outright — so without this,
    the most ordinary request on the DEFAULT deployment returns 200 PENDING,
    takes a queue slot, and fails inside the job.

    Default True so no other model is affected: the field only carries meaning
    where a pipeline reads it.

    Args:
        model_class_name: The resolved pipeline class name.
        od_config: The diffusion config, when the caller has one.

    Returns:
        Whether an explicit reference order will be honoured rather than rejected.
    """
    if model_class_name not in _MINIMAX_H3_PIPELINES:
        return True

    strategy = _minimax_h3_strategy(od_config)
    if strategy is None:
        return True
    return strategy.reference_order_mode == "ordered_references"


def reference_video_decode_frame_cap(
    model_class_name: str | None,
    od_config: object | None = None,
    *,
    num_frames: int | None,
) -> int | None:
    """How many frames of a reference video the HTTP layer may keep.

    The third capability probe of its kind, and the reason it is a probe rather
    than the ``reference_video_decode_spec`` classmethod next to it is that the
    classmethod is handed ``(num_frames, extra_args)`` — a *request*, with no
    config — so it cannot be contract-aware even in principle. A model class
    answers for the model; only a config answers for the instance.

    The number that matters is the one the pipeline will target, and that is the
    frame count *after* ``17 * n + 5`` alignment. Decoding to the requested
    count instead leaves the reference short of the target, and the official
    encoder then snaps its VAE input DOWN to the previous multiple: 120 frames
    kept for a 124-frame clip is encoded as 107, one whole 17-frame chunk of
    conditioning less than the reference actually carried.

    Legacy keeps the requested count, unchanged. It aligns too, but it fills the
    target by repeating frame slots rather than truncating, so the loss is a
    slot-mapping shift rather than a dropped chunk — and changing what legacy
    decodes would change what production generates, which this effort does not
    do.

    Args:
        model_class_name: The resolved pipeline class name.
        od_config: The diffusion config, when the caller has one.
        num_frames: The frame count the request asked for, or ``None``.

    Returns:
        The frame cap to decode with, or ``None`` for "keep everything".
    """
    if num_frames is None or model_class_name not in _MINIMAX_H3_PIPELINES:
        return num_frames

    strategy = _minimax_h3_strategy(od_config)
    if strategy is None or not strategy.is_official:
        return num_frames

    from vllm_omni.diffusion.models.minimax_h3.time_request import minimax_h3_align_frame_count

    return minimax_h3_align_frame_count(int(num_frames))
