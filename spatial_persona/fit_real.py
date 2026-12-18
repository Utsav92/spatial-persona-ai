"""Run the OFFICIAL GNM Prediction stack (GLR -> GMR -> JAX Fitter) on an image / same-person set / video.

Thin wrapper around google/gnm examples (fit_gnm_to_image.py / fit_gnm_to_video.py); the Mitsuba visualisation step is
skipped (needs LLVM). Identity is shared over the whole clip by the official `video_preset` (PER_PERSON sharing).
"""
from __future__ import annotations
import numpy as np
from gnm.prediction import gnm_loader
from gnm.prediction.fitter import collection as collection_module, first_order_fitter, forward
from gnm.prediction.fitter import parameters as parameters_module, sample_data_loader
from gnm.prediction.fitter.losses import face_losses
from gnm.prediction.fitter.processors import box as box_processor, gmr as gmr_processor, intrinsics, landmark_weights
from gnm.prediction.fitter.processors import landmarks as landmarks_processor, pipeline as pipeline_module, pnp_initializer
from gnm.prediction.fitter.scenarios import collection_builder, presets, scenario
from gnm.prediction.models import catalog
from gnm.prediction.predictors import gmr, landmarks
from gnm.prediction.predictors.detectors import iterative_detector, sliding_window_detector
from gnm.prediction.predictors.trackers import landmark_tracker
from gnm.shape import gnm_jax, gnm_numpy

V4, HEAD = gnm_numpy.GNMMajorVersion.V4, gnm_numpy.GNMVariant.HEAD


def fit(path: str, max_frames: int | None = None, landmark_preset="vit_large", verbose=True):
    sample = sample_data_loader.load_sample(path, max_frames=max_frames) if max_frames else sample_data_loader.load_sample(path)
    sc = sample.scenario
    lm = landmarks.LandmarkModel.from_remote(version=V4, variant=HEAD, preset=catalog.LandmarkModelPreset(landmark_preset))
    gm = gmr.GMRModel.from_remote(version=V4, variant=HEAD, preset=catalog.GMRModelPreset.VIT_LARGE, signature="inference_with_camera_to_image")
    gnm_np = gnm_loader.load_gnm_from_remote(gnm_numpy.GNM, version=V4, variant=HEAD)
    gnm_jnp = gnm_jax.GNM.from_gnm(gnm_np)
    builder = collection_builder.CollectionBuilder.from_scenario(sc, gnm_np=gnm_np, image_processor=sample.image_processor)
    if sc == scenario.Scenario.SINGLE_PERSON_VIDEO:
        tracker = landmark_tracker.LandmarkTracker(model=lm, detector=sliding_window_detector.SlidingWindowDetector(model=lm), verbose=verbose)
        boxp, refine = box_processor.DetectorTrackerBoxProcessor(tracker=tracker), 1
    else:
        boxp, refine = box_processor.IndependentImageBoxProcessor(detector=iterative_detector.IterativeDetector(model=lm)), 0
    ft = first_order_fitter.FirstOrderFitter(
        stages=presets.presets_for_scenario(sc) if hasattr(presets, "presets_for_scenario") else presets.video_preset(),
        forward_fn=lambda p, c: forward.landmark_fitting_forward(gnm_jnp=gnm_jnp, parameters=p, collection=c),
        losses=face_losses.build_face_loss(gnm_np=gnm_np), verbose=verbose)
    pipe = pipeline_module.ProcessorPipeline(processors=(
        builder.processors[0], boxp, landmarks_processor.DenseLandmarksProcessor(model=lm, refinement_steps=refine),
        *builder.processors[1:], landmark_weights.OutOfFrameWeightsProcessor(), intrinsics.IntrinsicsFromImageSizeProcessor(),
        gmr_processor.GMRProcessor(model=gm, gnm_np=gnm_np), pnp_initializer.GNMPnPInitializer(gnm_np=gnm_np), ft))
    obs, params = pipe.process(collection_module.Collection(), parameters_module.FittingParameters())
    return sample, obs, params, gnm_np
