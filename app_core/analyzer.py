"""Utilities to run MinutiaeNet models on single fingerprint images."""
from __future__ import annotations

import os
from dataclasses import dataclass
from importlib import import_module
from typing import Dict, List, Optional

import cv2
import imageio.v2 as imageio
import numpy as np
from keras import backend as K
from keras.optimizers import Adam

from CoarseNet.CoarseNet_utils import label2mnt
from MinutiaeNet_utils import FastEnhanceTexture, fuse_nms, get_maps_STFT, nms, py_cpu_nms


@dataclass
class AnalysisResult:
    """Container for minutiae analysis outputs."""

    minutiae: np.ndarray
    segmentation_mask: np.ndarray
    orientation_map: np.ndarray
    enhanced_image: np.ndarray
    processed_image: np.ndarray

    def to_serializable(self) -> Dict[str, object]:
        """Convert outputs to JSON serialisable structures."""
        minutiae_list: List[Dict[str, float]] = [
            {
                "y": float(row[0]),
                "x": float(row[1]),
                "orientation": float(row[2]),
                "score": float(row[3]),
            }
            for row in self.minutiae
        ]
        return {
            "minutiae": minutiae_list,
            "segmentation_mask": self.segmentation_mask.astype(np.uint8).tolist(),
            "orientation_map": self.orientation_map.astype(np.float32).tolist(),
            "enhanced_image": self.enhanced_image.astype(np.float32).tolist(),
        }


class MinutiaeAnalyzer:
    """Helper class to load MinutiaeNet models and analyse fingerprint images."""

    def __init__(
        self,
        coarse_model_path: str,
        fine_model_path: Optional[str] = None,
        use_finenet: bool = True,
        gpu_devices: Optional[str] = "0",
    ) -> None:
        self._configure_backend(gpu_devices)
        model_module = import_module("CoarseNet.CoarseNet_model")
        coarse_net_factory = model_module.CoarseNetmodel
        self._fuse_orientation = model_module.fuse_minu_orientation
        self.coarse_model = coarse_net_factory((None, None, 1), coarse_model_path, mode="deploy")
        self.use_finenet = use_finenet and fine_model_path is not None
        self.fine_model = None
        if self.use_finenet:
            FineNetmodel = model_module.FineNetmodel
            self.fine_model = FineNetmodel(num_classes=2, pretrained_path=fine_model_path, input_shape=(224, 224, 3))
            self.fine_model.compile(loss="categorical_crossentropy", optimizer=Adam(lr=0), metrics=["accuracy"])

    @staticmethod
    def _configure_backend(gpu_devices: Optional[str]) -> None:
        os.environ.setdefault("KERAS_BACKEND", "tensorflow")
        if gpu_devices is not None:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_devices)
        config = K.tf.ConfigProto(gpu_options=K.tf.GPUOptions(allow_growth=True))
        sess = K.tf.Session(config=config)
        K.set_session(sess)

    def analyse_image(self, image_path: str, use_finenet: Optional[bool] = None) -> AnalysisResult:
        """Run CoarseNet (and optionally FineNet) on a single image file."""
        image = imageio.imread(image_path, pilmode="L")
        processed_image = self._prepare_image(image)
        dir_map = self._estimate_orientation(processed_image)
        network_input = processed_image.reshape((1, processed_image.shape[0], processed_image.shape[1], 1))

        outputs = self.coarse_model.predict(network_input)
        (
            _enh_img,
            _enh_img_imag,
            enh_img_real,
            _ori_out_1,
            _ori_out_2,
            seg_out,
            mnt_o_out,
            mnt_w_out,
            mnt_h_out,
            mnt_s_out,
        ) = outputs

        seg_mask = self._postprocess_segmentation(seg_out)
        minutiae = self._extract_minutiae(
            processed_image,
            seg_mask,
            mnt_s_out,
            mnt_w_out,
            mnt_h_out,
            mnt_o_out,
            dir_map,
            use_finenet,
        )

        final_mask = self._resize_mask(seg_mask, processed_image.shape)
        orientation_map = dir_map.astype(np.float32)
        enhanced_image = self._prepare_enhanced_image(enh_img_real)

        return AnalysisResult(
            minutiae=minutiae,
            segmentation_mask=final_mask,
            orientation_map=orientation_map,
            enhanced_image=enhanced_image,
            processed_image=processed_image,
        )

    def _prepare_image(self, image: np.ndarray) -> np.ndarray:
        if image.ndim == 3:
            image = image[:, :, 0]
        img_size = np.array(image.shape, dtype=np.int32) // 8 * 8
        cropped = image[: img_size[0], : img_size[1]]
        return cropped.astype(np.uint8)

    def _estimate_orientation(self, image: np.ndarray) -> np.ndarray:
        texture_img = FastEnhanceTexture(image, sigma=2.5, show=False)
        dir_map, _ = get_maps_STFT(texture_img, patch_size=64, block_size=16, preprocess=True)
        return dir_map

    def _postprocess_segmentation(self, seg_out: np.ndarray) -> np.ndarray:
        seg_map = np.squeeze(seg_out)
        seg_map = 1 - np.round(seg_map)
        seg_map = seg_map.astype(np.uint8)
        for size in (10, 7, 5):
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (size, size))
            morph_type = cv2.MORPH_CLOSE if size == 10 else cv2.MORPH_OPEN if size == 7 else cv2.MORPH_DILATE
            if morph_type == cv2.MORPH_CLOSE or morph_type == cv2.MORPH_OPEN:
                seg_map = cv2.morphologyEx(seg_map, morph_type, kernel)
            else:
                seg_map = cv2.dilate(seg_map, kernel)
        return seg_map.astype(np.float32)

    def _extract_minutiae(
        self,
        original_image: np.ndarray,
        seg_mask: np.ndarray,
        mnt_s_out: np.ndarray,
        mnt_w_out: np.ndarray,
        mnt_h_out: np.ndarray,
        mnt_o_out: np.ndarray,
        dir_map: np.ndarray,
        use_finenet: Optional[bool],
    ) -> np.ndarray:
        from MinutiaeNet_utils import fuse_nms, nms, py_cpu_nms

        final_threshold = 0.45
        early_threshold = final_threshold + 0.05

        seg_binary = np.round(seg_mask)
        minutiae = np.empty((0, 4), dtype=np.float32)

        while final_threshold >= 0:
            mnt = label2mnt(
                np.squeeze(mnt_s_out) * seg_binary,
                mnt_w_out,
                mnt_h_out,
                mnt_o_out,
                thresh=early_threshold,
            )
            mnt_nms_1 = py_cpu_nms(mnt, 0.5)
            mnt_nms_2 = nms(mnt)
            if mnt_nms_1.shape[0] > 4 and mnt_nms_2.shape[0] > 4:
                break
            final_threshold -= 0.05
            early_threshold -= 0.05

        from MinutiaeNet_utils import fuse_nms

        mnt_nms = fuse_nms(mnt_nms_1, mnt_nms_2)
        mnt_nms = mnt_nms[mnt_nms[:, 3] > early_threshold]

        minutiae = self._refine_with_finenet(original_image, mnt_nms, use_finenet)
        if minutiae.size > 0:
            self._fuse_orientation(dir_map, minutiae, mode=3)
            minutiae = minutiae[minutiae[:, 3] > final_threshold]
        return minutiae.astype(np.float32)

    def _refine_with_finenet(
        self,
        original_image: np.ndarray,
        minutiae: np.ndarray,
        use_finenet: Optional[bool],
    ) -> np.ndarray:
        if minutiae.size == 0:
            return minutiae

        if use_finenet is None:
            use_finenet = self.use_finenet

        if not use_finenet or self.fine_model is None:
            return minutiae

        refined: List[np.ndarray] = []
        patch_radius = 22
        for idx in range(minutiae.shape[0]):
            try:
                x_begin = int(minutiae[idx, 1]) - patch_radius
                y_begin = int(minutiae[idx, 0]) - patch_radius
                patch = original_image[x_begin : x_begin + 2 * patch_radius, y_begin : y_begin + 2 * patch_radius]
                if patch.size == 0:
                    refined.append(minutiae[idx, :])
                    continue
                patch = cv2.resize(patch, dsize=(224, 224), interpolation=cv2.INTER_NEAREST)
                patch_rgb = np.stack([patch] * 3, axis=-1)
                patch_rgb = np.expand_dims(patch_rgb, axis=0)
                [prob] = self.fine_model.predict(patch_rgb)
                prob_value = float(prob[0])
                minutiae_with_score = minutiae[idx, :].copy()
                minutiae_with_score[3] = (4 * minutiae_with_score[3] + prob_value) / 5
                refined.append(minutiae_with_score)
            except Exception:
                refined.append(minutiae[idx, :])
        return np.array(refined, dtype=np.float32)

    def _resize_mask(self, seg_mask: np.ndarray, image_shape: Iterable[int]) -> np.ndarray:
        from scipy import ndimage

        zoom_factors = [float(image_shape[0]) / seg_mask.shape[0], float(image_shape[1]) / seg_mask.shape[1]]
        return ndimage.zoom(np.round(seg_mask), zoom_factors, order=0).astype(np.uint8)

    def _prepare_enhanced_image(self, enh_img_real: np.ndarray) -> np.ndarray:
        enhanced = np.squeeze(enh_img_real)
        if enhanced.ndim == 3 and enhanced.shape[-1] == 1:
            enhanced = enhanced[:, :, 0]
        return enhanced.astype(np.float32)
