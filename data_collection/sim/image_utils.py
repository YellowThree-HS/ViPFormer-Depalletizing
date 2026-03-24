"""Image processing utilities for RGB, depth, and segmentation masks."""

import cv2
import numpy as np


class ImageUtils:
    """Static image processing helpers for the data collection pipeline."""

    @staticmethod
    def get_mask_id(prim_path: str, id_to_labels: dict) -> int:
        """Look up the segmentation mask ID for a given prim_path."""
        for uid, label_info in id_to_labels.items():
            if prim_path in str(label_info):
                return int(uid)
        return None

    @staticmethod
    def save_rgb(rgb_image: np.ndarray, path: str):
        """Save an RGB image (converts RGB -> BGR for OpenCV)."""
        bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        cv2.imwrite(path, bgr)

    @staticmethod
    def save_depth(depth: np.ndarray, path: str, max_depth: float = 3.0):
        """Save a depth map as a normalized grayscale visualization."""
        depth_vis = np.clip(depth, 0, max_depth)
        depth_vis = (depth_vis / max_depth * 255).astype(np.uint8)
        cv2.imwrite(path, depth_vis)

    @staticmethod
    def create_annotated_image(
        rgb_image: np.ndarray,
        mask_data: np.ndarray,
        id_to_labels: dict,
        removed_path: str,
        affected_boxes: list,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """Create an overlay image: green = removed box, red = affected boxes."""
        rgb_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        overlay = rgb_bgr.copy()

        removed_id = ImageUtils.get_mask_id(removed_path, id_to_labels)
        if removed_id is not None:
            overlay[mask_data == removed_id] = [0, 255, 0]

        for box in affected_boxes:
            box_path = box.get("path", box.get("prim_path", ""))
            affected_id = ImageUtils.get_mask_id(box_path, id_to_labels)
            if affected_id is not None:
                overlay[mask_data == affected_id] = [0, 0, 255]

        return cv2.addWeighted(rgb_bgr, alpha, overlay, 1 - alpha, 0)

    @staticmethod
    def add_camera_noise(
        image: np.ndarray,
        gaussian_std: float = None,
        shot_noise: bool = True,
        color_jitter: bool = True,
    ) -> np.ndarray:
        """
        Simulate realistic camera sensor noise on an RGB image.

        Applies shot noise (Poisson), read noise (Gaussian), and
        white-balance jitter sequentially.
        """
        img = image.astype(np.float32)

        if shot_noise:
            noise_level = np.random.uniform(0.005, 0.02)
            shot = np.random.poisson(img * noise_level) / noise_level - img
            img = img + shot * 0.075

        if gaussian_std is None:
            gaussian_std = np.random.uniform(0.5, 2.5)
        gaussian = np.random.normal(0, gaussian_std, img.shape)
        img = img + gaussian

        if color_jitter:
            color_shift = np.random.uniform(0.9875, 1.0125, 3).astype(np.float32)
            img = img * color_shift

        return np.clip(img, 0, 255).astype(np.uint8)

    @staticmethod
    def add_depth_noise(depth: np.ndarray) -> np.ndarray:
        """
        Simulate realistic depth sensor noise.

        Applies Gaussian measurement noise, distance-dependent noise,
        and random dropout (reflection failure).
        """
        noisy = depth.copy().astype(np.float32)

        gaussian_std = np.random.uniform(0.002, 0.008)
        noisy += np.random.normal(0, gaussian_std, noisy.shape)

        distance_noise = np.random.uniform(0.001, 0.003)
        noisy += np.random.normal(0, 1, noisy.shape) * noisy * distance_noise

        if np.random.random() < 0.3:
            dropout_rate = np.random.uniform(0.001, 0.005)
            mask = np.random.random(noisy.shape) < dropout_rate
            noisy[mask] = 0

        return np.maximum(noisy, 0)

    @staticmethod
    def estimate_projected_pixels(
        box_size: list,
        box_position: np.ndarray,
        camera_position: tuple,
        focal_length: float = 18.0,
        image_size: tuple = (640, 480),
        horizontal_aperture: float = 20.955,
    ) -> float:
        """
        Estimate the theoretical projected pixel count of a box in a camera view.

        Uses the view direction to determine which faces are visible, then
        computes the sum of projected face areas in pixel space via the
        pinhole camera model.
        """
        cam_pos = np.array(camera_position)
        box_pos = np.array(box_position)

        view_dir = cam_pos - box_pos
        distance = max(np.linalg.norm(view_dir), 0.1)
        view_dir = view_dir / distance

        faces = [
            (np.array([1, 0, 0]), box_size[1] * box_size[2]),
            (np.array([-1, 0, 0]), box_size[1] * box_size[2]),
            (np.array([0, 1, 0]), box_size[0] * box_size[2]),
            (np.array([0, -1, 0]), box_size[0] * box_size[2]),
            (np.array([0, 0, 1]), box_size[0] * box_size[1]),
            (np.array([0, 0, -1]), box_size[0] * box_size[1]),
        ]

        total_projected_area = 0.0
        for normal, area in faces:
            cos_theta = np.dot(view_dir, normal)
            if cos_theta > 0:
                total_projected_area += area * cos_theta

        pixels_per_meter = (focal_length / horizontal_aperture) * image_size[0] / distance
        return total_projected_area * (pixels_per_meter ** 2)

    @staticmethod
    def get_bbox_from_mask(mask: np.ndarray, mask_id: int) -> dict:
        """Compute axis-aligned bounding box from a segmentation mask."""
        binary_mask = (mask == mask_id).astype(np.uint8)
        coords = np.where(binary_mask > 0)
        if len(coords[0]) == 0:
            return None
        y1, y2 = int(coords[0].min()), int(coords[0].max())
        x1, x2 = int(coords[1].min()), int(coords[1].max())
        return {"x1": x1, "y1": y1, "x2": x2, "y2": y2}

    @staticmethod
    def create_summary_image(
        rgb_image: np.ndarray,
        mask_data: np.ndarray,
        id_to_labels: dict,
        stable_boxes: list,
        unstable_boxes: list,
        alpha: float = 0.4,
    ) -> np.ndarray:
        """Create a summary overlay: yellow = stable, blue = unstable."""
        rgb_bgr = cv2.cvtColor(rgb_image, cv2.COLOR_RGB2BGR)
        overlay = rgb_bgr.copy()

        for box in stable_boxes:
            box_path = box.get("prim_path", "")
            box_id = ImageUtils.get_mask_id(box_path, id_to_labels)
            if box_id is not None:
                overlay[mask_data == box_id] = [0, 255, 255]

        for box in unstable_boxes:
            box_path = box.get("prim_path", "")
            box_id = ImageUtils.get_mask_id(box_path, id_to_labels)
            if box_id is not None:
                overlay[mask_data == box_id] = [255, 0, 0]

        return cv2.addWeighted(rgb_bgr, alpha, overlay, 1 - alpha, 0)
