"""Camera creation and Replicator annotator management for Isaac Sim."""

import numpy as np
import cv2
from pxr import UsdGeom, Gf
import omni.usd
import omni.replicator.core as rep


class CameraManager:
    """Manages a single camera with RGB, depth, and instance segmentation annotators."""

    def __init__(self):
        self.render_product = None
        self.rgb_annotator = None
        self.depth_annotator = None
        self.seg_annotator = None
        self.vertical_flip = False

    def create_top_camera(
        self,
        position: tuple = (0.45, 0.0, 1.5),
        rotation: tuple = (0, 0, 180),
        focal_length: float = 18.0,
        resolution: tuple = (640, 480),
        with_depth: bool = False,
        vertical_flip: bool = False,
    ):
        """
        Create a camera prim and attach Replicator annotators.

        Args:
            position: Camera world position (x, y, z).
            rotation: Euler angles in degrees (rx, ry, rz).
            focal_length: Lens focal length in mm.
            resolution: Image resolution (width, height).
            with_depth: Whether to attach a depth annotator.
            vertical_flip: Flip images vertically (fixes inverted views).
        """
        self.vertical_flip = vertical_flip
        stage = omni.usd.get_context().get_stage()

        cam_path = "/World/TopCamera"
        camera = UsdGeom.Camera.Define(stage, cam_path)
        xform = UsdGeom.Xformable(camera.GetPrim())
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))
        xform.AddRotateXYZOp().Set(Gf.Vec3f(*rotation))
        camera.GetFocalLengthAttr().Set(focal_length)

        self.render_product = rep.create.render_product(cam_path, resolution)

        self.rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
        self.rgb_annotator.attach([self.render_product])

        self.seg_annotator = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
        self.seg_annotator.attach([self.render_product])

        if with_depth:
            self.depth_annotator = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
            self.depth_annotator.attach([self.render_product])

    def get_rgb(self) -> np.ndarray:
        """Retrieve the current RGB frame."""
        if self.rgb_annotator is None:
            return None
        data = self.rgb_annotator.get_data()
        if data is not None:
            img = data[:, :, :3].copy()
            if self.vertical_flip:
                img = cv2.flip(img, 0)
            return img
        return None

    def get_depth(self) -> np.ndarray:
        """Retrieve the current depth frame."""
        if self.depth_annotator is None:
            return None
        data = self.depth_annotator.get_data()
        if data is not None:
            return data.copy()
        return None

    def get_segmentation(self) -> tuple:
        """Retrieve instance segmentation (mask, id_to_labels) or (None, None)."""
        if self.seg_annotator is None:
            return None, None
        data = self.seg_annotator.get_data()
        if data is not None:
            mask = data["data"].copy()
            id_to_labels = data.get("info", {}).get("idToLabels", {})
            return mask, id_to_labels
        return None, None
