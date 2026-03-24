"""
Interactive scene viewer for visual inspection of box stacking scenarios.

Generates a random box scene and saves 9-viewpoint RGB images for quick
preview.  Useful for verifying camera placements and scene parameters
before running a full collection campaign.

Usage:
    python visualize_scene.py
"""

from isaacsim import SimulationApp

simulation_app = SimulationApp({"headless": False})

import numpy as np
import os
from isaacsim.core.api import World
import omni.usd
import omni.replicator.core as rep
from pxr import UsdLux, UsdGeom, Gf

from config import MULTI_CAMERA_CONFIGS, FOCAL_LENGTH, IMAGE_WIDTH, IMAGE_HEIGHT
from sim import BoxGenerator, SceneBuilder, ImageUtils


class BoxSceneViewer:
    """Generate a box pile and save multi-view images for inspection."""

    def __init__(self):
        self.world = None
        self.box_gen = None
        self.scene_builder = SceneBuilder()
        self.multi_cameras = {}

        self.state = "INIT"
        self.step_count = 0
        self.box_spawn_steps = [20, 80, 140]
        self.box_paths = []
        self.images_saved = False

    def setup_scene(self):
        self.world = World(stage_units_in_meters=1.0)
        self.scene_builder.create_textured_floor(size=5.0)
        self.box_gen = BoxGenerator(texture_dir="assets/cardboard_textures_processed")
        self._create_multi_cameras()
        self._randomize_lighting()
        print("Scene setup complete!")

    def _create_multi_cameras(self):
        stage = omni.usd.get_context().get_stage()
        for name, config in MULTI_CAMERA_CONFIGS.items():
            cam_path = f"/World/Camera_{name}"
            camera = UsdGeom.Camera.Define(stage, cam_path)
            xform = UsdGeom.Xformable(camera.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*config["position"]))
            xform.AddRotateXYZOp().Set(Gf.Vec3f(*config["rotation"]))
            camera.GetFocalLengthAttr().Set(FOCAL_LENGTH)

            render_product = rep.create.render_product(
                cam_path, (IMAGE_WIDTH, IMAGE_HEIGHT)
            )
            rgb_annotator = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb_annotator.attach([render_product])

            self.multi_cameras[name] = {
                "path": cam_path,
                "render_product": render_product,
                "rgb_annotator": rgb_annotator,
            }
        print(f"Created {len(self.multi_cameras)} cameras")

    def _randomize_lighting(self):
        stage = omni.usd.get_context().get_stage()
        dome_light_path = "/World/DomeLight"
        prim = stage.GetPrimAtPath(dome_light_path)
        dome_light = (UsdLux.DomeLight(prim) if prim.IsValid()
                      else UsdLux.DomeLight.Define(stage, dome_light_path))

        intensity = np.random.uniform(300, 1200)
        dome_light.GetIntensityAttr().Set(intensity)

        xform = UsdGeom.Xformable(dome_light)
        xform.ClearXformOpOrder()
        xform.AddRotateXYZOp().Set(Gf.Vec3f(
            np.random.uniform(0, 360), np.random.uniform(0, 360), 0
        ))
        dome_light.GetEnableColorTemperatureAttr().Set(True)
        temp = np.random.uniform(4000, 8000)
        dome_light.GetColorTemperatureAttr().Set(temp)
        print(f"Lighting: intensity={intensity:.0f}, color_temp={temp:.0f}K")

    def _spawn_batch(self, batch):
        batch_counts = {1: 34, 2: 33, 3: 33}
        count = batch_counts.get(batch, 34)
        paths = self.box_gen.create_random_boxes(
            count=count, center=[0.45, 0.0], spread=0.15, drop_height=0.30,
            size_range=((0.06, 0.12), (0.06, 0.12), (0.06, 0.12)),
            mass_range=(0.3, 2.0),
        )
        self.box_paths.extend(paths)
        print(f"Batch {batch}: spawned {count} boxes, total: {len(self.box_paths)}")

    def _save_multi_camera_images(self):
        os.makedirs("result/multi_view", exist_ok=True)
        for name, cam_info in self.multi_cameras.items():
            data = cam_info["rgb_annotator"].get_data()
            if data is not None:
                rgb = data[:, :, :3].copy()
                noisy_rgb = ImageUtils.add_camera_noise(rgb)
                ImageUtils.save_rgb(noisy_rgb, f"result/multi_view/{name}.png")
        print(f"Saved {len(self.multi_cameras)} camera images to result/multi_view/")

    def run(self):
        self.setup_scene()
        self.world.reset()
        print("Starting simulation...")

        while simulation_app.is_running():
            self.world.step(render=True)
            self.step_count += 1

            if self.step_count == self.box_spawn_steps[0]:
                self._spawn_batch(1)
            elif self.step_count == self.box_spawn_steps[1]:
                self._spawn_batch(2)
            elif self.step_count == self.box_spawn_steps[2]:
                self._spawn_batch(3)
                print("All boxes dropped, waiting for stabilization...")

            if self.step_count == 380 and not self.images_saved:
                self._save_multi_camera_images()
                self.images_saved = True
                print("Images saved! You can close the window now.")

        simulation_app.close()


if __name__ == "__main__":
    viewer = BoxSceneViewer()
    viewer.run()
