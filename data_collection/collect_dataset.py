"""
SafeDepal-200K dataset collection script.

Generates synthetic depalletizing safety data using NVIDIA Isaac Sim.
Each round creates a random box scene, captures 9-viewpoint RGB-D images
with instance segmentation, and labels every visible box as safe (1) or
unsafe (0) to remove based on physics simulation.

Usage:
    # Headless batch collection (recommended)
    python collect_dataset.py --rounds 100 --output dataset --mode messy

    # Neat (warehouse-style) stacking
    python collect_dataset.py --rounds 100 --output dataset --mode neat

    # With GUI for visual inspection
    python collect_dataset.py --gui --rounds 10
"""

import argparse

parser = argparse.ArgumentParser(description="SafeDepal-200K Dataset Collector")
parser.add_argument("--rounds", type=int, default=100, help="Number of collection rounds")
parser.add_argument("--output", type=str, default="dataset", help="Output directory")
parser.add_argument("--headless", action="store_true", default=True)
parser.add_argument("--gui", action="store_true", help="Run with GUI visualization")
parser.add_argument("--mode", type=str, default="messy", choices=["messy", "neat"],
                    help="Scene layout: 'messy' (random drop) or 'neat' (stacked grid)")
parser.add_argument("--min-boxes", type=int, default=30, help="Min boxes per round")
parser.add_argument("--max-boxes", type=int, default=100, help="Max boxes per round")
parser.add_argument("--box-texture-dir", type=str,
                    default="assets/cardboard_textures_processed",
                    help="Directory containing processed box textures")
parser.add_argument("--floor-texture-dir", type=str,
                    default="assets/floor_processed",
                    help="Directory containing processed floor textures")
args = parser.parse_args()

from isaacsim import SimulationApp

headless_mode = args.headless and not args.gui
simulation_app = SimulationApp({"headless": headless_mode})

import numpy as np
import cv2
import os
import json
import time
from isaacsim.core.api import World
import omni.usd
import omni.replicator.core as rep
from pxr import UsdLux, UsdGeom, Gf

from config import (MULTI_CAMERA_CONFIGS, FOCAL_LENGTH, IMAGE_WIDTH,
                    IMAGE_HEIGHT, HORIZONTAL_APERTURE)
from sim import BoxGenerator, SceneBuilder, CameraManager, StabilityChecker, ImageUtils


class DatasetCollector:
    """
    Headless dataset collector for the SafeDepal-200K benchmark.

    For each round:
      1. Generate a random box scene (messy or neat).
      2. Wait for physics to settle.
      3. Capture 9-viewpoint RGB-D + instance segmentation.
      4. For every visible box, simulate removal and record stability.
      5. Save per-viewpoint data (images, masks, annotations).
    """

    def __init__(self, output_dir="dataset", mode="messy",
                 min_boxes=30, max_boxes=100,
                 box_texture_dir="assets/cardboard_textures_processed",
                 floor_texture_dir="assets/floor_processed"):
        self.world = None
        self.box_gen = None
        self.scene_builder = SceneBuilder(floor_texture_dir=floor_texture_dir)
        self.box_texture_dir = box_texture_dir
        self.camera = CameraManager()
        self.multi_cameras = {}
        self.stability_checker = StabilityChecker(threshold=0.02)

        self.output_dir = output_dir
        self.current_round_base_dir = None
        self.mode = mode

        self.state = "INIT"
        self.step_count = 0

        self.min_boxes = min_boxes
        self.max_boxes = max_boxes
        self.current_box_count = 0
        self.box_spawn_steps = []
        self.box_paths = []

        self.hold_duration = 60
        self.hold_timer = 0
        self.max_wait_frames = 180
        self.wait_frame_count = 0

        self.round_index = 0
        self.visible_boxes_to_test = []
        self.current_test_index = 0
        self.removed_box_path = None

        self.initial_scene_state = None
        self.round_results = []

        self.camera_data = {}

        self.total_rounds = 0
        self.start_time = None
        self.round_start_time = None
        self.total_samples = 0

        self._detect_existing_rounds()

    def _detect_existing_rounds(self):
        if not os.path.exists(self.output_dir):
            return
        max_round = 0
        for name in os.listdir(self.output_dir):
            if name.startswith("round_"):
                try:
                    round_num = int(name.split("_")[1])
                    max_round = max(max_round, round_num)
                except (IndexError, ValueError):
                    pass
        if max_round > 0:
            self.round_index = max_round

    # ------------------------------------------------------------------
    # Scene setup
    # ------------------------------------------------------------------

    def setup_scene(self):
        self.world = World(stage_units_in_meters=1.0)
        self.scene_builder.create_textured_floor(size=5.0)
        self.box_gen = BoxGenerator(texture_dir=self.box_texture_dir)
        self.camera.create_top_camera(with_depth=True)
        self._create_multi_cameras()

    def _create_multi_cameras(self):
        stage = omni.usd.get_context().get_stage()
        for name, config in MULTI_CAMERA_CONFIGS.items():
            cam_path = f"/World/Camera_{name}"
            camera = UsdGeom.Camera.Define(stage, cam_path)
            xform = UsdGeom.Xformable(camera.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3d(*config["position"]))
            xform.AddRotateXYZOp().Set(Gf.Vec3f(*config["rotation"]))
            camera.GetFocalLengthAttr().Set(FOCAL_LENGTH)

            render_product = rep.create.render_product(cam_path, (IMAGE_WIDTH, IMAGE_HEIGHT))

            rgb_ann = rep.AnnotatorRegistry.get_annotator("rgb")
            rgb_ann.attach([render_product])
            depth_ann = rep.AnnotatorRegistry.get_annotator("distance_to_camera")
            depth_ann.attach([render_product])
            seg_ann = rep.AnnotatorRegistry.get_annotator("instance_id_segmentation")
            seg_ann.attach([render_product])

            self.multi_cameras[name] = {
                "path": cam_path,
                "render_product": render_product,
                "rgb_annotator": rgb_ann,
                "depth_annotator": depth_ann,
                "seg_annotator": seg_ann,
                "vertical_flip": config.get("vertical_flip", False),
            }

    # ------------------------------------------------------------------
    # Visibility
    # ------------------------------------------------------------------

    def get_visible_boxes_for_view(self, view_name, min_visible_ratio=0.2,
                                   collect_stats=False):
        cam_data = self.camera_data.get(view_name)
        if not cam_data:
            return set()

        mask = cam_data["mask"]
        id_to_labels = cam_data["id_to_labels"]
        if mask is None:
            return set()

        cam_config = MULTI_CAMERA_CONFIGS.get(view_name, {})
        cam_position = cam_config.get("position", (0, 0, 1.5))

        unique_ids = np.unique(mask)
        visible_paths = set()

        if collect_stats:
            if not hasattr(self, "visibility_stats"):
                self.visibility_stats = {}
            self.visibility_stats[view_name] = []

        for uid in unique_ids:
            if uid == 0:
                continue
            label_str = str(id_to_labels.get(str(uid), ""))
            if "/World/box_" not in label_str:
                continue

            actual_pixels = int(np.sum(mask == uid))

            box_info = box_name = box_prim_path = None
            for bname, binfo in self.box_gen.boxes.items():
                if label_str.startswith(binfo["prim_path"] + "/") or label_str == binfo["prim_path"]:
                    box_info, box_name, box_prim_path = binfo, bname, binfo["prim_path"]
                    break
            if box_info is None:
                continue

            box_position = self.box_gen.get_box_position(box_name)
            if box_position is None:
                continue

            expected_pixels = ImageUtils.estimate_projected_pixels(
                box_size=box_info["size"],
                box_position=box_position,
                camera_position=cam_position,
                focal_length=FOCAL_LENGTH,
                image_size=(IMAGE_WIDTH, IMAGE_HEIGHT),
                horizontal_aperture=HORIZONTAL_APERTURE,
            )
            visibility_ratio = actual_pixels / expected_pixels if expected_pixels > 0 else 0

            if collect_stats:
                self.visibility_stats[view_name].append({
                    "box_name": box_name,
                    "prim_path": box_prim_path,
                    "actual_pixels": actual_pixels,
                    "expected_pixels": int(expected_pixels),
                    "visibility_ratio": round(visibility_ratio, 4),
                    "box_size": [round(s, 4) for s in box_info["size"]],
                    "box_position": [round(p, 4) for p in box_position],
                })

            if expected_pixels > 0 and visibility_ratio >= min_visible_ratio and actual_pixels >= 300:
                visible_paths.add(box_prim_path)

        return visible_paths

    def get_all_views_visible_boxes(self, min_visible_ratio=0.2):
        all_visible_paths = set()
        for view_name in self.camera_data:
            all_visible_paths.update(
                self.get_visible_boxes_for_view(view_name, min_visible_ratio)
            )
        visible_boxes = []
        for name, info in self.box_gen.boxes.items():
            if info["prim_path"] in all_visible_paths:
                visible_boxes.append({
                    "name": name, "prim_path": info["prim_path"], "uid": 0
                })
        return visible_boxes

    # ------------------------------------------------------------------
    # Lighting randomization
    # ------------------------------------------------------------------

    def randomize_lighting(self):
        stage = omni.usd.get_context().get_stage()
        dome_light_path = "/World/DomeLight"
        prim = stage.GetPrimAtPath(dome_light_path)
        dome_light = UsdLux.DomeLight(prim) if prim.IsValid() else UsdLux.DomeLight.Define(stage, dome_light_path)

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

    # ------------------------------------------------------------------
    # Round lifecycle
    # ------------------------------------------------------------------

    def start_new_round(self):
        self.round_index += 1
        self.round_start_time = time.time()
        self.current_box_count = np.random.randint(self.min_boxes, self.max_boxes + 1)

        self.randomize_lighting()
        self.scene_builder.randomize_floor_texture()

        mode_suffix = "neat" if self.mode == "neat" else "messy"
        self.current_round_base_dir = os.path.join(
            self.output_dir,
            f"round_{self.round_index:03d}_{self.current_box_count}_{mode_suffix}",
        )

        for view_name in MULTI_CAMERA_CONFIGS:
            os.makedirs(f"{self.current_round_base_dir}_{view_name}", exist_ok=True)

        if self.mode == "neat":
            self.box_spawn_steps = [(20, self.current_box_count)]
        else:
            batch = self.current_box_count // 3
            rem = self.current_box_count % 3
            batches = [batch + (1 if i < rem else 0) for i in range(3)]
            self.box_spawn_steps = [(20, batches[0]), (80, batches[1]), (140, batches[2])]

        self.box_paths = []
        self.visible_boxes_to_test = []
        self.current_test_index = 0
        self.round_results = []
        self.initial_scene_state = None
        self.camera_data = {}
        self.hold_timer = 0
        self.step_count = 0
        self.state = "SPAWNING"

    def spawn_boxes(self, count):
        if self.mode == "neat":
            paths = self.box_gen.create_neat_stacked_boxes(
                count=count, center=[0.45, 0.0],
                base_size=(0.12, 0.10, 0.08), size_variation=0.025,
                grid_spacing=0.02, max_layers=6,
                mass_range=(0.3, 2.0), position_noise=0.01, rotation_noise=5.0,
            )
        else:
            paths = self.box_gen.create_random_boxes(
                count=count, center=[0.45, 0.0], spread=0.15, drop_height=0.30,
                size_range=((0.05, 0.20), (0.05, 0.20), (0.05, 0.20)),
                mass_range=(0.3, 2.0),
            )
        self.box_paths.extend(paths)

    def clear_scene(self):
        for path in list(self.box_paths):
            self.box_gen.delete_box(path)
        self.box_paths = []
        self.box_gen._boxes = {}
        self.box_gen._box_count = 0

    # ------------------------------------------------------------------
    # Capture & save
    # ------------------------------------------------------------------

    def capture_initial_state(self):
        for view_name, cam_info in self.multi_cameras.items():
            view_dir = f"{self.current_round_base_dir}_{view_name}"
            vflip = cam_info.get("vertical_flip", False)

            rgb_data = cam_info["rgb_annotator"].get_data()
            rgb = rgb_data[:, :, :3].copy() if rgb_data is not None else None
            if rgb is not None and vflip:
                rgb = cv2.flip(rgb, 0)

            depth_raw = cam_info["depth_annotator"].get_data()
            depth_data = depth_raw.copy() if depth_raw is not None else None
            if depth_data is not None and vflip:
                depth_data = np.flip(depth_data, axis=0).copy()

            mask_data, id_to_labels = None, {}
            seg_data = cam_info["seg_annotator"].get_data()
            if seg_data is not None:
                mask_data = seg_data["data"].copy()
                if mask_data is not None and vflip:
                    mask_data = np.flip(mask_data, axis=0)
                id_to_labels = seg_data.get("info", {}).get("idToLabels", {})

            self.camera_data[view_name] = {
                "rgb": rgb, "depth": depth_data,
                "mask": mask_data, "id_to_labels": id_to_labels,
            }

            if rgb is not None:
                ImageUtils.save_rgb(ImageUtils.add_camera_noise(rgb),
                                    os.path.join(view_dir, "rgb.png"))
            if depth_data is not None:
                noisy_depth = ImageUtils.add_depth_noise(depth_data)
                ImageUtils.save_depth(noisy_depth, os.path.join(view_dir, "depth.png"))
                np.save(os.path.join(view_dir, "depth.npy"), noisy_depth)
            if mask_data is not None:
                np.save(os.path.join(view_dir, "mask.npy"), mask_data)

        self.visible_boxes_to_test = self.get_all_views_visible_boxes()

        for view_name in self.camera_data:
            view_dir = f"{self.current_round_base_dir}_{view_name}"
            cam_data = self.camera_data[view_name]
            mask_data = cam_data["mask"]
            id_to_labels = cam_data["id_to_labels"]

            view_visible_paths = self.get_visible_boxes_for_view(
                view_name, collect_stats=True
            )
            self.camera_data[view_name]["visible_paths"] = view_visible_paths

            if hasattr(self, "visibility_stats") and view_name in self.visibility_stats:
                with open(os.path.join(view_dir, "visibility_stats.json"), "w") as f:
                    json.dump(self.visibility_stats[view_name], f, indent=2)

            if mask_data is not None:
                visible_mask = np.zeros_like(mask_data, dtype=np.uint8)
                for box_path in view_visible_paths:
                    box_id = ImageUtils.get_mask_id(box_path, id_to_labels)
                    if box_id is not None:
                        visible_mask[mask_data == box_id] = 255
                cv2.imwrite(os.path.join(view_dir, "visible_mask.png"), visible_mask)

            view_visible_info = []
            for bname, binfo in self.box_gen.boxes.items():
                if binfo["prim_path"] in view_visible_paths:
                    box_data = {"name": bname, "prim_path": binfo["prim_path"]}
                    box_id = ImageUtils.get_mask_id(binfo["prim_path"], id_to_labels)
                    if box_id is not None and mask_data is not None:
                        bbox = ImageUtils.get_bbox_from_mask(mask_data, box_id)
                        if bbox:
                            box_data["bbox"] = bbox
                    view_visible_info.append(box_data)
            with open(os.path.join(view_dir, "visible_boxes.json"), "w") as f:
                json.dump(view_visible_info, f, indent=2)

    def save_removal_result(self, test_index, box, result):
        for view_name, cam_data in self.camera_data.items():
            view_visible_paths = cam_data.get("visible_paths", set())
            if box["prim_path"] not in view_visible_paths:
                continue

            view_dir = f"{self.current_round_base_dir}_{view_name}"
            box_dir = os.path.join(view_dir, "removals", str(test_index))
            os.makedirs(box_dir, exist_ok=True)

            rgb = cam_data["rgb"]
            mask = cam_data["mask"]
            id_to_labels = cam_data["id_to_labels"]

            if rgb is not None and mask is not None:
                annotated = ImageUtils.create_annotated_image(
                    rgb, mask, id_to_labels, box["prim_path"], result["moved_boxes"]
                )
                cv2.imwrite(os.path.join(box_dir, "annotated.png"), annotated)

                removed_id = ImageUtils.get_mask_id(box["prim_path"], id_to_labels)
                if removed_id is not None:
                    removed_mask = (mask == removed_id).astype(np.uint8) * 255
                    cv2.imwrite(os.path.join(box_dir, "removed_mask.png"), removed_mask)

                affected_mask = np.zeros_like(mask, dtype=np.uint8)
                visible_affected = []
                for abox in result["moved_boxes"]:
                    bp = abox.get("path", abox.get("prim_path", ""))
                    if bp in view_visible_paths:
                        aid = ImageUtils.get_mask_id(bp, id_to_labels)
                        if aid is not None:
                            affected_mask[mask == aid] = 255
                        visible_affected.append(abox)
                cv2.imwrite(os.path.join(box_dir, "affected_mask.png"), affected_mask)

                result_data = {
                    "removed_box": {"name": box["name"], "prim_path": box["prim_path"]},
                    "is_stable": result["is_stable"],
                    "stability_label": result["stability_label"],
                    "affected_boxes": visible_affected,
                }
                with open(os.path.join(box_dir, "result.json"), "w") as f:
                    json.dump(result_data, f, indent=2)

    def save_round_summary(self):
        stable = [r["removed_box"] for r in self.round_results if r["is_stable"]]
        unstable = [r["removed_box"] for r in self.round_results if not r["is_stable"]]

        for view_name, cam_data in self.camera_data.items():
            view_dir = f"{self.current_round_base_dir}_{view_name}"
            view_visible_paths = cam_data.get("visible_paths", set())
            rgb, mask = cam_data["rgb"], cam_data["mask"]
            id_to_labels = cam_data["id_to_labels"]

            view_stable = [b for b in stable if b["prim_path"] in view_visible_paths]
            view_unstable = [b for b in unstable if b["prim_path"] in view_visible_paths]

            if rgb is not None and mask is not None:
                summary_img = ImageUtils.create_summary_image(
                    rgb, mask, id_to_labels, view_stable, view_unstable
                )
                cv2.imwrite(os.path.join(view_dir, "summary.png"), summary_img)

            summary_data = {
                "total_boxes": self.current_box_count,
                "view_visible": len(view_visible_paths),
                "view_tested": len(view_stable) + len(view_unstable),
                "view_stable": len(view_stable),
                "view_unstable": len(view_unstable),
            }
            with open(os.path.join(view_dir, "summary.json"), "w") as f:
                json.dump(summary_data, f, indent=2)

        round_time = time.time() - self.round_start_time
        round_samples = sum(
            len([b for b in self.round_results
                 if b["removed_box"]["prim_path"] in cd.get("visible_paths", set())])
            for cd in self.camera_data.values()
        )
        self.total_samples += round_samples
        print(f"[{self.round_index}/{self.total_rounds}] "
              f"boxes={self.current_box_count}, tested={len(self.round_results)}, "
              f"stable={len(stable)}, unstable={len(unstable)}, "
              f"time={round_time:.1f}s")

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------

    def run(self, num_rounds=10):
        self.total_rounds = num_rounds
        self.start_time = time.time()
        self.setup_scene()
        self.world.reset()

        start_round = self.round_index + 1
        mode_desc = "neat (stacked)" if self.mode == "neat" else "messy (random drop)"
        print(f"SafeDepal collection: mode={mode_desc}, "
              f"rounds {start_round}-{num_rounds}, output={self.output_dir}")

        self.start_new_round()
        spawn_batch_index = 0

        while simulation_app.is_running() and self.round_index <= num_rounds:
            self.world.step(render=True)
            self.step_count += 1

            if self.state == "SPAWNING":
                if spawn_batch_index < len(self.box_spawn_steps):
                    step, count = self.box_spawn_steps[spawn_batch_index]
                    if self.step_count == step:
                        self.spawn_boxes(count)
                        spawn_batch_index += 1
                        if spawn_batch_index >= len(self.box_spawn_steps):
                            self.state = "STABILIZING"
                            self.stability_checker.reset_convergence()
                            self.hold_timer = 0

            elif self.state == "STABILIZING":
                self.hold_timer += 1
                converged = self.stability_checker.check_converged(
                    self.box_gen, min_stable_frames=30
                )
                if converged or self.hold_timer >= 300:
                    self.initial_scene_state = self.box_gen.save_scene_state()
                    self.capture_initial_state()
                    if not self.visible_boxes_to_test:
                        self.state = "ROUND_COMPLETE"
                    else:
                        self.current_test_index = 0
                        self.state = "TESTING"

            elif self.state == "TESTING":
                if self.current_test_index >= len(self.visible_boxes_to_test):
                    self.state = "ROUND_COMPLETE"
                else:
                    box = self.visible_boxes_to_test[self.current_test_index]
                    self.removed_box_path = box["prim_path"]
                    self.stability_checker.snapshot_positions(self.box_gen)
                    self.box_gen.delete_box(self.removed_box_path)
                    self.stability_checker.reset_convergence()
                    self.wait_frame_count = 0
                    self.state = "WAITING_STABILITY"

            elif self.state == "WAITING_STABILITY":
                self.wait_frame_count += 1
                converged = self.stability_checker.check_converged(
                    self.box_gen, min_stable_frames=30,
                    excluded_path=self.removed_box_path,
                )
                if converged or self.wait_frame_count >= 120:
                    result = self.stability_checker.check(
                        self.box_gen, self.removed_box_path
                    )
                    box = self.visible_boxes_to_test[self.current_test_index]
                    self.save_removal_result(self.current_test_index, box, result)
                    self.round_results.append({
                        "removed_box": box, "is_stable": result["is_stable"]
                    })
                    self.current_test_index += 1
                    if self.current_test_index < len(self.visible_boxes_to_test):
                        self.box_gen.restore_scene_state(self.initial_scene_state)
                        self.stability_checker.reset_convergence()
                        self.wait_frame_count = 0
                        self.state = "RESTORING"
                    else:
                        self.state = "ROUND_COMPLETE"

            elif self.state == "RESTORING":
                self.wait_frame_count += 1
                converged = self.stability_checker.check_converged(
                    self.box_gen, min_stable_frames=30
                )
                if converged or self.wait_frame_count >= 120:
                    self.state = "TESTING"

            elif self.state == "ROUND_COMPLETE":
                self.save_round_summary()
                if self.round_index < num_rounds:
                    self.clear_scene()
                    self.start_new_round()
                    spawn_batch_index = 0
                else:
                    total_time = time.time() - self.start_time
                    print(f"\nCollection complete! "
                          f"samples={self.total_samples}, time={total_time / 60:.1f}min")
                    break

        simulation_app.close()


if __name__ == "__main__":
    collector = DatasetCollector(
        output_dir=args.output,
        mode=args.mode,
        min_boxes=args.min_boxes,
        max_boxes=args.max_boxes,
        box_texture_dir=args.box_texture_dir,
        floor_texture_dir=args.floor_texture_dir,
    )
    collector.run(num_rounds=args.rounds)
