"""
Box generator for Isaac Sim: creates textured, physics-enabled cardboard boxes
with beveled edges for realistic rendering and collision.
"""

import numpy as np
from pathlib import Path
from pxr import UsdGeom, UsdPhysics, Gf, Semantics, UsdShade, Sdf, PhysxSchema
import omni.usd


class BoxGenerator:
    """Creates and manages cardboard boxes in an Isaac Sim scene."""

    def __init__(self, texture_dir: str = None):
        self._boxes = {}
        self._box_count = 0
        self._textures = []

        if texture_dir is None:
            texture_dir = Path(__file__).parent.parent / "assets" / "cardboard_textures"
        else:
            texture_dir = Path(texture_dir)

        if texture_dir.exists():
            extensions = {".jpg", ".jpeg", ".png"}
            self._textures = sorted(
                str(f.absolute()) for f in texture_dir.iterdir()
                if f.suffix.lower() in extensions
            )

    # ------------------------------------------------------------------
    # Beveled box mesh
    # ------------------------------------------------------------------

    def _create_beveled_box_mesh(self, size: list, bevel_radius: float = 0.005):
        """
        Generate mesh data for a box with beveled edges.

        Returns (points, normals, face_vertex_counts, face_vertex_indices,
                 uvs, uv_indices).
        """
        hx, hy, hz = size[0] / 2, size[1] / 2, size[2] / 2
        r = bevel_radius
        bx, by, bz = hx - r, hy - r, hz - r

        points = [
            Gf.Vec3f(-bx, -hy, -hz), Gf.Vec3f(-hx, -by, -hz), Gf.Vec3f(-hx, -hy, -bz),
            Gf.Vec3f(bx, -hy, -hz),  Gf.Vec3f(hx, -by, -hz),  Gf.Vec3f(hx, -hy, -bz),
            Gf.Vec3f(hx, by, -hz),   Gf.Vec3f(bx, hy, -hz),   Gf.Vec3f(hx, hy, -bz),
            Gf.Vec3f(-bx, hy, -hz),  Gf.Vec3f(-hx, by, -hz),  Gf.Vec3f(-hx, hy, -bz),
            Gf.Vec3f(-bx, -hy, hz),  Gf.Vec3f(-hx, -by, hz),  Gf.Vec3f(-hx, -hy, bz),
            Gf.Vec3f(bx, -hy, hz),   Gf.Vec3f(hx, -by, hz),   Gf.Vec3f(hx, -hy, bz),
            Gf.Vec3f(hx, by, hz),    Gf.Vec3f(bx, hy, hz),    Gf.Vec3f(hx, hy, bz),
            Gf.Vec3f(-bx, hy, hz),   Gf.Vec3f(-hx, by, hz),   Gf.Vec3f(-hx, hy, bz),
        ]

        # 6 main faces + 12 bevel quads + 8 corner tris
        faces = [
            [3, 7, 9, 0],       [12, 21, 19, 15],
            [1, 13, 14, 2],     [16, 18, 6, 4],
            [13, 1, 4, 16],     [22, 23, 11, 10],
            [1, 4, 3, 0],       [4, 6, 7, 3],
            [6, 10, 9, 7],      [10, 1, 0, 9],
            [15, 16, 13, 12],   [19, 18, 16, 15],
            [21, 22, 18, 19],   [12, 13, 22, 21],
            [14, 17, 5, 2],     [17, 20, 8, 5],
            [20, 23, 11, 8],    [23, 14, 2, 11],
            [2, 1, 0],   [4, 5, 3],   [8, 7, 6],   [10, 11, 9],
            [13, 14, 12], [17, 16, 15], [19, 20, 18], [23, 22, 21],
        ]

        face_vertex_counts = []
        face_vertex_indices = []
        for face in faces:
            face_vertex_counts.append(len(face))
            face_vertex_indices.extend(face)

        sqrt2, sqrt3 = 0.7071, 0.5774
        main_normals = [
            Gf.Vec3f(0, 0, -1), Gf.Vec3f(0, 0, 1),
            Gf.Vec3f(-1, 0, 0), Gf.Vec3f(1, 0, 0),
            Gf.Vec3f(0, -1, 0), Gf.Vec3f(0, 1, 0),
        ]
        edge_normals = [
            Gf.Vec3f(0, -sqrt2, -sqrt2), Gf.Vec3f(sqrt2, 0, -sqrt2),
            Gf.Vec3f(0, sqrt2, -sqrt2),  Gf.Vec3f(-sqrt2, 0, -sqrt2),
            Gf.Vec3f(0, -sqrt2, sqrt2),  Gf.Vec3f(sqrt2, 0, sqrt2),
            Gf.Vec3f(0, sqrt2, sqrt2),   Gf.Vec3f(-sqrt2, 0, sqrt2),
            Gf.Vec3f(-sqrt2, -sqrt2, 0), Gf.Vec3f(sqrt2, -sqrt2, 0),
            Gf.Vec3f(sqrt2, sqrt2, 0),   Gf.Vec3f(-sqrt2, sqrt2, 0),
        ]
        corner_normals = [
            Gf.Vec3f(-sqrt3, -sqrt3, -sqrt3), Gf.Vec3f(sqrt3, -sqrt3, -sqrt3),
            Gf.Vec3f(sqrt3, sqrt3, -sqrt3),   Gf.Vec3f(-sqrt3, sqrt3, -sqrt3),
            Gf.Vec3f(-sqrt3, -sqrt3, sqrt3),  Gf.Vec3f(sqrt3, -sqrt3, sqrt3),
            Gf.Vec3f(sqrt3, sqrt3, sqrt3),    Gf.Vec3f(-sqrt3, sqrt3, sqrt3),
        ]

        normals = []
        for i, face in enumerate(faces):
            if i < 6:
                normal = main_normals[i]
            elif i < 18:
                normal = edge_normals[i - 6]
            else:
                normal = corner_normals[i - 18]
            normals.extend([normal] * len(face))

        uvs, uv_indices = [], []
        uv_idx = 0
        for face in faces:
            n = len(face)
            if n == 4:
                uvs.extend([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0),
                            Gf.Vec2f(1, 1), Gf.Vec2f(0, 1)])
            else:
                uvs.extend([Gf.Vec2f(0, 0), Gf.Vec2f(1, 0), Gf.Vec2f(0.5, 1)])
            uv_indices.extend(range(uv_idx, uv_idx + n))
            uv_idx += n

        return points, normals, face_vertex_counts, face_vertex_indices, uvs, uv_indices

    # ------------------------------------------------------------------
    # Box creation
    # ------------------------------------------------------------------

    def create_box(
        self,
        name: str = None,
        position: list = None,
        size: list = None,
        mass: float = 1.0,
        color: list = None,
        texture_path: str = None,
        friction: float = None,
    ) -> str:
        """
        Create a single physics-enabled cardboard box.

        Args:
            name: Unique box name (auto-generated if None).
            position: World position [x, y, z].
            size: Dimensions [length, width, height] in meters.
            mass: Mass in kg.
            color: RGBA fallback color when no texture is provided.
            texture_path: Path to a texture image file.
            friction: Static friction coefficient (random 0.2-1.0 if None).

        Returns:
            The USD prim path of the created box.
        """
        if name is None:
            name = f"box_{self._box_count}"
            self._box_count += 1
        if position is None:
            position = [0.5, 0.0, 0.1]
        if size is None:
            size = [0.3, 0.2, 0.15]
        if color is None:
            color = [0.6, 0.4, 0.2, 1.0]
        if friction is None:
            friction = np.random.uniform(0.2, 1.0)

        prim_path = f"/World/{name}"
        stage = omni.usd.get_context().get_stage()

        xform = UsdGeom.Xform.Define(stage, prim_path)
        xform.AddTranslateOp().Set(Gf.Vec3d(*position))

        # Render mesh (beveled)
        mesh_path = f"{prim_path}/geometry"
        mesh = UsdGeom.Mesh.Define(stage, mesh_path)
        pts, norms, fc, fi, uvs, uv_idx = self._create_beveled_box_mesh(size, bevel_radius=0.003)
        mesh.GetPointsAttr().Set(pts)
        mesh.GetFaceVertexCountsAttr().Set(fc)
        mesh.GetFaceVertexIndicesAttr().Set(fi)
        mesh.GetNormalsAttr().Set(norms)
        mesh.SetNormalsInterpolation(UsdGeom.Tokens.faceVarying)

        uv_primvar = UsdGeom.PrimvarsAPI(mesh.GetPrim()).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.faceVarying
        )
        uv_primvar.Set(uvs)
        uv_primvar.SetIndices(uv_idx)

        # Material
        mat_path = f"{prim_path}/material"
        material = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/shader")
        shader.CreateIdAttr("UsdPreviewSurface")

        if texture_path:
            tex_shader = UsdShade.Shader.Define(stage, f"{mat_path}/diffuse_texture")
            tex_shader.CreateIdAttr("UsdUVTexture")
            tex_shader.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture_path)
            tex_shader.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
            tex_shader.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
            tex_shader.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

            uv_reader = UsdShade.Shader.Define(stage, f"{mat_path}/uv_reader")
            uv_reader.CreateIdAttr("UsdPrimvarReader_float2")
            uv_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
            uv_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

            tex_shader.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
                uv_reader.ConnectableAPI(), "result"
            )
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
                tex_shader.ConnectableAPI(), "rgb"
            )
        else:
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(
                Gf.Vec3f(color[0], color[1], color[2])
            )

        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.9)
        shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        UsdShade.MaterialBindingAPI(mesh.GetPrim()).Bind(material)

        # Rigid body physics
        rigid_body = UsdPhysics.RigidBodyAPI.Apply(xform.GetPrim())
        rigid_body.CreateRigidBodyEnabledAttr(True)

        # Collision shape (invisible cube matching box size)
        collider_path = f"{prim_path}/collider"
        collider = UsdGeom.Cube.Define(stage, collider_path)
        collider.GetSizeAttr().Set(1.0)
        collider.AddScaleOp().Set(Gf.Vec3f(*size))
        collider.GetPurposeAttr().Set(UsdGeom.Tokens.guide)
        UsdPhysics.CollisionAPI.Apply(collider.GetPrim())

        # Physics material
        phys_mat_path = f"{prim_path}/physics_material"
        phys_mat_prim = stage.DefinePrim(phys_mat_path)
        phys_mat = UsdPhysics.MaterialAPI.Apply(phys_mat_prim)
        dynamic_friction = max(friction * 0.75, 0.15)
        phys_mat.CreateStaticFrictionAttr(friction)
        phys_mat.CreateDynamicFrictionAttr(dynamic_friction)
        phys_mat.CreateRestitutionAttr(0.01)

        collision_prim = collider.GetPrim()
        PhysxSchema.PhysxCollisionAPI.Apply(collision_prim)
        rel = collision_prim.CreateRelationship("material:binding:physics", False)
        rel.SetTargets([Sdf.Path(phys_mat_path)])

        # Damping for faster settling
        physx_rb = PhysxSchema.PhysxRigidBodyAPI.Apply(xform.GetPrim())
        physx_rb.CreateLinearDampingAttr(0.5)
        physx_rb.CreateAngularDampingAttr(0.5)

        mass_api = UsdPhysics.MassAPI.Apply(xform.GetPrim())
        mass_api.CreateMassAttr(mass)

        # Semantic label for instance segmentation
        sem = Semantics.SemanticsAPI.Apply(xform.GetPrim(), "Semantics")
        sem.CreateSemanticTypeAttr().Set("class")
        sem.CreateSemanticDataAttr().Set("box")

        self._boxes[name] = {
            "prim_path": prim_path,
            "position": position,
            "size": size,
            "mass": mass,
        }
        return prim_path

    # ------------------------------------------------------------------
    # Batch creation helpers
    # ------------------------------------------------------------------

    def create_random_boxes(
        self,
        count: int = 10,
        center: list = None,
        spread: float = 0.3,
        drop_height: float = 0.2,
        size_range: tuple = ((0.05, 0.20), (0.05, 0.20), (0.05, 0.20)),
        mass_range: tuple = (0.3, 2.0),
    ) -> list:
        """
        Create *count* boxes with random sizes dropped from above (messy scenario).

        Boxes are spawned with non-overlapping initial positions so they fall
        and settle into a natural pile.
        """
        if center is None:
            center = [0.45, 0.0]

        box_paths, spawned = [], []

        for _ in range(count):
            size = [
                np.random.uniform(*size_range[0]),
                np.random.uniform(*size_range[1]),
                np.random.uniform(*size_range[2]),
            ]

            pos_x = pos_y = pos_z = None
            for _attempt in range(50):
                trial_x = center[0] + np.random.uniform(-spread, spread)
                trial_y = center[1] + np.random.uniform(-spread, spread)
                layer = len(spawned) // 5
                trial_z = drop_height + layer * 0.20 + size[2] / 2

                overlap = False
                for other_pos, other_size in spawned:
                    dx = abs(trial_x - other_pos[0])
                    dy = abs(trial_y - other_pos[1])
                    dz = abs(trial_z - other_pos[2])
                    if (dx < (size[0] + other_size[0]) / 2 + 0.01
                            and dy < (size[1] + other_size[1]) / 2 + 0.01
                            and dz < (size[2] + other_size[2]) / 2 + 0.01):
                        overlap = True
                        break
                if not overlap:
                    pos_x, pos_y, pos_z = trial_x, trial_y, trial_z
                    break

            if pos_x is None:
                pos_x = center[0] + np.random.uniform(-spread, spread)
                pos_y = center[1] + np.random.uniform(-spread, spread)
                pos_z = drop_height + (len(spawned) // 3 + 1) * 0.25 + size[2] / 2

            mass = np.random.uniform(*mass_range)
            spawned.append(([pos_x, pos_y, pos_z], size))

            texture_path = np.random.choice(self._textures) if self._textures else None
            base_r, base_g, base_b = 0.72, 0.53, 0.35
            v = 0.05
            color = [base_r + np.random.uniform(-v, v),
                     base_g + np.random.uniform(-v, v),
                     base_b + np.random.uniform(-v, v), 1.0]

            path = self.create_box(
                position=[pos_x, pos_y, pos_z],
                size=size, mass=mass, color=color, texture_path=texture_path,
            )
            box_paths.append(path)

        return box_paths

    def create_neat_stacked_boxes(
        self,
        count: int = 10,
        center: list = None,
        base_size: tuple = (0.12, 0.10, 0.08),
        size_variation: float = 0.025,
        grid_spacing: float = 0.02,
        max_layers: int = 6,
        mass_range: tuple = (0.3, 2.0),
        position_noise: float = 0.01,
        rotation_noise: float = 5.0,
    ) -> list:
        """
        Create neatly stacked boxes arranged in a warehouse-style grid
        (neat scenario).
        """
        if center is None:
            center = [0.45, 0.0]

        box_paths = []
        area_size = 0.6
        fp_x = base_size[0] + grid_spacing
        fp_y = base_size[1] + grid_spacing
        per_row = max(1, int(area_size / fp_x))
        per_col = max(1, int(area_size / fp_y))
        per_layer = per_row * per_col
        num_layers = min(max_layers, (count + per_layer - 1) // per_layer)

        start_x = center[0] - (per_row * fp_x) / 2 + base_size[0] / 2
        start_y = center[1] - (per_col * fp_y) / 2 + base_size[1] / 2

        box_index = 0
        current_z = base_size[2] / 2 + 0.001

        for layer in range(num_layers):
            if box_index >= count:
                break
            for row in range(per_row):
                if box_index >= count:
                    break
                for col in range(per_col):
                    if box_index >= count:
                        break

                    pos_x = start_x + row * fp_x + np.random.uniform(-position_noise, position_noise)
                    pos_y = start_y + col * fp_y + np.random.uniform(-position_noise, position_noise)

                    size = [
                        base_size[0] + np.random.uniform(-size_variation, size_variation),
                        base_size[1] + np.random.uniform(-size_variation, size_variation),
                        base_size[2] + np.random.uniform(-size_variation, size_variation),
                    ]
                    mass = np.random.uniform(*mass_range)
                    texture_path = np.random.choice(self._textures) if self._textures else None
                    base_r, base_g, base_b = 0.72, 0.53, 0.35
                    v = 0.05
                    color = [base_r + np.random.uniform(-v, v),
                             base_g + np.random.uniform(-v, v),
                             base_b + np.random.uniform(-v, v), 1.0]

                    path = self.create_box(
                        position=[pos_x, pos_y, current_z],
                        size=size, mass=mass, color=color, texture_path=texture_path,
                    )

                    if rotation_noise > 0:
                        stage = omni.usd.get_context().get_stage()
                        prim = stage.GetPrimAtPath(path)
                        if prim.IsValid():
                            xformable = UsdGeom.Xformable(prim)
                            xformable.AddRotateZOp().Set(
                                np.random.uniform(-rotation_noise, rotation_noise)
                            )

                    box_paths.append(path)
                    box_index += 1

            current_z += base_size[2] + 0.002

        return box_paths

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    @property
    def boxes(self) -> dict:
        return self._boxes

    def get_box_position(self, name: str) -> np.ndarray:
        """Return the current world position of a named box."""
        if name not in self._boxes:
            return None
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(self._boxes[name]["prim_path"])
        if prim.IsValid():
            xformable = UsdGeom.Xformable(prim)
            transform = xformable.ComputeLocalToWorldTransform(0)
            pos = transform.ExtractTranslation()
            return np.array([pos[0], pos[1], pos[2]])
        return None

    def get_all_box_positions(self, exclude_paths: list = None) -> dict:
        """Return ``{prim_path: np.array([x, y, z])}`` for all tracked boxes."""
        if exclude_paths is None:
            exclude_paths = []
        positions = {}
        stage = omni.usd.get_context().get_stage()
        for name, info in self._boxes.items():
            if info["prim_path"] in exclude_paths:
                continue
            prim = stage.GetPrimAtPath(info["prim_path"])
            if prim.IsValid():
                xformable = UsdGeom.Xformable(prim)
                transform = xformable.ComputeLocalToWorldTransform(0)
                pos = transform.ExtractTranslation()
                positions[info["prim_path"]] = np.array([pos[0], pos[1], pos[2]])
        return positions

    def get_topmost_box(self, exclude_paths: list = None) -> tuple:
        """Return ``(prim_path, position, size)`` for the highest box."""
        if not self._boxes:
            return None
        if exclude_paths is None:
            exclude_paths = []
        topmost, max_z = None, -float("inf")
        stage = omni.usd.get_context().get_stage()
        for name, info in self._boxes.items():
            if info["prim_path"] in exclude_paths:
                continue
            prim = stage.GetPrimAtPath(info["prim_path"])
            if prim.IsValid():
                xformable = UsdGeom.Xformable(prim)
                transform = xformable.ComputeLocalToWorldTransform(0)
                pos = transform.ExtractTranslation()
                top_z = pos[2] + info["size"][2] / 2
                if top_z > max_z:
                    max_z = top_z
                    topmost = (info["prim_path"],
                               np.array([pos[0], pos[1], pos[2]]),
                               info["size"])
        return topmost

    # ------------------------------------------------------------------
    # Scene state management
    # ------------------------------------------------------------------

    def save_scene_state(self) -> dict:
        """Snapshot positions and rotations of all boxes."""
        state = {}
        stage = omni.usd.get_context().get_stage()
        for name, info in self._boxes.items():
            prim = stage.GetPrimAtPath(info["prim_path"])
            if prim.IsValid():
                xformable = UsdGeom.Xformable(prim)
                transform = xformable.ComputeLocalToWorldTransform(0)
                pos = transform.ExtractTranslation()
                rot_matrix = transform.ExtractRotationMatrix()
                quat = rot_matrix.ExtractRotation().GetQuaternion()
                state[name] = {
                    "prim_path": info["prim_path"],
                    "position": [pos[0], pos[1], pos[2]],
                    "quaternion": [quat.GetReal(),
                                   quat.GetImaginary()[0],
                                   quat.GetImaginary()[1],
                                   quat.GetImaginary()[2]],
                    "size": info["size"],
                    "mass": info["mass"],
                }
        return state

    def restore_scene_state(self, state: dict):
        """Restore all boxes to a previously saved state."""
        stage = omni.usd.get_context().get_stage()
        for name, box_state in state.items():
            prim = stage.GetPrimAtPath(box_state["prim_path"])
            if not prim.IsValid():
                self.create_box(
                    name=name,
                    position=box_state["position"],
                    size=box_state["size"],
                    mass=box_state["mass"],
                )
            else:
                self._reset_box_transform(prim, box_state)

    def _reset_box_transform(self, prim, box_state: dict):
        xformable = UsdGeom.Xformable(prim)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(Gf.Vec3d(*box_state["position"]))
        quat = box_state["quaternion"]
        xformable.AddOrientOp().Set(Gf.Quatf(quat[0], quat[1], quat[2], quat[3]))
        rigid_body = UsdPhysics.RigidBodyAPI(prim)
        if rigid_body:
            rigid_body.GetVelocityAttr().Set(Gf.Vec3f(0, 0, 0))
            rigid_body.GetAngularVelocityAttr().Set(Gf.Vec3f(0, 0, 0))

    # ------------------------------------------------------------------
    # Deletion
    # ------------------------------------------------------------------

    def delete_box(self, prim_path: str) -> bool:
        """Remove a box from the USD stage and internal tracking."""
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(prim_path)
        if not prim.IsValid():
            return False
        stage.RemovePrim(prim_path)
        for name, info in list(self._boxes.items()):
            if info["prim_path"] == prim_path:
                del self._boxes[name]
                break
        return True
