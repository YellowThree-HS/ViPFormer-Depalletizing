"""Scene construction: textured ground plane and lighting."""

import random
from pathlib import Path
from pxr import UsdGeom, UsdPhysics, UsdShade, UsdLux, Gf, Sdf
import omni.usd


class SceneBuilder:
    """Builds and randomizes the simulation scene (floor, lights)."""

    def __init__(self, floor_texture_dir: str = "assets/floor_processed"):
        self.floor_texture_dir = Path(floor_texture_dir)

    def create_textured_floor(self, size: float = 5.0):
        """Create a ground plane with physics collision and a random texture."""
        stage = omni.usd.get_context().get_stage()
        self.create_lights(stage)

        floor_path = "/World/Floor"
        floor_mesh = UsdGeom.Mesh.Define(stage, floor_path)

        half = size / 2
        points = [
            Gf.Vec3f(-half, -half, 0),
            Gf.Vec3f(half, -half, 0),
            Gf.Vec3f(half, half, 0),
            Gf.Vec3f(-half, half, 0),
        ]
        floor_mesh.GetPointsAttr().Set(points)
        floor_mesh.GetFaceVertexCountsAttr().Set([4])
        floor_mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])

        texcoords = UsdGeom.PrimvarsAPI(floor_mesh).CreatePrimvar(
            "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.varying
        )
        texcoords.Set([
            Gf.Vec2f(0, 0),
            Gf.Vec2f(size, 0),
            Gf.Vec2f(size, size),
            Gf.Vec2f(0, size),
        ])

        floor_mesh.GetNormalsAttr().Set([Gf.Vec3f(0, 0, 1)] * 4)
        UsdPhysics.CollisionAPI.Apply(floor_mesh.GetPrim())
        self._apply_random_floor_texture(floor_path)

    def _apply_random_floor_texture(self, floor_path: str):
        """Bind a randomly chosen floor texture material."""
        stage = omni.usd.get_context().get_stage()

        texture_files = list(self.floor_texture_dir.glob("*.jpg"))
        if not texture_files:
            return

        texture_path = random.choice(texture_files)
        texture_abs_path = str(texture_path.absolute()).replace("\\", "/")

        mat_path = "/World/Materials/FloorMaterial"
        material = UsdShade.Material.Define(stage, mat_path)

        shader_path = f"{mat_path}/Shader"
        shader = UsdShade.Shader.Define(stage, shader_path)
        shader.CreateIdAttr("UsdPreviewSurface")

        st_reader_path = f"{mat_path}/stReader"
        st_reader = UsdShade.Shader.Define(stage, st_reader_path)
        st_reader.CreateIdAttr("UsdPrimvarReader_float2")
        st_reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
        st_reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)

        tex_path = f"{mat_path}/DiffuseTexture"
        tex_sampler = UsdShade.Shader.Define(stage, tex_path)
        tex_sampler.CreateIdAttr("UsdUVTexture")
        tex_sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(texture_abs_path)
        tex_sampler.CreateInput("wrapS", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_sampler.CreateInput("wrapT", Sdf.ValueTypeNames.Token).Set("repeat")
        tex_sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)

        tex_sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(
            st_reader.ConnectableAPI(), "result"
        )
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
            tex_sampler.ConnectableAPI(), "rgb"
        )
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.8)
        shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)

        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")

        floor_prim = stage.GetPrimAtPath(floor_path)
        UsdShade.MaterialBindingAPI(floor_prim).Bind(material)

    def randomize_floor_texture(self):
        """Swap the floor texture to a new random one (called per round)."""
        stage = omni.usd.get_context().get_stage()

        texture_files = list(self.floor_texture_dir.glob("*.jpg"))
        if not texture_files:
            return

        texture_path = random.choice(texture_files)
        texture_abs_path = str(texture_path.absolute()).replace("\\", "/")

        tex_path = "/World/Materials/FloorMaterial/DiffuseTexture"
        tex_prim = stage.GetPrimAtPath(tex_path)
        if tex_prim.IsValid():
            tex_sampler = UsdShade.Shader(tex_prim)
            tex_sampler.GetInput("file").Set(texture_abs_path)

    def create_lights(self, stage=None):
        """Create ambient dome light and a directional sun light."""
        if stage is None:
            stage = omni.usd.get_context().get_stage()

        dome_light = UsdLux.DomeLight.Define(stage, "/World/DomeLight")
        dome_light.GetIntensityAttr().Set(500)

        sun_light = UsdLux.DistantLight.Define(stage, "/World/SunLight")
        sun_light.GetIntensityAttr().Set(1000)
        sun_xform = UsdGeom.Xformable(sun_light.GetPrim())
        sun_xform.AddRotateXYZOp().Set(Gf.Vec3f(-45, 30, 0))
