"""Small USD material helpers used by RGB/Event-visible scene geometry."""

from __future__ import annotations

from typing import Any, Sequence


UNLIT_DISPLAY_COLOR_MATERIAL_PATH = "/World/Looks/NavGO2UnlitDisplayColor"


def _as_rgb(value: Sequence[float]) -> tuple[float, float, float]:
    if len(value) != 3:
        raise ValueError(f"expected three fallback color channels, got {value}")
    color = tuple(float(channel) for channel in value)
    if not all(0.0 <= channel <= 1.0 for channel in color):
        raise ValueError(f"fallback color channels must be within [0, 1], got {color}")
    return color


def define_unlit_display_color_material(
    stage: Any,
    *,
    material_path: str = UNLIT_DISPLAY_COLOR_MATERIAL_PATH,
    fallback_color: Sequence[float] = (0.5, 0.5, 0.5),
) -> Any:
    """Define a shared unlit material that preserves each prim's displayColor."""
    if stage is None:
        raise ValueError("stage is required")
    if not str(material_path).startswith("/"):
        raise ValueError(f"material_path must be absolute, got {material_path!r}")
    color = _as_rgb(fallback_color)

    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, str(material_path))

    reader = UsdShade.Shader.Define(stage, f"{material_path}/DisplayColorReader")
    reader.CreateIdAttr("UsdPrimvarReader_float3")
    reader.CreateInput("varname", Sdf.ValueTypeNames.String).Set("displayColor")
    reader.CreateInput("fallback", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*color))
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float3)

    shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(
        reader.ConnectableAPI(), "result"
    )
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def define_unlit_constant_color_material(
    stage: Any,
    *,
    material_path: str,
    color: Sequence[float],
) -> Any:
    """Define an obstacle-local unlit color without a shared primvar reader."""
    if stage is None:
        raise ValueError("stage is required")
    if not str(material_path).startswith("/"):
        raise ValueError(f"material_path must be absolute, got {material_path!r}")
    rgb = _as_rgb(color)
    from pxr import Gf, Sdf, UsdShade

    material = UsdShade.Material.Define(stage, material_path)
    shader = UsdShade.Shader.Define(stage, f"{material_path}/Shader")
    shader.CreateIdAttr("UsdPreviewSurface")
    emissive = shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f)
    emissive.Set(Gf.Vec3f(*rgb))
    for name in ("diffuseColor", "specularColor"):
        shader.CreateInput(name, Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0, 0.0, 0.0))
    shader.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    shader.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return material


def bind_material_to_prim(prim: Any, material: Any) -> None:
    if prim is None or not prim.IsValid():
        raise ValueError("cannot bind material to an invalid prim")
    from pxr import UsdShade

    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material)
