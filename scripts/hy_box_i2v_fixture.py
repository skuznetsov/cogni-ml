"""Render a single static cube for paired I2V tests with Blender."""

import math
from pathlib import Path
import sys

import bpy
from mathutils import Vector


def material(name, color):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    shader = mat.node_tree.nodes.get("Principled BSDF")
    shader.inputs["Base Color"].default_value = (*color, 1.0)
    shader.inputs["Roughness"].default_value = 0.46
    return mat


def oak(i):
    mat = material(f"Oak {i}", (0.65, 0.42, 0.2))
    nodes = mat.node_tree.nodes
    link = mat.node_tree.links.new
    coords = nodes.new("ShaderNodeTexCoord")
    stretch = nodes.new("ShaderNodeVectorMath")
    stretch.operation = "MULTIPLY"
    stretch.inputs[1].default_value = (16, 1.65, 1)
    link(coords.outputs["Generated"], stretch.inputs[0])
    grain = nodes.new("ShaderNodeTexNoise")
    grain.noise_dimensions = "4D"
    grain.inputs["W"].default_value = 1.47 * i
    grain.inputs["Scale"].default_value = 2.0
    grain.inputs["Detail"].default_value = 3.0
    grain.inputs["Distortion"].default_value = 0.43
    link(stretch.outputs[0], grain.inputs[0])
    ramp = nodes.new("ShaderNodeValToRGB")
    stops = ramp.color_ramp.elements
    stops[0].position = 0.33
    stops[0].color = (0.054, 0.043, 0.035, 1)
    stops[1].position = 0.64
    stops[1].color = (0.74, 0.65, 0.54, 1)
    stops.new(0.45).color = (0.31, 0.26, 0.21, 1)
    link(grain.outputs["Fac"], ramp.inputs[0])
    link(ramp.outputs[0], nodes.get("Principled BSDF").inputs["Base Color"])
    return mat


def box(xyz, size, mat, bevel):
    bpy.ops.mesh.primitive_cube_add(size=1, location=xyz)
    o = bpy.context.object
    o.dimensions = size
    bpy.ops.object.transform_apply(location=False, rotation=False, scale=True)
    o.data.materials.append(mat)
    mod = o.modifiers.new("Rounded edges", "BEVEL")
    mod.width, mod.segments = bevel, 5
    return o


def aim(o, height):
    o.rotation_euler = (
        (Vector((0, 0, height)) - o.location).to_track_quat("-Z", "Y").to_euler()
    )


def emblem(cube, kind):
    """Opaque white ink on the front, in cube-local coordinates."""
    if kind == "plus":
        a, b = 0.31, 0.094
        points = [
            (-b, -a),
            (b, -a),
            (b, -b),
            (a, -b),
            (a, b),
            (b, b),
            (b, a),
            (-b, a),
            (-b, b),
            (-a, b),
            (-a, -b),
            (-b, -b),
        ]
        faces = [tuple(range(len(points)))]
    else:
        n = 96
        points = [
            (r * math.cos(t * math.tau / n), r * math.sin(t * math.tau / n))
            for r in (0.31, 0.17)
            for t in range(n)
        ]
        faces = [(i, (i + 1) % n, n + (i + 1) % n, n + i) for i in range(n)]
    mesh = bpy.data.meshes.new("Printed mark")
    mesh.from_pydata([(x, -0.551, z) for x, z in points], [], faces)
    ink = bpy.data.objects.new("Plus" if kind == "plus" else "Ring", mesh)
    bpy.context.scene.collection.objects.link(ink)
    ink.parent = cube
    ink.data.materials.append(material("White ink", (0.94, 0.94, 0.94)))


def render(path, marked=None, symbol=None, offset_x=0.0):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.samples = 24
    s.cycles.use_denoising = True
    s.cycles.seed = 23
    s.render.resolution_x, s.render.resolution_y = 512, 288
    s.render.resolution_percentage = 100
    s.render.image_settings.color_mode = "RGB"
    s.render.filepath = str(path)
    s.world = bpy.data.worlds.new("Studio")
    s.world.color = (0.38, 0.4, 0.45)
    for i in range(-5, 12):
        box((0, 0.93 * i, -0.09), (15, 0.928, 0.18), oak(i), 0.007)
    paint = (
        material("Cobalt", (0.005, 0.072, 0.72))
        if marked == "blue"
        else material("Vermilion", (0.64, 0.011, 0.005))
    )
    cube = box((offset_x, 0, 0.55), (1.1,) * 3, paint, 0.033)
    cube.rotation_euler.z = math.radians(-10)
    if marked:
        emblem(cube, symbol or ("plus" if marked == "red" else "ring"))
    bpy.ops.object.camera_add(location=(0, -7.3, 3.8))
    s.camera = bpy.context.object
    s.camera.data.lens = 48
    aim(s.camera, 0.52)
    for location, size, power in [((-3, -3.5, 5.5), 3.6, 550), ((2, 2.5, 4), 4.5, 240)]:
        bpy.ops.object.light_add(type="AREA", location=location)
        lamp = bpy.context.object
        lamp.data.energy, lamp.data.size = power, size
        aim(lamp, 0.5)
    s.view_settings.view_transform = "AgX"
    bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--marked", choices=["red", "blue"])
    parser.add_argument("--symbol", choices=["plus", "ring"])
    parser.add_argument("--offset-x", type=float, default=0.0, help="World-space X")
    args = parser.parse_args(sys.argv[sys.argv.index("--") + 1 :])
    if not -1.5 <= args.offset_x <= 1.5:
        parser.error("--offset-x must be finite and within [-1.5, 1.5]")
    if args.symbol and not args.marked:
        parser.error("--symbol requires --marked")
    target = args.output.resolve()
    if target.exists():
        raise FileExistsError(target)
    render(target, args.marked, args.symbol, args.offset_x)
