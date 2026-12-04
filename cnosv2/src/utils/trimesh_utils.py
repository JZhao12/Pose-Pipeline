import numpy as np
import trimesh


def load_mesh(path, ORIGIN_GEOMETRY="BOUNDS"):
    mesh = as_mesh(trimesh.load(path))
    if ORIGIN_GEOMETRY == "BOUNDS":
        AABB = mesh.bounds
        center = np.mean(AABB, axis=0)
        mesh.vertices -= center
    return mesh


def get_bbox_from_mesh(mesh):
    AABB = mesh.bounds
    OBB = AABB_to_OBB(AABB)
    return OBB


def get_obj_diameter(mesh_path):
    mesh = load_mesh(mesh_path)
    extents = mesh.extents
    return float(np.linalg.norm(extents))


def as_mesh(scene_or_mesh):
    if isinstance(scene_or_mesh, trimesh.Scene):
        if len(scene_or_mesh.geometry) == 0:
            return trimesh.Trimesh()
        # 保留多材质 Scene 的 UV、贴图、顶点色与节点变换（原实现直接取 vertices/faces 会剥离全部纹理）
        try:
            dumped = scene_or_mesh.dump(concatenate=True)
            if isinstance(dumped, trimesh.Trimesh) and len(dumped.vertices) > 0:
                return dumped
        except Exception:
            pass
        result = trimesh.util.concatenate(
            [
                trimesh.Trimesh(vertices=m.vertices, faces=m.faces)
                for m in scene_or_mesh.geometry.values()
            ]
        )
    else:
        result = scene_or_mesh
    return result


def AABB_to_OBB(AABB):
    """
    AABB bbox to oriented bounding box
    """
    minx, miny, minz, maxx, maxy, maxz = np.arange(6)
    corner_index = np.array(
        [
            minx,
            miny,
            minz,
            maxx,
            miny,
            minz,
            maxx,
            maxy,
            minz,
            minx,
            maxy,
            minz,
            minx,
            miny,
            maxz,
            maxx,
            miny,
            maxz,
            maxx,
            maxy,
            maxz,
            minx,
            maxy,
            maxz,
        ]
    ).reshape((-1, 3))

    corners = AABB.reshape(-1)[corner_index]
    return corners


if __name__ == "__main__":
    mesh_path = (
        "/media/nguyen/Data/dataset/ShapeNet/ShapeNetCore.v2/"
        "03001627/1016f4debe988507589aae130c1f06fb/models/model_normalized.obj"
    )
    mesh = load_mesh(mesh_path)
    bbox = get_bbox_from_mesh(mesh)
    # create a visualization scene with rays, hits, and mesh
    scene = trimesh.Scene([mesh, trimesh.points.PointCloud(bbox)])
    # display the scene
    scene.show()
