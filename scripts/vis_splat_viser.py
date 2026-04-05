"""Gaussian splats

Viser includes a WebGL-based Gaussian splat renderer.

**Features:**

* :meth:`viser.SceneApi.add_gaussian_splats` to add a Gaussian splat object
* Correct sorting when multiple splat objects are present
* Compositing with other scene objects

.. note::
    This example requires external assets. To download them, run:

    .. code-block:: bash

        git clone https://github.com/nerfstudio-project/viser.git
        cd viser/examples
        ./assets/download_assets.sh
        python 01_scene/09_gaussian_splats.py  # With viser installed.
"""

from __future__ import annotations

import time
import json
from pathlib import Path
from typing import TypedDict

import numpy as np
import numpy.typing as npt
import tyro
from plyfile import PlyData

import viser
from viser import transforms as tf
import trimesh


class SplatFile(TypedDict):
    """Data loaded from an antimatter15-style splat file."""

    centers: npt.NDArray[np.floating]
    """(N, 3)."""
    rgbs: npt.NDArray[np.floating]
    """(N, 3). Range [0, 1]."""
    opacities: npt.NDArray[np.floating]
    """(N, 1). Range [0, 1]."""
    covariances: npt.NDArray[np.floating]
    """(N, 3, 3)."""


def load_splat_file(splat_path: Path, center: bool = False) -> SplatFile:
    """Load an antimatter15-style splat file."""
    start_time = time.time()
    splat_buffer = splat_path.read_bytes()
    bytes_per_gaussian = (
        # Each Gaussian is serialized as:
        # - position (vec3, float32)
        3 * 4
        # - xyz (vec3, float32)
        + 3 * 4
        # - rgba (vec4, uint8)
        + 4
        # - ijkl (vec4, uint8), where 0 => -1, 255 => 1.
        + 4
    )
    assert len(splat_buffer) % bytes_per_gaussian == 0
    num_gaussians = len(splat_buffer) // bytes_per_gaussian

    # Reinterpret cast to dtypes that we want to extract.
    splat_uint8 = np.frombuffer(splat_buffer, dtype=np.uint8).reshape(
        (num_gaussians, bytes_per_gaussian)
    )
    scales = splat_uint8[:, 12:24].copy().view(np.float32)
    wxyzs = splat_uint8[:, 28:32] / 255.0 * 2.0 - 1.0
    Rs = tf.SO3(wxyzs).as_matrix()
    covariances = np.einsum(
        "nij,njk,nlk->nil", Rs, np.eye(3)[None, :, :] * scales[:, None, :] ** 2, Rs
    )
    centers = splat_uint8[:, 0:12].copy().view(np.float32)
    if center:
        centers -= np.mean(centers, axis=0, keepdims=True)
    print(
        f"Splat file with {num_gaussians=} loaded in {time.time() - start_time} seconds"
    )
    return {
        "centers": centers,
        # Colors should have shape (N, 3).
        "rgbs": splat_uint8[:, 24:27] / 255.0,
        "opacities": splat_uint8[:, 27:28] / 255.0,
        # Covariances should have shape (N, 3, 3).
        "covariances": covariances,
    }

def extract_trimesh_from_glb(glb_path: Path | str) -> Optional[trimesh.Trimesh]:
    """
    Extract a trimesh.Trimesh object from a GLB file.
    
    Args:
        glb_path: Path to the GLB file
    
    Returns:
        trimesh.Trimesh object if found, None otherwise
    
    Raises:
        FileNotFoundError: If the GLB file doesn't exist
        ValueError: If the file contains no valid mesh
    """
    glb_path = Path(glb_path)
    
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")
    
    # Load the GLB file
    loaded = trimesh.load(str(glb_path))
    
    # Case 1: It's already a Trimesh object
    if isinstance(loaded, trimesh.Trimesh):
        print(f"Loaded mesh directly: {loaded.vertices.shape[0]} vertices, {loaded.faces.shape[0]} faces")
        return loaded
    
    # Case 2: It's a Scene containing multiple geometries
    if isinstance(loaded, trimesh.Scene):
        print(f"Scene contains {len(loaded.geometry)} geometries")
        
        # Try to find a Trimesh in the scene
        for name, geom in loaded.geometry.items():
            if isinstance(geom, trimesh.Trimesh):
                print(f"Extracted mesh '{name}': {geom.vertices.shape[0]} vertices, {geom.faces.shape[0]} faces")
                return geom
            else:
                print(f"Skipping geometry '{name}' (type: {type(geom).__name__})")
        
        # No Trimesh found in scene
        print("Warning: Scene contains no Trimesh objects")
        return None
    
    # Case 3: Unknown type
    print(f"Warning: Loaded object is neither Trimesh nor Scene (type: {type(loaded).__name__})")
    return None


def extract_all_trimeshes_from_glb(glb_path: Path | str) -> list[trimesh.Trimesh]:
    """
    Extract all trimesh.Trimesh objects from a GLB file.
    
    Args:
        glb_path: Path to the GLB file
    
    Returns:
        List of trimesh.Trimesh objects (empty list if none found)
    """
    glb_path = Path(glb_path)
    
    if not glb_path.exists():
        raise FileNotFoundError(f"GLB file not found: {glb_path}")
    
    loaded = trimesh.load(str(glb_path))
    meshes = []
    
    if isinstance(loaded, trimesh.Trimesh):
        meshes.append(loaded)
    elif isinstance(loaded, trimesh.Scene):
        for name, geom in loaded.geometry.items():
            if isinstance(geom, trimesh.Trimesh):
                print(f"Found mesh '{name}': {geom.vertices.shape[0]} vertices")
                meshes.append(geom)
    
    print(f"Extracted {len(meshes)} mesh(es) from {glb_path.name}")
    return meshes

def load_ply_file(ply_file_path: Path, center: bool = False) -> SplatFile:
    """Load Gaussians stored in a PLY file."""
    start_time = time.time()

    SH_C0 = 0.28209479177387814

    plydata = PlyData.read(ply_file_path)
    v = plydata["vertex"]
    positions = np.stack([v["x"], v["y"], v["z"]], axis=-1)
    scales = np.exp(np.stack([v["scale_0"], v["scale_1"], v["scale_2"]], axis=-1))
    wxyzs = np.stack([v["rot_0"], v["rot_1"], v["rot_2"], v["rot_3"]], axis=1)
    colors = 0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], axis=1)
    opacities = 1.0 / (1.0 + np.exp(-v["opacity"][:, None]))

    Rs = tf.SO3(wxyzs).as_matrix()
    covariances = np.einsum(
        "nij,njk,nlk->nil", Rs, np.eye(3)[None, :, :] * scales[:, None, :] ** 2, Rs
    )
    if center:
        positions -= np.mean(positions, axis=0, keepdims=True)

    num_gaussians = len(v)
    print(
        f"PLY file with {num_gaussians=} loaded in {time.time() - start_time} seconds"
    )
    return {
        "centers": positions,
        "rgbs": colors,
        "opacities": opacities,
        "covariances": covariances,
    }


def scale_splat_to_dimensions(
    splat_data: SplatFile,
    target_dims: tuple[float, float, float],
    reorient_wxyz: np.ndarray | None = None,
) -> SplatFile:
    """
    Scale a Gaussian splat object to match target dimensions.
    
    Args:
        splat_data: The splat data dictionary
        target_dims: Target dimensions as (x, y, z) in meters or desired units
        reorient_wxyz: Optional quaternion (w, x, y, z) to apply before scaling
                       to reorient the splat to its final orientation
        
    Returns:
        Scaled splat data with updated centers and covariances
    """
    centers = splat_data["centers"]
    covariances = splat_data["covariances"]
    
    # Center the object at origin
    center_mass = np.mean(centers, axis=0)
    centered_positions = centers - center_mass
    
    # Determine Rotation Matrix R
    if reorient_wxyz is not None:
        R = tf.SO3(reorient_wxyz).as_matrix()
    else:
        R = np.eye(3)
        
    # 1. Calculate Scale Factors
    # To calculate correct scale factors for anisotropic scaling, 
    # we must measure the object's dimensions *after* alignment to the axes.
    # Align positions: p_aligned = R @ p_centered
    # (Using p @ R.T for row-vectors)
    aligned_positions = centered_positions @ R.T
    
    min_bounds = np.min(aligned_positions, axis=0)
    max_bounds = np.max(aligned_positions, axis=0)
    current_dims = max_bounds - min_bounds
    
    # Avoid division by zero
    current_dims = np.maximum(current_dims, 1e-6)
    
    scale_factors = np.array(target_dims) / current_dims
    S = np.diag(scale_factors)
    
    # 2. Construct Transformation Matrix M
    # We want to Rotate then Scale:
    # x_new = S @ (R @ x) = (S @ R) @ x
    M = S @ R
    
    # 3. Apply Transformation to Centers
    # centers_new = (M @ centers.T).T = centers @ M.T
    scaled_centers = centered_positions @ M.T
    
    # 4. Apply Transformation to Covariances
    # Cov_new = M @ Cov_old @ M.T
    # We use einsum for batch multiplication: 
    # M(i,j) * Cov(n,j,k) * M(l,k) -> Cov_new(n,i,l)
    # Note: M(l,k) is the same as M.T(k,l)
    scaled_covariances = np.einsum("ij,njk,lk->nil", M, covariances, M)
    
    if reorient_wxyz is not None:
        print(f"Reoriented and scaled splat from {current_dims} to {target_dims} (scale factors: {scale_factors})")
    else:
        print(f"Scaled splat from {current_dims} to {target_dims} (scale factors: {scale_factors})")
    
    return {
        "centers": scaled_centers,
        "rgbs": splat_data["rgbs"],
        "opacities": splat_data["opacities"],
        "covariances": scaled_covariances,
    }


def scale_mesh_to_dimensions(
    mesh: trimesh.Trimesh,
    target_dims: tuple[float, float, float],
    reorient_wxyz: np.ndarray | None = None,
) -> trimesh.Trimesh:
    """
    Scale a mesh to match target dimensions.
    
    Args:
        mesh: The trimesh object to scale
        target_dims: Target dimensions as (x, y, z) in meters or desired units
        reorient_wxyz: Optional quaternion (w, x, y, z) to apply before scaling
                       to reorient the mesh to its final orientation
        
    Returns:
        Scaled mesh (creates a copy)
    """
    # Create a copy to avoid modifying the original
    scaled_mesh = mesh.copy()
    
    # Center the mesh at origin first
    scaled_mesh.vertices -= scaled_mesh.centroid
    
    # Apply reorientation if provided
    if reorient_wxyz is not None:
        rotation_matrix = tf.SO3(reorient_wxyz).as_matrix()
        scaled_mesh.vertices = scaled_mesh.vertices @ rotation_matrix.T
    
    # Get current dimensions from bounding box (after reorientation)
    current_dims = scaled_mesh.extents  # Returns (x, y, z) extents
    
    # Calculate scale factors for each axis
    scale_factors = np.array(target_dims) / current_dims
    
    # Apply anisotropic scaling
    scaled_mesh.vertices *= scale_factors
    
    if reorient_wxyz is not None:
        print(f"Reoriented and scaled mesh from {current_dims} to {target_dims} (scale factors: {scale_factors})")
    else:
        print(f"Scaled mesh from {current_dims} to {target_dims} (scale factors: {scale_factors})")
    
    return scaled_mesh

def make_handles(server: viser.ViserServer, splat_data: SplatFile | None, mesh: trimesh.Trimesh | None, idx: int, is_r2r2r: bool = False, pre_rotated: bool = False) -> tuple[viser.GaussianSplatsHandle | None, viser.MeshHandle | None, np.ndarray]:
    """
    Create viser handles for splat and mesh objects.
    
    Args:
        server: Viser server instance
        splat_data: Gaussian splat data (optional)
        mesh: Trimesh object (optional)
        idx: Index for naming/positioning
        is_r2r2r: Whether this is an r2r2r object (affects positioning)
        pre_rotated: If True, objects are already rotated and no scene rotation will be applied
    """
    gs_handle = None
    mesh_handle = None
    
    # Determine scene-level rotation for splat (only if not pre-rotated)
    if is_r2r2r:
        splat_wxyz = np.array([1.0, 0.0, 0.0, 0.0]) if pre_rotated else tf.SO3.from_z_radians(5.0 *np.pi / 9).wxyz
    else:
        splat_wxyz = np.array([1.0, 0.0, 0.0, 0.0]) if pre_rotated else tf.SO3.from_z_radians(np.pi / 2).wxyz
    
    if splat_data is not None:
        gs_handle = server.scene.add_gaussian_splats(
            f"/{idx}/gaussian_splats",
            centers=splat_data["centers"],
            rgbs=splat_data["rgbs"],
            opacities=splat_data["opacities"],
            covariances=splat_data["covariances"],
            position=(0.0, idx * 1.0, 1.0),
            wxyz=splat_wxyz,
        )

    if is_r2r2r:
        mesh_wxyz = np.array([1.0, 0.0, 0.0, 0.0]) if pre_rotated else tf.SO3.from_z_radians(5.2 *np.pi / 9).wxyz
    else:
        mesh_wxyz = np.array([1.0, 0.0, 0.0, 0.0]) if pre_rotated else (tf.SO3.from_z_radians(np.pi / 2) @ tf.SO3.from_x_radians(np.pi / 2)).wxyz
    mesh_position = (0.0, idx * 1.0, 0.0)

    if mesh is not None:
        mesh_handle = server.scene.add_mesh_trimesh(
            f"/{idx}/mesh",
            mesh=mesh,
            wxyz=mesh_wxyz,
            position=mesh_position,
        )
    return gs_handle, mesh_handle, mesh_wxyz

def apply_dataparser_transform(
    splat_data: SplatFile,
    json_path: Path,
) -> SplatFile:
    """
    Apply the inverse dataparser transform to the splat data (to align with world/mesh).
    Matches the logic in dig_pipeline.py for rescaling mesh/points to world.
    
    Args:
        splat_data: The splat data dictionary
        json_path: Path to the json file containing 'transform' and 'scale'
        
    Returns:
        Transformed splat data
    """
    with open(json_path, 'r') as f:
        data = json.load(f)
        
    transform = np.array(data["transform"]) # 3x4
    scale = data["scale"]
    
    R = transform[:3, :3]
    t = transform[:3, 3]
    
    centers = splat_data["centers"]
    covariances = splat_data["covariances"]
    
    # 1. Scale positions (inverse of dataparser scale)
    # In dig_pipeline: poses_homogeneous[:, :3, 3] = poses_homogeneous[:, :3, 3] / scale
    centers_scaled = centers / scale
    
    # 2. Apply inverse transform
    # In dig_pipeline: poses_homogeneous = np.linalg.inv(tf_mat) @ poses_homogeneous
    # T_inv = [R.T, -R.T @ t]
    # For points p (row vectors): p_new = (p_scaled - t) @ R
    transformed_centers = (centers_scaled - t) @ R
    
    # 3. Transform covariances
    # Linear transform M on the points implies Cov_new = M @ Cov @ M.T
    # The total linear transform on points is p_new = (1/s) * R.T @ p + const
    # So M = (1/s) * R.T
    M = (1.0 / scale) * R.T
    
    # einsum "ij,njk,lk->nil" does M @ Cov @ M.T
    transformed_covariances = np.einsum("ij,njk,lk->nil", M, covariances, M)
    
    return {
        "centers": transformed_centers.astype(np.float32),
        "rgbs": splat_data["rgbs"],
        "opacities": splat_data["opacities"],
        "covariances": transformed_covariances.astype(np.float32),
    }


def main(
    save_rescaled_meshes: bool = False,
    splat_mesh_paths: tuple[tuple[Path | None, Path | None], ...] = 
    (
        # (Path("/home/karimelrafi/sam-3d-objects/mug_splat.ply"), Path("/home/karimelrafi/sam-3d-objects/mug_mesh.ply")),
        (Path("/home/karimelrafi/MV-SAM3D/visualization/example/stuffed_toy/example_stuffed_toy_8v_s1a30_s2e30_20251222_130652/result.ply"), Path("/home/karimelrafi/MV-SAM3D/visualization/example/stuffed_toy/example_stuffed_toy_8v_s1a30_s2e30_20251222_130652/result.glb")),
        (Path("/home/karimelrafi/MV-SAM3D/visualization/bowl/bowl/bowl_bowl_single_s1off_s2off_20251226_071734/result.ply"), Path("/home/karimelrafi/MV-SAM3D/visualization/bowl/bowl/bowl_bowl_single_s1off_s2off_20251226_071734/result.glb")),
        # (Path("/home/karimelrafi/MV-SAM3D/visualization/yellow_tape/yellow_tape/yellow_tape_yellow_tape_2v_s1a30_s2e30_20251224_121628/result.ply"), Path("/home/karimelrafi/MV-SAM3D/visualization/yellow_tape/yellow_tape/yellow_tape_yellow_tape_2v_s1a30_s2e30_20251224_121628/result.glb")),
        # (None, Path("/home/karimelrafi/MV-SAM3D/visualization/duct_tape/duct_tape/duct_tape_duct_tape_1_s1off_s2off_20251224_122111/result_rescaled.ply")),
        # (Path("/home/karimelrafi/MV-SAM3D/visualization/duct_tape/duct_tape/duct_tape_duct_tape_1_s1off_s2off_20251224_122111/result.ply"), Path("/home/karimelrafi/MV-SAM3D/visualization/duct_tape/duct_tape/duct_tape_duct_tape_1_s1off_s2off_20251224_122111/result.glb"))
    ),
) -> None:
    server = viser.ViserServer()

    # Add GUI controls for rotation
    rotate_checkbox = server.gui.add_checkbox("Rotate Objects", initial_value=False)
    rotation_speed = server.gui.add_slider(
        "Rotation Speed (rad/s)",
        min=0.0,
        max=5.0,
        step=0.1,
        initial_value=1.0,
    )

    # Store object handles and their initial positions
    object_handles = []

    for i, (splat_path, mesh_path) in enumerate(splat_mesh_paths):
        splat_data = None
        mesh = None
        
        # Load splat data if path is provided
        if splat_path is not None:
            if splat_path.suffix == ".splat":
                splat_data = load_splat_file(splat_path, center=True)
            elif splat_path.suffix == ".ply":
                splat_data = load_ply_file(splat_path, center=True)
            else:
                print(f"Warning: Unknown splat file format {splat_path.suffix}, skipping splat for object {i}")
        
        # Load mesh if path is provided
        if mesh_path is not None:
            if mesh_path.suffix == ".glb":
                loaded_mesh = extract_trimesh_from_glb(mesh_path)
            else:
                loaded_mesh = trimesh.load(mesh_path)
            if isinstance(loaded_mesh, trimesh.Trimesh):
                mesh = loaded_mesh
                # Center the mesh
                mesh.vertices -= mesh.centroid
            else:
                print(f"Warning: Loaded mesh is not a Trimesh object (type: {type(loaded_mesh)}), skipping mesh for object {i}")

        # Skip if both are None
        if splat_data is None and mesh is None:
            print(f"Warning: Both splat and mesh are None for object {i}, skipping")
            continue

        if i == 0 and splat_data is not None:
            splat_data = apply_dataparser_transform(splat_data, Path("/home/karimelrafi/sam-3d-objects/custom_data/r2r2r_dataparser.json"))
        
        gs_handle, mesh_handle, mesh_wxyz = make_handles(server, splat_data, mesh, i, is_r2r2r=i == 0)

        # Store handles and initial positions
        object_handles.append({
            "splat": gs_handle,
            "mesh": mesh_handle,
            "mesh_base_wxyz": mesh_wxyz,
        })

    # which object to rescale based on index of passed in splat_mesh_paths
    rescale_idx = 1
    if rescale_idx < len(splat_mesh_paths):
        last_splat_path = splat_mesh_paths[rescale_idx][0]
        last_mesh_path = splat_mesh_paths[rescale_idx][1]
        
        splat_data = None
        mesh = None
        
        # Load splat data if path is provided
        if last_splat_path is not None:
            if last_splat_path.suffix == ".splat":
                splat_data = load_splat_file(last_splat_path, center=True)
            elif last_splat_path.suffix == ".ply":
                splat_data = load_ply_file(last_splat_path, center=True)
            else:
                print(f"Warning: Unknown splat file format {last_splat_path.suffix}, skipping rescale splat")
        
        # Load mesh if path is provided
        if mesh_path is not None:
            if mesh_path.suffix == ".glb":
                loaded_mesh = extract_trimesh_from_glb(mesh_path)
            else:
                loaded_mesh = trimesh.load(mesh_path)
            if isinstance(loaded_mesh, trimesh.Trimesh):
                mesh = loaded_mesh
                # Center the mesh
                mesh.vertices -= mesh.centroid
            else:
                print(f"Warning: Loaded mesh is not a Trimesh object, skipping rescale mesh")
        
        # Only proceed with rescaling if we have at least one object
        if splat_data is not None or mesh is not None:
            # # coffee maker dimensions (x, y, z) in meters
            # rescaled_dimensions = (0.3, 0.12, 0.22)

            # yellow tape dimensions (x, y, z) in meters
            # rescaled_dimensions = (0.095, 0.095, 0.0254)

            # duct tape dimensions (x, y, z) in meters
            # rescaled_dimensions = (0.13, 0.13, 0.0508)

            # bowl dimensions (x, y, z) in meters
            rescaled_dimensions = (0.1905, 0.1905, 0.0635)
            
            # Get the rotation that will be applied in make_handle for r2r2r
            mesh_target_wxyz = (tf.SO3.from_y_radians(-np.pi / 2) @ tf.SO3.from_z_radians(np.pi / 2)).wxyz #(tf.SO3.from_z_radians(np.pi / 2) @ tf.SO3.from_x_radians(np.pi / 2)).wxyz
            splat_target_wxyz = tf.SO3.from_z_radians(np.pi / 2).wxyz
            
            rescaled_splat_data = scale_splat_to_dimensions(splat_data, rescaled_dimensions, reorient_wxyz=splat_target_wxyz) if splat_data is not None else None
            rescaled_mesh = scale_mesh_to_dimensions(mesh, rescaled_dimensions, reorient_wxyz=mesh_target_wxyz) if mesh is not None else None
            breakpoint()
            # Save rescaled mesh if it exists
            if rescaled_mesh is not None and last_mesh_path is not None and save_rescaled_meshes:
                rescaled_mesh_path = last_mesh_path.parent / f"{last_mesh_path.stem}_rescaled.ply"
                rescaled_mesh.export(str(rescaled_mesh_path))
                print(f"Saved rescaled mesh to: {rescaled_mesh_path}")
            
            gs_handle, mesh_handle, mesh_wxyz = make_handles(server, rescaled_splat_data, rescaled_mesh, i+1, is_r2r2r=True, pre_rotated=True)

            object_handles.append({
                "splat": gs_handle,
                "mesh": mesh_handle,
                "mesh_base_wxyz": mesh_wxyz,
            })

    # Rotation animation loop
    start_time = time.time()
    while True:
        if rotate_checkbox.value:
            current_time = time.time()
            elapsed = current_time - start_time
            angle = elapsed * rotation_speed.value
            
            # Create rotation quaternion around Z-axis
            rotation_z = tf.SO3.from_z_radians(angle)
            
            for obj_data in object_handles:
                # Rotate splat around its own axis (keep position fixed) if it exists
                if obj_data["splat"] is not None:
                    obj_data["splat"].wxyz = (tf.SO3.from_z_radians(np.pi / 2) @ rotation_z).wxyz
                
                # Rotate mesh around its own axis (combine base rotation with z-axis rotation) if it exists
                if obj_data["mesh"] is not None:
                    combined_rotation = rotation_z @ tf.SO3(obj_data["mesh_base_wxyz"])
                    obj_data["mesh"].wxyz = combined_rotation.wxyz
        
        time.sleep(0.016)  # ~60 FPS update rate


if __name__ == "__main__":
    tyro.cli(main)