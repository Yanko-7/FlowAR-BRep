from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
import trimesh
import trimesh.sample
from scipy.stats import entropy
from tqdm import tqdm

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _chamfer_one_dir_kernel(
        A_ptr,
        B_ptr,
        Out_ptr,
        N_B,
        P: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pair_id = tl.program_id(0)
        m_block = tl.program_id(1)
        a_idx = pair_id // N_B
        b_idx = pair_id % N_B

        offs_m = m_block * BLOCK_M + tl.arange(0, BLOCK_M)
        mask_m = offs_m < P

        a_base = A_ptr + a_idx * (P * 3) + offs_m * 3
        ax = tl.load(a_base + 0, mask=mask_m, other=0.0)
        ay = tl.load(a_base + 1, mask=mask_m, other=0.0)
        az = tl.load(a_base + 2, mask=mask_m, other=0.0)

        min_d2 = tl.full([BLOCK_M], float("inf"), dtype=tl.float32)
        b_row_base = B_ptr + b_idx * (P * 3)

        for n0 in range(0, P, BLOCK_N):
            offs_n = n0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < P
            b_base = b_row_base + offs_n * 3
            bx = tl.load(b_base + 0, mask=mask_n, other=0.0)
            by = tl.load(b_base + 1, mask=mask_n, other=0.0)
            bz = tl.load(b_base + 2, mask=mask_n, other=0.0)

            dx = ax[:, None] - bx[None, :]
            dy = ay[:, None] - by[None, :]
            dz = az[:, None] - bz[None, :]
            d2 = dx * dx + dy * dy + dz * dz
            d2 = tl.where(mask_n[None, :], d2, float("inf"))
            min_d2 = tl.minimum(min_d2, tl.min(d2, axis=1))

        partial = tl.sum(tl.where(mask_m, min_d2, 0.0), axis=0) / P
        tl.atomic_add(Out_ptr + pair_id, partial)

    TRITON_AVAILABLE = True
except ImportError:
    TRITON_AVAILABLE = False


def _find_files(root: Path, extensions: tuple[str, ...]) -> list[Path]:
    exts = {e.lower() for e in extensions}
    if root.is_file():
        return [root] if root.suffix.lower() in exts else []
    return sorted(p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in exts)


def normalize_and_align_pc(points: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    pts = pts - pts.mean(axis=0)
    scale = float(np.max(np.abs(pts)))
    if scale > 0.0:
        pts = pts / scale

    centered = pts - pts.mean(axis=0)
    dims = centered.max(axis=0) - centered.min(axis=0)
    axis_order = np.argsort(dims)[::-1]
    aligned = np.empty_like(centered)
    aligned[:, 0] = centered[:, axis_order[0]]
    aligned[:, 1] = centered[:, axis_order[2]]
    aligned[:, 2] = centered[:, axis_order[1]]
    if aligned[:, 2].mean() < 0.0:
        aligned[:, 2] *= -1.0
    return aligned.astype(np.float32)


def _sample_points_from_shape(shape, n_points: int, deflection: float = 0.01) -> np.ndarray | None:
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
    from OCC.Core.TopAbs import TopAbs_FACE
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopLoc import TopLoc_Location

    BRepMesh_IncrementalMesh(shape, deflection)
    vertices: list[list[float]] = []
    faces: list[list[int]] = []
    vert_offset = 0
    exp = TopExp_Explorer(shape, TopAbs_FACE)
    while exp.More():
        face = exp.Current()
        location = TopLoc_Location()
        tri = BRep_Tool.Triangulation(face, location)
        if tri is not None:
            identity = location.IsIdentity()
            for i in range(1, tri.NbNodes() + 1):
                node = tri.Node(i)
                if not identity:
                    node = node.Transformed(location.Transformation())
                vertices.append([node.X(), node.Y(), node.Z()])
            for j in range(1, tri.NbTriangles() + 1):
                n1, n2, n3 = tri.Triangle(j).Get()
                faces.append([vert_offset + n1 - 1, vert_offset + n2 - 1, vert_offset + n3 - 1])
            vert_offset = len(vertices)
        exp.Next()
    if not vertices or not faces:
        return None
    mesh = trimesh.Trimesh(
        vertices=np.asarray(vertices, dtype=np.float64),
        faces=np.asarray(faces, dtype=np.int32),
        process=False,
    )
    pts, _ = trimesh.sample.sample_surface(mesh, n_points)
    return pts.astype(np.float32)


def _load_single_pc(args: tuple[str, int, float, int]) -> np.ndarray | None:
    path_str, n_points, deflection, seed = args
    path = Path(path_str)
    try:
        np.random.seed(seed)
        if path.suffix.lower() == ".ply":
            geom = trimesh.load(str(path), process=False)
            pts = np.asarray(geom.vertices, dtype=np.float32)
            if len(pts) == 0:
                return None
            if len(pts) > n_points:
                idx = np.random.choice(len(pts), n_points, replace=False)
                pts = pts[idx]
            elif len(pts) < n_points:
                idx = np.random.choice(len(pts), n_points, replace=True)
                pts = pts[idx]
        else:
            from OCC.Core.IFSelect import IFSelect_RetDone
            from OCC.Core.STEPControl import STEPControl_Reader

            reader = STEPControl_Reader()
            if reader.ReadFile(str(path)) != IFSelect_RetDone:
                return None
            reader.TransferRoots()
            pts = _sample_points_from_shape(reader.OneShape(), n_points, deflection)
            if pts is None or len(pts) != n_points:
                return None
        if not np.isfinite(pts).all():
            return None
        return normalize_and_align_pc(pts)
    except Exception:
        return None


def load_point_clouds(
    folder: Path,
    n_points: int = 2000,
    deflection: float = 0.01,
    workers: int = 16,
    seed: int = 0,
    desc: str = "Loading point clouds",
) -> np.ndarray:
    ply_files = _find_files(folder, (".ply",))
    files = ply_files if ply_files else _find_files(folder, (".step", ".stp"))
    if not files:
        raise ValueError(f"No .ply or .step/.stp files found in {folder}")

    tasks = [(str(p), n_points, deflection, (seed + i) % (2**31)) for i, p in enumerate(files)]
    pcs: list[np.ndarray] = []
    if workers > 1 and len(tasks) > 1:
        ctx = multiprocessing.get_context("spawn")
        chunksize = max(1, min(64, len(tasks) // (workers * 4) or 1))
        with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as ex:
            for pc in tqdm(
                ex.map(_load_single_pc, tasks, chunksize=chunksize), total=len(tasks), desc=desc
            ):
                if pc is not None:
                    pcs.append(pc)
    else:
        for task in tqdm(tasks, desc=desc):
            pc = _load_single_pc(task)
            if pc is not None:
                pcs.append(pc)

    if not pcs:
        raise ValueError(f"Failed to load any valid point clouds from {folder}")
    return np.stack(pcs, axis=0)


@torch.no_grad()
def pairwise_chamfer_distance(
    sample_pcs: torch.Tensor,
    ref_pcs: torch.Tensor,
    batch_size: int = 64,
) -> torch.Tensor:
    n_sample, n_pts, _ = sample_pcs.shape
    n_ref = ref_pcs.shape[0]
    if sample_pcs.is_cuda and TRITON_AVAILABLE:
        a_c = sample_pcs.contiguous()
        b_c = ref_pcs.contiguous()
        out = torch.empty((n_sample, n_ref), device=sample_pcs.device, dtype=torch.float32)
        block_m, block_n = 128, 128
        n_m = triton.cdiv(n_pts, block_m)
        block_a = max(1, min(128, batch_size * 2))
        for i0 in range(0, n_sample, block_a):
            i1 = min(n_sample, i0 + block_a)
            sub_a = a_c[i0:i1]
            m_a = i1 - i0
            fwd = torch.zeros((m_a, n_ref), device=sample_pcs.device, dtype=torch.float32)
            _chamfer_one_dir_kernel[(m_a * n_ref, n_m)](
                sub_a, b_c, fwd, n_ref, n_pts, block_m, block_n
            )
            rev = torch.zeros((n_ref, m_a), device=sample_pcs.device, dtype=torch.float32)
            _chamfer_one_dir_kernel[(n_ref * m_a, n_m)](
                b_c, sub_a, rev, m_a, n_pts, block_m, block_n
            )
            out[i0:i1] = fwd + rev.T
        return out

    all_cd = torch.empty((n_sample, n_ref), device=sample_pcs.device, dtype=torch.float32)
    for i in tqdm(range(n_sample), desc="Chamfer CD", leave=False):
        s_pc = sample_pcs[i].unsqueeze(0)
        for j0 in range(0, n_ref, batch_size):
            j1 = min(n_ref, j0 + batch_size)
            r_batch = ref_pcs[j0:j1]
            s_exp = s_pc.expand(r_batch.shape[0], -1, -1)
            d2 = torch.cdist(s_exp, r_batch, p=2.0).square()
            dl = d2.min(dim=2).values.mean(dim=1)
            dr = d2.min(dim=1).values.mean(dim=1)
            all_cd[i, j0:j1] = dl + dr
    return all_cd


def compute_cov_mmd(
    sample_pcs: torch.Tensor, ref_pcs: torch.Tensor, batch_size: int = 64
) -> tuple[float, float]:
    all_dist = pairwise_chamfer_distance(sample_pcs, ref_pcs, batch_size=batch_size)
    _, min_idx_from_smp = torch.min(all_dist, dim=1)
    min_val_from_ref, _ = torch.min(all_dist, dim=0)
    mmd = float(min_val_from_ref.mean().item())
    cov = float(min_idx_from_smp.unique().numel()) / float(ref_pcs.shape[0])
    return cov, mmd


def _occupancy_counts(pclouds: np.ndarray, resolution: int = 28) -> np.ndarray:
    spacing = 2.0 / float(resolution - 1)
    idx = np.clip(np.rint((pclouds + 1.0) / spacing).astype(np.int64), 0, resolution - 1)
    flat = (idx[..., 0] * resolution + idx[..., 1]) * resolution + idx[..., 2]
    return np.bincount(flat.ravel(), minlength=resolution**3).astype(np.float64)


def compute_jsd(sample_pcs: np.ndarray, ref_pcs: np.ndarray, resolution: int = 28) -> float:
    p = _occupancy_counts(sample_pcs, resolution=resolution)
    q = _occupancy_counts(ref_pcs, resolution=resolution)
    p = p / p.sum()
    q = q / q.sum()
    e1 = float(entropy(p, base=2))
    e2 = float(entropy(q, base=2))
    e_mix = float(entropy(0.5 * (p + q), base=2))
    return e_mix - 0.5 * (e1 + e2)


def evaluate_distribution(
    sample_pcs: np.ndarray,
    ref_pcs: np.ndarray,
    *,
    n_test: int = 1000,
    multi: float = 3.0,
    times: int = 10,
    batch_size: int = 64,
    seed: int = 0,
    device: torch.device,
) -> dict[str, float]:
    rng = random.Random(seed)
    n_ref_use = min(n_test, len(ref_pcs))
    n_smp_use = min(int(round(multi * n_ref_use)), len(sample_pcs))
    if n_ref_use < n_test or n_smp_use < int(round(multi * n_test)):
        print(
            f"[warn] Sampling {n_smp_use} gen vs {n_ref_use} ref per trial "
            f"(available: {len(sample_pcs)} gen, {len(ref_pcs)} ref)"
        )

    covs, mmds, jsds = [], [], []
    for trial in range(times):
        smp_idx = rng.sample(range(len(sample_pcs)), n_smp_use)
        ref_idx = rng.sample(range(len(ref_pcs)), n_ref_use)
        sub_smp = sample_pcs[smp_idx]
        sub_ref = ref_pcs[ref_idx]

        jsd = compute_jsd(sub_smp, sub_ref, resolution=28)
        cov, mmd = compute_cov_mmd(
            torch.from_numpy(sub_smp).to(device=device, dtype=torch.float32),
            torch.from_numpy(sub_ref).to(device=device, dtype=torch.float32),
            batch_size=batch_size,
        )
        covs.append(cov)
        mmds.append(mmd)
        jsds.append(jsd)
        print(
            f"  [Trial {trial + 1}/{times}] COV={cov * 100:.2f}% | "
            f"MMD={mmd * 100:.4f} (raw {mmd:.6f}) | JSD={jsd * 100:.4f} (raw {jsd:.6f})"
        )

    avg_cov = float(np.mean(covs))
    avg_mmd = float(np.mean(mmds))
    avg_jsd = float(np.mean(jsds))
    return {
        "cov_pct": avg_cov * 100.0,
        "mmd_x100": avg_mmd * 100.0,
        "jsd_x100": avg_jsd * 100.0,
        "cov_raw": avg_cov,
        "mmd_raw": avg_mmd,
        "jsd_raw": avg_jsd,
        "n_gen_used": n_smp_use,
        "n_ref_used": n_ref_use,
        "trials": times,
    }


def _is_watertight(shape) -> bool:
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE
    from OCC.Core.TopExp import topexp
    from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape

    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map)
    if edge_face_map.Size() == 0:
        return False
    for i in range(1, edge_face_map.Size() + 1):
        if BRep_Tool.Degenerated(edge_face_map.FindKey(i)):
            continue
        if edge_face_map.FindFromIndex(i).Size() < 2:
            return False
    return True


def _extract_topo_stats(shape) -> tuple[int, list[int], list[int]]:
    from OCC.Core.BRep import BRep_Tool
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_WIRE
    from OCC.Core.TopExp import TopExp_Explorer, topexp
    from OCC.Core.TopoDS import topods
    from OCC.Core.TopTools import TopTools_IndexedMapOfShape

    face_map = TopTools_IndexedMapOfShape()
    topexp.MapShapes(shape, TopAbs_FACE, face_map)
    n_faces = face_map.Size()
    loops_per_face: list[int] = []
    edges_per_loop: list[int] = []
    for i in range(1, n_faces + 1):
        face = topods.Face(face_map.FindKey(i))
        w_exp = TopExp_Explorer(face, TopAbs_WIRE)
        n_loops = 0
        while w_exp.More():
            wire = topods.Wire(w_exp.Current())
            n_loops += 1
            e_exp = TopExp_Explorer(wire, TopAbs_EDGE)
            n_edges = 0
            while e_exp.More():
                edge = topods.Edge(e_exp.Current())
                if not BRep_Tool.Degenerated(edge):
                    n_edges += 1
                e_exp.Next()
            if n_edges > 0:
                edges_per_loop.append(n_edges)
            w_exp.Next()
        loops_per_face.append(n_loops)
    return n_faces, loops_per_face, edges_per_loop


def _inspect_step_worker(
    path_str: str,
) -> tuple[bool, tuple[int, list[int], list[int]] | None]:
    try:
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
        from OCC.Core.IFSelect import IFSelect_RetDone
        from OCC.Core.STEPControl import STEPControl_Reader

        reader = STEPControl_Reader()
        if reader.ReadFile(path_str) != IFSelect_RetDone:
            return False, None
        reader.TransferRoots()
        shape = reader.OneShape()
        if shape.IsNull():
            return False, None

        valid = bool(BRepCheck_Analyzer(shape).IsValid()) and _is_watertight(shape)
        topo = _extract_topo_stats(shape) if valid else None
        return valid, topo
    except Exception:
        return False, None


def main():
    parser = argparse.ArgumentParser(description="Table 1 B-Rep generation evaluation")
    parser.add_argument("--gen-dir", type=Path, required=True, help="Generated STEP (or PLY) dir")
    parser.add_argument(
        "--ref-dir", type=Path, default=None, help="Reference test PLY or STEP dir for COV/MMD/JSD"
    )
    parser.add_argument(
        "--total-generated",
        type=int,
        default=None,
        help="Total generation attempts (denominator for Validity when only valid STEPs are saved)",
    )
    parser.add_argument("--n-points", type=int, default=2000)
    parser.add_argument("--deflection", type=float, default=0.01)
    parser.add_argument("--n-test", type=int, default=1000)
    parser.add_argument("--multi", type=float, default=3.0)
    parser.add_argument("--times", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument(
        "--workers", type=int, default=min(16, max(1, (os.cpu_count() or 1) // 2))
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--skip-dist", action="store_true", help="Skip COV/MMD/JSD")
    parser.add_argument("--skip-validity", action="store_true", help="Skip OCCT validity/topo")
    parser.add_argument("--output", type=Path, default=None, help="Save JSON report to this path")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    results: dict = {}
    gen_steps = _find_files(args.gen_dir, (".step", ".stp"))

    if gen_steps and not args.skip_validity:
        valid_count = 0
        faces_list, loops_list, edges_list = [], [], []
        ctx = multiprocessing.get_context("spawn")
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=ctx) as ex:
            futures = [ex.submit(_inspect_step_worker, str(p)) for p in gen_steps]
            for fut in tqdm(as_completed(futures), total=len(futures), desc="Inspecting STEPs"):
                is_valid, topo = fut.result()
                if is_valid:
                    valid_count += 1
                    if topo is not None:
                        n_f, lpf, epl = topo
                        faces_list.append(n_f)
                        loops_list.extend(lpf)
                        edges_list.extend(epl)

        denom = args.total_generated if args.total_generated is not None else len(gen_steps)
        validity_pct = 100.0 * valid_count / max(1, denom)
        results["validity"] = {
            "valid_pct": validity_pct,
            "valid_count": valid_count,
            "step_files": len(gen_steps),
            "denominator": denom,
        }
        if faces_list:
            results["topology"] = {
                "mean_faces_per_solid": float(np.mean(faces_list)),
                "mean_loops_per_face": float(np.mean(loops_list)) if loops_list else 0.0,
                "mean_edges_per_loop": float(np.mean(edges_list)) if edges_list else 0.0,
            }
        print(
            f"Validity: {valid_count}/{denom} = {validity_pct:.2f}% | "
            f"faces/solid={results.get('topology', {}).get('mean_faces_per_solid', 0):.2f}"
        )

    if not args.skip_dist and args.ref_dir is not None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        ref_pcs = load_point_clouds(
            args.ref_dir,
            n_points=args.n_points,
            deflection=args.deflection,
            workers=args.workers,
            seed=args.seed,
            desc="Loading reference PCs",
        )
        gen_pcs = load_point_clouds(
            args.gen_dir,
            n_points=args.n_points,
            deflection=args.deflection,
            workers=args.workers,
            seed=args.seed + 1000000,
            desc="Loading generated PCs",
        )
        results["distribution"] = evaluate_distribution(
            gen_pcs,
            ref_pcs,
            n_test=args.n_test,
            multi=args.multi,
            times=args.times,
            batch_size=args.batch_size,
            seed=args.seed,
            device=device,
        )

    print("\n=== Summary ===")
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        print(f"Saved report -> {args.output}")


if __name__ == "__main__":
    main()
