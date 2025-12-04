# Physics & Optimization Report

## Current Architecture

The simulation uses a custom CPU-based physics engine with the following components:

### 1. Movement Physics
- **Implementation**: Vectorized NumPy operations in `World.update()`.
- **Mechanism**: Global arrays (`pos_arr`, `vel_arr`, `angle_arr`) store state for all individuals. Positions are updated in batch (`pos += vel * dt`), which is highly efficient.
- **Performance**: Excellent. This part is already optimized and is not a bottleneck.

### 2. Collision Detection
- **Implementation**: Grid-based Spatial Partitioning (`src/simulation/grid.py`).
- **Mechanism**: The world is divided into fixed-size cells (e.g., 50x50 pixels). Entities are registered to cells each frame.
- **Querying**: When checking for collisions or sensors, only entities in adjacent cells are checked.
- **Performance**: Good (O(1) lookup), but rebuilding the grid every frame for thousands of moving entities has overhead.

### 3. Sensor System (The Bottleneck)
- **Implementation**: Ray casting in `Individual.cast_rays()`.
- **Mechanism**: Each individual casts multiple rays (default 3-5). For *each ray*, the code iterates through all nearby entities found via the Grid.
- **Complexity**: $O(N \times R \times M)$, where $N$ is population, $R$ is ray count, and $M$ is average neighbors.
- **Issue**: Even with the Grid, Python loops are slow. With 500 individuals and 5 rays, that's 2,500 ray casts per frame, each doing vector math in Python.

## Optimization Options

### Option A: Vectorized Ray Casting (Recommended)
Instead of iterating per individual/ray in Python, we can vectorize the ray casting using NumPy.
- **Concept**: Calculate intersections for *all* rays of *all* individuals against *all* relevant targets in large matrices.
- **Pros**: Keeps code in Python/NumPy, significant speedup (10x-100x) over loops.
- **Cons**: Complex to implement with spatial partitioning (ragged arrays).

### Option B: Cython / Numba
Compile the critical `cast_rays` loop to C machine code.
- **Concept**: Use `@jit` decorator from Numba on the ray casting function.
- **Pros**: Near C-speed for loops. Easy to integrate.
- **Cons**: Requires Numba dependency (heavy).

### Option C: Multiprocessing
Run physics/sensors in a separate process.
- **Concept**: Offload `world.update()` to a worker process.
- **Pros**: Frees up the UI thread (rendering).
- **Cons**: High overhead for data transfer (pickling) between processes. Python's GIL limits true parallelism on shared data.

### Option D: GPU Acceleration (Revisited)
We tried Taichi, but it introduced complexity and potential instability.
- **Alternative**: **ModernGL** (Compute Shaders).
- **Concept**: Write a GLSL Compute Shader to handle positions and sensors.
- **Pros**: Extreme performance (10,000+ agents).
- **Cons**: High complexity, requires writing GLSL code, harder to debug.

## Recommendation

**Start with Option B (Numba)** or **Option A (Vectorization)**.
- **Numba** is the "low hanging fruit". It can speed up the existing Python loops by ~50x by just adding a decorator, without changing the logic structure significantly.
- **Vectorization** is cleaner dependency-wise but harder to write for collision logic.

Given the recent issues with Taichi (GPU), **Numba** is the safest and most effective next step for CPU-based optimization.
