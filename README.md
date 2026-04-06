# Generative AI Projects
This repository contains coursework projects in Generative AI from the School of ECE at the Technical University of Crete (Spring Semester 2024-2025).

## Assignment 1
Basic Generative AI implementation focused on 3D geometry.
Topics:
- Implicit Surface Reconstruction: Estimating signed distance functions (SDF) from 3D point clouds.
- KD-Tree Nearest Neighbor Search: Efficiently identifying surface points to compute distances to tangent planes.
- Neural Surface Representation: Training fully connected neural networks to approximate continuous signed distance fields.
- Marching Cubes Algorithm: Reconstructing meshes from learned implicit representations.

## Assignment 2
Basic Generative AI implementation focusing on probabilistic modeling.
Features:
- Model used: Denoising Diffusion Probabilistic Models (DDPM).
- Task solved: Generative modeling of 2D particle distributions (Swiss Roll/Spiral) through iterative denoising.
- Results:
    - Successful synthesis of particles following the target distribution.
    - Final performance measured with a DDPM Chamfer Distance of approximately 11.6568.
    - Stable loss curve convergence over 5000 training iterations.

## Technologies
- Python
- PyTorch (for neural network architecture, weight normalization, and AdamW optimization)
- KD-Tree (for geometric spatial search)
- Marching Cubes (for 3D mesh evaluation)

## How to Run
Go inside each folder and run:
python main.py
