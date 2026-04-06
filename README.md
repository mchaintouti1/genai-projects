# Generative AI & RL Projects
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


## RL-Exercise-1: 
This notebook implements and visualizes the **Upper Confidence Bound (UCB)** algorithm, a classic multi-armed bandit strategy used to navigate the exploration-exploitation trade-off in recommendation systems.
The code simulates a scenario where an AI must recommend articles to different types of users. The goal is to maximize the **Click-Through Rate (CTR)** by learning which article performs best for each user segment while minimizing "regret" (the difference between the optimal choice and the actual choice).

---

## Technical Components
### Simulation Parameters
The environment is initialized with:
*   **Articles ($k$):** 5
*   **User Types:** 4
*   **Horizon ($T$):** 1000 rounds
*   **Click Probability Matrix:** A $4 \times 5$ matrix defining the ground-truth likelihood of a user type clicking on a specific article.

---

## Visualization and Analysis
The notebook concludes by plotting two metrics:
1.  **Experimental Regret:** The actual cumulative regret observed during the simulation.
2.  **Theoretical Regret:** A logarithmic growth curve calculated as $\sqrt{num\_user\_types \cdot k \cdot t \cdot \ln(t)}$, representing the upper bound of expected regret for the UCB algorithm.

---

## Dependencies
To run this notebook, you need:
*   `numpy`
*   `matplotlib`
*   `math`

---

## RL-Exercise 2:
This README provides an overview of the Python notebook designed to analyze a specific dataset (referenced as source 10), which appears to involve data visualization and potentially machine learning or signal processing based on the output figures.
This notebook is a computational environment (Google Colab) used for data processing and visualization. It utilizes standard Python data science libraries to interpret datasets and present them through graphical representations.

### ### Key Features
*   **Google Drive Integration:** Automatically mounts Google Drive to access external datasets and save results.
*   **Data Visualization:** Generates high-resolution plots (1000x500) to identify trends, distributions, or signal patterns within the data.
*   **Interactive Analysis:** Built-in support for iterative code execution and immediate feedback.

---

## ## Technical Specifications

### ### Core Model & Environment
*   **Runtime:** Python 3
*   **Platform:** Google Colab / Jupyter Notebook
*   **Major Dependencies:**
    *   `matplotlib`: For rendering the dual-axis and single-axis figures.
    *   `google.colab`: For drive mounting and environment management.
---
### ### Prerequisites
To run this notebook, you will need:
1.  A Google Account to access Colab.
2.  The target dataset stored in your Google Drive at the specified path (or adjusted within the `drive.mount` cell).

### ### Execution Steps
1.  **Mount Storage:** Run the first cell to connect your Google Drive.
2.  **Install Libraries:** Ensure all required plotting libraries are installed (standard Colab environments include these by default).
3.  **Run Analysis:** Execute the code cells sequentially to process the data and generate the figures shown in the output.

---
