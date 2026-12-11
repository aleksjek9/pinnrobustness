Since we had to use partly outdated Fenics code, we recommend creating an image from the docker files provided to make sure it works.

## 1D Burgers' equation

Simply run main.py from the container provided.

## 1D Burgers' equation with two parameters

Simply run main.py from the container provided.

## 2D Taylor-Green Vortex

Since we ran multiple instances of this in parallel to complete the experiments in time, to reproduce
our runs one has to run main_fem.py and main_pinn.py with different seeds for different steps to repeat the calculations.

Both the seed and step is controlled in main.py. In line 15, you change set_seed(1) to set_seed(2), etc.
The steps run are controlled in line 27. For example, you change "for step in range(0, 30):" to "for step in range(0, 2):".

### main_fem.py

Seed: 1, Steps: 0, 1, 2, 3, 4.

Seed: 2, Steps: 0, 1, 2, 3.

Seed: 3, Steps: 0, 1, 2, 3.

Seed: 4, Steps: 0, 1, 2, 3.

Seed: 5, Steps: 0, 1, 2, 3, 4.

Seed: 6, Steps: 0, 1, 2, 3.

Seed: 7, Steps: 0.

Seed: 8, Steps: 0.

Seed: 9, Steps: 0, 1.

Total steps: 30.

### main_pinn.py

Seed: 1, Steps: 0, 1, 2.

Seed: 2, Steps: 0, 1, 2, 3.

Seed: 3, Steps: 0, 1, 2, 3.

Seed: 4, Steps: 0, 1, 2, 3.

Seed: 5, Steps: 0, 1, 2, 3.

Seed: 6, Steps: 0, 1, 2, 3.

Seed: 7, Steps: 0, 1, 2, 3.

Seed: 8, Steps: 0, 1, 2.

Total steps: 30.

## 3D Taylor-Green Vortex

Same as above, except the PINN/FEM results were gathered after main_pinn.py had completed by running main_fem_pinn.py (with no changes) in each folder for each seed. This separation was done to avoid occupying many cores for the FEM solvers while training PINNs on the GPU.

### main_fem.py

Seed: 1, Steps: 0, 1, 2, 3.

Seed: 2, Steps: 0, 1, 2, 3.

Seed: 3, Steps: 0, 1, 2, 3.

Seed: 4, Steps: 0, 1, 2.

Seed: 5, Steps: 0, 1, 2, 3.

Seed: 6, Steps: 0, 1, 2.

Seed: 7, Steps: 0, 1.

Seed: 8, Steps: 0, 1.

Seed: 9, Steps: 0, 1.

Seed: 10, Steps: 0, 1.

Total steps: 30.

### main_pinn.py

Seed: 1, Steps: 0.

Seed: 2, Steps: 0, 1.

Seed: 3, Steps: 0, 1.

Seed: 4, Steps: 0, 1.

Seed: 5, Steps: 0, 1.

Seed: 6, Steps: 0, 1.

Seed: 7, Steps: 0, 1.

Seed: 8, Steps: 0, 1.

Seed: 9, Steps: 0, 1.

Seed: 10, Steps: 0.

Seed: 11, Steps: 0, 1.

Seed: 12, Steps: 0, 1.

Seed: 13, Steps: 0, 1.

Seed: 14, Steps: 0, 1.

Seed: 15, Steps: 0, 1.

Seed: 16, Steps: 0, 1.

Total steps: 30.
