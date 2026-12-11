import numpy as np
import os
import random
from sklearn.metrics import root_mean_squared_error
from fem import tgv_vortex
from data import get_data
import numpy as np
import torch, glob, re
from mpi4py import MPI

comm = MPI.COMM_WORLD
rank = comm.Get_rank()

#This was mpirun with 55 cores for each noise level set

def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

fem_errors = [] #Where PINN/FEM results are saved

#Get x_test and y_test data to evaluate error after
data = get_data()
x_test, y_test, x_train, y_train, x_val, y_val, pde_x, _, _ = data
y_test = y_test[~np.isclose(x_test[:, 3], 0.0), 0:3]
x_test = x_test[x_test[:, 3] != 0.0]

#Get parameters for noise level we are testing
files = [f for f in glob.glob("results/pinn_results*.npy")
         if os.path.basename(f)[len("pinn_results"):-4].isdigit()]

pinn_parameters = []

for value in range(0, 8):
    noise_level = []
    for file in files:
        pinn_result = np.load(file, allow_pickle=True)
        number = pinn_result[1][value]
        noise_level.append(number)
    pinn_parameters.append(noise_level)
        
set_seed(0)

for level in range(0, 8):
    noise_level = []
    for value in pinn_parameters[level]:
        fem_result = tgv_vortex([float(value)], pinn=x_test)
        error = root_mean_squared_error(np.array(fem_result)[:, 0:3], y_test[:, 0:3])
        noise_level.append(error)
    fem_errors.append(noise_level)
    if rank == 0:
        np.save("./results/fem_pinn_results_temp.npy", fem_errors)

#Save the noise level we have tested
if rank == 0:
    np.save("./results/fem_pinn_results.npy", fem_errors)