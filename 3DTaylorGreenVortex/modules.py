import numpy as np
import time
import random
import secrets
import torch
import torch.nn as nn
import torch.autograd as autograd
import torch.optim as optim
import uuid


def gradient(output, input, create=True):
    '''Get gradient output with regards to input.'''

    grad = autograd.grad(
        outputs=output,
        inputs=input,
        grad_outputs=torch.ones_like(output),
        create_graph=create,
        retain_graph=True,
    )[0]

    return grad

class Model(nn.Module):
    
    def __init__(self, name):
        """Initialize the neural network model."""
        super().__init__()

        self.network = self.create_network()
        
        self.id = str(uuid.uuid4())[:5]
        self.start_time = time.time()
        self.epoch = 0
        self.weight = 1
        self.best_weight = None
        self.minutes = []
        self.phy_history = []
        self.data_history = []
        self.val_history = []
        self.parameter_history = []
        self.weights_history = []
        self.name = name
        self.cc = None
        self.ev = None
        self.pde = None
        self.visc = nn.Parameter(data=torch.tensor([4.99007631268])) # log(e^4.99685840735−1) to get 5 with offset softplus
        self.network.register_parameter("visc", self.visc)

        # Optimizers
        self.adam_optimizer = optim.AdamW(self.network.parameters(), weight_decay=0)
        self.lbfgs_optimizer = torch.optim.LBFGS(
            self.network.parameters(),
            lr=1.0,
            max_iter=50000,
            history_size=50,
            tolerance_grad=1e-9,
            tolerance_change=1e-12,
            line_search_fn="strong_wolfe"
        )

        self.val_loss = None
        self.later_val_loss = None
        self.later_phy_loss = None
        self.x_test = None
        self.y_test = None
        self.total_history = []
        

    def create_network(self):
        #Create the neural network itself.

        network = []

        network.append(nn.Linear(4, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 20))
        network.append(nn.Tanh())
        network.append(nn.Linear(20, 4))

        return nn.Sequential(*network)

    def forward(self, inputs):
        #Run a forward pass through the neural network.
        
        inputs = inputs[:, 0:4]

        output = self.network(inputs)

        return output

    def mse_loss(self, data):
        #Calculate data loss.

        if len(data[0]) == 0:
            return torch.tensor([0])

        output = self.forward(data[0])
        data_loss = torch.mean((output - data[1]) ** 2)

        return data_loss

    def mean_squared_error(self, y_true, y_pred):
        return torch.mean((y_true - y_pred) ** 2)

    def save_history(self, elapsed_minutes, phy_loss, data_loss, val, visc):
        #Saves various loss histories.

        self.minutes.append(elapsed_minutes)
        self.phy_history.append(phy_loss)
        self.data_history.append(data_loss)
        self.parameter_history.append(visc)
        self.val_history.append(val)
        
        with torch.no_grad():
            pred = self.forward(self.x_test)
            error = self.mean_squared_error(pred[:, 0:3], self.y_test[:, 0:3])
            self.total_history.append(error)

        if self.epoch in list(range(1, 300002, 1000)):

            with open('results/minutes_' + self.name + '.txt', 'a') as f:
                for item in self.minutes:
                    f.write(f"{item}, ")

            with open('results/phy_history_' + self.name + '.txt', 'a') as f:
                for item in self.phy_history:
                    f.write(f"{item}, ")

            with open('results/data_history_' + self.name + '.txt', 'a') as f:
                for item in self.data_history:
                    f.write(f"{item}, ")

            with open('results/val_history_' + self.name + '.txt', 'a') as f:
                for item in self.val_history:
                    f.write(f"{item}, ")

            with open('results/parameter_history_' + self.name + '.txt', 'a') as f:
                for item in self.parameter_history:
                    f.write(f"{item}, ")

            with open('results/weights_history_' + self.name + '.txt', 'a') as f:
                for item in self.weights_history:
                    f.write(f"{item}, ")
                    
            with open('results/total_history_' + self.name + '.txt', 'a') as f:
                for item in self.total_history:
                    f.write(f"{item}, ")
            
            # Empty lists until next writing
            self.minutes = []
            self.phy_history = []
            self.data_history = []
            self.val_history = []
            self.parameter_history = []
            self.weights_history = []
            self.total_history = []

    def flush_histories(self):

        with open('results/minutes_' + self.name + '.txt', 'a') as f:
                for item in self.minutes:
                    f.write(f"{item}, ")

        with open('results/phy_history_' + self.name + '.txt', 'a') as f:
            for item in self.phy_history:
                f.write(f"{item}, ")

        with open('results/data_history_' + self.name + '.txt', 'a') as f:
            for item in self.data_history:
                f.write(f"{item}, ")

        with open('results/val_history_' + self.name + '.txt', 'a') as f:
            for item in self.val_history:
                f.write(f"{item}, ")

        with open('results/parameter_history_' + self.name + '.txt', 'a') as f:
            for item in self.parameter_history:
                f.write(f"{item}, ")

        with open('results/weights_history_' + self.name + '.txt', 'a') as f:
            for item in self.weights_history:
                f.write(f"{item}, ")
                
        with open('results/total_history_' + self.name + '.txt', 'a') as f:
            for item in self.total_history:
                f.write(f"{item}, ")
        
        # Empty lists until next writing
        self.minutes = []
        self.phy_history = []
        self.data_history = []
        self.val_history = []
        self.parameter_history = []
        self.weights_history = []
        self.total_history = []

    def phy_loss(self, pde):
        """
        Calculate the physics loss.
        Inspired by https://github.com/chen-yingfa/pinn-torch.
        """

        x = pde[:, 0]
        y = pde[:, 1]
        z = pde[:, 2]
        t = pde[:, 3]

        x.requires_grad, y.requires_grad, z.requires_grad, t.requires_grad = True, True, True, True
        pde = torch.stack((x, y, z, t), dim=1)

        output = self.forward(pde)

        viscosity = torch.nn.functional.softplus(self.visc) + 0.00314159265

        u_pred = output[:, 0]
        v_pred = output[:, 1]
        w_pred = output[:, 2]
        p_pred = output[:, 3]

        u_t = gradient(u_pred, t)
        u_x = gradient(u_pred, x)
        u_y = gradient(u_pred, y)
        u_z = gradient(u_pred, z)
        u_xx = gradient(u_x, x)
        u_yy = gradient(u_y, y)
        u_zz = gradient(u_z, z)

        v_t = gradient(v_pred, t)
        v_x = gradient(v_pred, x)
        v_y = gradient(v_pred, y)
        v_z = gradient(v_pred, z)
        v_xx = gradient(v_x, x)
        v_yy = gradient(v_y, y)
        v_zz = gradient(v_z, z)

        w_t = gradient(w_pred, t)
        w_x = gradient(w_pred, x)
        w_y = gradient(w_pred, y)
        w_z = gradient(w_pred, z)
        w_xx = gradient(w_x, x)
        w_yy = gradient(w_y, y)
        w_zz = gradient(w_z, z)

        p_x = gradient(p_pred, x)
        p_y = gradient(p_pred, y)
        p_z = gradient(p_pred, z)

        pde_loss1 = u_x + v_y + w_z
        pde_loss2 = u_t + u_pred*u_x + v_pred*u_y + w_pred*u_z + p_x - viscosity *(u_xx+u_yy+u_zz)
        pde_loss3 = v_t + u_pred*v_x+v_pred*v_y+w_pred*v_z+p_y-viscosity*(v_xx + v_yy + v_zz)
        pde_loss4 = w_t + u_pred*w_x+v_pred*w_y+w_pred*w_z+p_z-viscosity*(w_xx + w_yy + w_zz)

        loss = (
            torch.mean(pde_loss1 ** 2) +
            torch.mean(pde_loss2 ** 2) +
            torch.mean(pde_loss3 ** 2) +
            torch.mean(pde_loss4 ** 2)
        )

        return loss
    
    def save_if_best(self, val_loss, phy_loss):
        """
        Saves the best model so far, based on validation step.
        Loading is disabled by default in train_model().
        """
        
        if (self.later_val_loss is None or self.later_val_loss > val_loss) and self.epoch > 10000:
            self.later_val_loss = val_loss
            self.best_weight = self.weight
            torch.save(self.network.state_dict(), "results/best_later_val" + self.name + ".hdf5")
            with open("results/val_saved_epoch_" + self.name + "_" + self.id + ".txt", "w") as f:
                f.write(str(self.epoch))
            
        if (self.later_phy_loss is None or self.later_phy_loss > phy_loss) and self.epoch > 10000:
            self.later_phy_loss = phy_loss
            torch.save(self.network.state_dict(), "results/best_later_phy" + self.name + ".hdf5")
            with open("results/phy_saved_epoch_" + self.name + "_" + self.id + ".txt", "w") as f:
                f.write(str(self.epoch))

    def loss_fn(self, cc, val, pde, lbfgs=False):
        """Calculates the full loss function."""

        cc_loss = self.mse_loss(cc)
        phy_loss = self.phy_loss(pde)
        bc_loss = self.mse_loss(self.bc)
        ic_loss = self.mse_loss(self.ic)

        data_loss = cc_loss + bc_loss + ic_loss

        total_loss = data_loss * self.weight + phy_loss
        
        with torch.no_grad():
            val_loss = self.mse_loss(val).item()

        elapsed_time = time.time() - self.start_time
        elapsed_minutes = elapsed_time / 60

        if lbfgs:
            self.cl_call += 1
            print("Epoch: ", self.epoch, " Closure call: ", self.cl_call, " Minutes: ", elapsed_minutes, " Phy_loss: ", phy_loss.item(), " Data_loss: ", data_loss.item(), " Parameter: ", torch.nn.functional.softplus(self.visc).item() + 0.00314159265)
        else:
            print("Epoch: ", self.epoch, " Minutes: ", elapsed_minutes, " Phy_loss: ", phy_loss.item(), " Data_loss: ", data_loss.item(), " Parameter: ", torch.nn.functional.softplus(self.visc).item() + 0.00314159265)
        
        self.save_history(
            elapsed_minutes, 
            phy_loss.item(), 
            data_loss.item(), 
            val_loss, 
            torch.nn.functional.softplus(self.visc).item() + 0.00314159265
        )
        
        self.save_if_best(val_loss, phy_loss)
            
        return total_loss

    def closure(self):
        """Helper function necessary for L-BFGS."""

        self.lbfgs_optimizer.zero_grad()
        loss = self.loss_fn(self.cc, self.ev, self.pde, lbfgs=True)
        loss.backward()
        return loss

    def train_model(self, cc, val, pde, iterations, tests, icbc):
        """Trains the model with both optimizers."""
        
        self.x_test = tests[0]
        self.y_test = tests[1]
        self.ic = icbc[0]
        self.bc = icbc[1]

        # Training with ADAM
        for iter in range(iterations):
            self.epoch += 1
            loss = self.loss_fn(cc, val, pde)
            self.adam_optimizer.zero_grad()
            loss.backward()
            self.adam_optimizer.step()

            """Gradient pathologies adaptive weight from https://arxiv.org/abs/2001.04536."""
            if iter % 10 == 0:
                # Get max gradient of physics loss
                
                phy_loss = self.phy_loss(pde)
                self.adam_optimizer.zero_grad()
                phy_loss.backward()
                
                layer_max_grads = []

                for layer in self.network:
                
                    if isinstance(layer, nn.Linear):
                
                        if layer.weight.grad is not None:
                
                            layer_max_grads.append(
                                layer.weight.grad.detach()
                                .abs()
                                .max()
                            )
                
                max_grad = torch.stack(
                    layer_max_grads 
                ).max().item()
                
                cc_loss = self.mse_loss(cc)
                bc_loss = self.mse_loss(self.bc)
                ic_loss = self.mse_loss(self.ic)
                data_loss = cc_loss + bc_loss + ic_loss
                data_loss = self.weight * data_loss
                self.adam_optimizer.zero_grad()
                data_loss.backward()

                layer_mean_grads = []

                for layer in self.network:
                
                    if isinstance(layer, nn.Linear):
                
                        if layer.weight.grad is not None:
                
                            layer_mean_grads.append(
                                layer.weight.grad.detach()
                                .abs()
                                .mean()
                            )
                
                mean_grad = torch.stack(
                    layer_mean_grads
                ).mean().item()
                
                raw_ratio = max_grad / mean_grad
                
                self.weights_history.append(self.weight)
                self.weight = (
                    0.9 * self.weight
                    + 0.1 * raw_ratio
                )
                
                print("New weight:", self.weight)
        
        self.network.load_state_dict(torch.load("results/best_later_val" + self.name + ".hdf5"))
        self.weight = self.best_weight

        # Train with L-BFGS
        self.cc = cc
        self.ev = val
        self.pde = pde

        for _ in range(0, 1):
            self.cl_call = 0
            self.lbfgs_optimizer.step(self.closure)

        self.flush_histories()

        torch.save(self.network.state_dict(), "results/longest_running_model" + self.name + ".hdf5")
        self.network.load_state_dict(torch.load("results/best_later_val" + self.name + ".hdf5"))
