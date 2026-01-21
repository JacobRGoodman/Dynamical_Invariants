# Dynamical_Invariants
This code generates simulation data for a dynamical system (e.g. spherical pendulum), and then trains a neural network to learn conserved quantities from the data. Geometry of the underlying phase space or dynamics is not assumed by the network.

- spherical_pendulum_data_collection.py is responsible for generating the training data that is later used to train the network. Executing the code will generate a .npz file containing the data.
- network.py constructs and trains a neural network to learn a dynamical invariant from data using pytorch, and then saves the best model as invariant_model.pt
- Testing_network.py imports the learned model, and uses generates plots from simulation data of the spherical pendulum to observe the behavior of the network along integral curves. A scatter plot of energy (the Hamiltonian of the spherical pendulum) vs the network output is produced to test correlation between the network and the (exact) energy of the system. Another second scatter plot is produced comparing the mean value of the network along integral curves to the Hamiltonian. Code parameters can be changes via arguments in terminal. For example, executing
python Testing_network.py --seed 7 --savgol
will generate plots using the seed value 7 (used in a pseudo-random number generator that generates initial conditions) and applied a Savgol filter to the network to remove high frequency noise.

General dependencies can be found in the requirements.txt file, used for making virtual environments to run the code within. 

