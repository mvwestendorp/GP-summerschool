import trieste
import gpflow
from trieste.data import Dataset
from trieste.models.gpflow import  build_gpr, GaussianProcessRegression
from trieste.acquisition import ExpectedImprovement
from trieste.acquisition.function import expected_improvement
from trieste.objectives.utils import mk_observer

# Define the objective function
# Define 2D function
def my_function_2d(x):
    return (x[:,0]*x[:,1]**2-x[:,1])[:,None]
dim_in = 2
objective = my_function_2d

# Define the search space
search_space = trieste.space.Box([0, 0], [1, 1])

# Generate initial data
n = 20
X = search_space.sample(n)
observer = mk_observer(objective)
dataset = observer(X)

# print("dataset: ", dataset)
#print("dataset.query_points: ", dataset.query_points)
#print("dataset.observations: ", dataset.observations)

# 1. Build a GP model
# TODO: Use build_gpr to create a GP model
tag = "OBJECTIVE" # Get the tag from the dataset dictionary
gpflow_model = build_gpr(dataset, kernel=gpflow.kernels.SquaredExponential()) # Access the Dataset object using the tag
model = GaussianProcessRegression(gpflow_model) # Initialize the model with the GPFlow model

# 2. Define the acquisition rule
# TODO: Use ExpectedImprovement
acq = ExpectedImprovement() # Initialize without arguments


# 3. Run the optimization loop
# TODO: Use trieste.bayesian_optimizer.BayesianOptimizer
#       Run for 10 steps
# results = ???
bo = trieste.bayesian_optimizer.BayesianOptimizer(observer, search_space)
results = bo.optimize(10, dataset, model)