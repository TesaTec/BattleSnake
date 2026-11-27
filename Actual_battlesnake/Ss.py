import inspect
import dqn_training
from dqn_training import SoloEnv, prepare_observation

print("file:", dqn_training.__file__)
env = SoloEnv()
obs, _ = env.reset(seed=0)
print("obs shape:", obs.shape)
print("obs:", obs.round(2))
print(inspect.getsource(prepare_observation))