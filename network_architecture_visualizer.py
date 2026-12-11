from stable_baselines3 import DQN
from torchinfo import summary
MODEL = DQN.load("results/dqn_seed2_steps1000000/dqn.zip")
print(MODEL.policy)
summary(MODEL.policy.q_net, input_size=(1, 18))