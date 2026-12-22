"""Load a trained PPO model from results/ as a function game -> action."""
import io
import zipfile


def load_policy(run, seed, width, observe=None):
    """Rebuild the network and load its weights (PPO.load fails on these files in this setup).
    observe is the input function, by default the normal prepare_observation."""
    import torch
    from stable_baselines3 import PPO
    from training.ppo_training import SoloEnv, prepare_observation
    from simulation_tools.multi_tools import board_of
    observe = observe or prepare_observation
    torch.set_num_threads(1)
    model = PPO("MlpPolicy", SoloEnv(), policy_kwargs=dict(net_arch=[width] * 2), device="cpu")
    with zipfile.ZipFile(f"results/run{run}_seed{seed}_steps2048000/ppo.zip") as z:
        weights = torch.load(io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True)
    model.policy.load_state_dict(weights)
    return lambda game: int(model.predict(observe(board_of(game, 0)), deterministic=True)[0])
