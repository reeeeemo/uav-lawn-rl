from stable_baselines3.ppo import PPO
from stable_baselines3.common.callbacks import BaseCallback
import numpy as np
import argparse
from pathlib import Path
import torch
import uuid

from environment.env import DroneEnv
from environment.env import OBSTACLES

from utils.normalize import SelectiveVecNormalize

TOTAL_TIMESTEPS = int(4e7)



class ConfLogger(BaseCallback):
    def __init__(self):
        super().__init__()
        self.vals = {}
    
    def _on_step(self):
        for k, (info, done) in enumerate(zip(self.locals["infos"], self.locals["dones"])):
            if done:
                self.vals.setdefault(info["termination_reason"], []).append(info["terminal_conf_mean"])
        return True
    
    def _on_rollout_end(self):
        for r in ("tree_crash", "ground_crash", "lost", "complete", "TimeLimit.truncated"):
            self.vals.setdefault(r, [])

        total = sum(len(v) for v in self.vals.values())
        for reason, v in self.vals.items():
            self.logger.record(f"term/{reason}_frac", len(v) / total)
            self.logger.record(f"term/{reason}_conf", np.mean(v))
        self.vals.clear()
        
        venv = self.training_env.venv
        venv.curriculum_callback()
        self.logger.record("curriculum/obj_cap", venv._grid.obj_cap)

def get_args():
    parser = argparse.ArgumentParser()

    parser.add_argument('--seed', type=int, default=0,
                        help="random seed")
    parser.add_argument('--save_dir', type=str, default="./saved",
                        help="directory to save models to")
    parser.add_argument('--envs', type=int, default=100,
                        help="num of environments to run vectorized")
    parser.add_argument('--w', type=str, required=False, default=None,
                        help="PPO weights")
    parser.add_argument('--wn', type=str, required=False, default=None,
                        help="VecNormalize weights")

    return parser.parse_args()

def main():
    args = get_args()

    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    dir_path = Path(__file__).resolve().parent / args.save_dir / str(uuid.uuid4())
    dir_path.mkdir(parents=True, exist_ok=True)

    _env = DroneEnv(
        init_polygon=np.array([[0,0],[58,8],[52,42],[6,34]], dtype=np.float32), 
        num_envs=args.envs,
        init_objs=15,
        max_objs_target=125
    )
    if args.wn:
        env = SelectiveVecNormalize.load(args.wn, _env)
    else:
        env = SelectiveVecNormalize(_env, exclude_indices=range(OBSTACLES.start, OBSTACLES.stop))
    
    if args.w is not None:
        model = PPO.load(args.w, env=env)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
    else:
        model = PPO(
            tensorboard_log=str(dir_path),
            policy="MlpPolicy",
            policy_kwargs=dict(activation_fn=torch.nn.ReLU,
                            net_arch=dict(pi=[256,256], vf=[256,256])),
            env=env,
            gae_lambda=0.95,
            gamma=0.999,
            n_steps=2048,
            ent_coef=0.003,
            learning_rate=1e-4,
            vf_coef=0.5,
            max_grad_norm=0.5,
            batch_size=512,
            n_epochs=10,
            clip_range=0.2,
            verbose=1,
            device="cpu",
            seed=args.seed     
        )
    model.learn(total_timesteps=TOTAL_TIMESTEPS, progress_bar=False, callback=ConfLogger(), reset_num_timesteps=args.w is None)
    model.save(str(dir_path))
    env.save(str(dir_path / "vec_normalize.pkl"))

if __name__ == "__main__":
    main()