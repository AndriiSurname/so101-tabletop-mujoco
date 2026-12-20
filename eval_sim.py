import argparse
import imageio
import torch

import env
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-id", type=str, default="/home/korni_unix/robo_arm_50k_prev")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--max-steps", type=int, default=400)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Loading {args.repo_id} on {device}...", flush=True)

    policy = ACTPolicy.from_pretrained(args.repo_id).to(device)
    policy.config.n_action_steps = 10
    policy.eval()

    preprocess, postprocess = make_pre_post_processors(
        policy.config,
        pretrained_path=args.repo_id,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )

    sim_env = env.SO101Env(**env.DEFAULTS)
    successes = 0

    for ep in range(args.episodes):
        obs, _ = sim_env.reset(seed=1000 + ep)
        policy.reset()
        frames = []

        for step in range(args.max_steps):
            wrist = obs["pixels"]["wrist"]
            frames.append(wrist)

            state_t = torch.from_numpy(obs["agent_pos"]).float().unsqueeze(0)
            img_t = torch.from_numpy(wrist).permute(2, 0, 1).float().div(255.0).unsqueeze(0)
            batch = {
                "observation.state": state_t,
                "observation.images.wrist": img_t,
            }
            batch = preprocess(batch)

            with torch.inference_mode():
                action = policy.select_action(batch)

            action = postprocess(action).squeeze(0).cpu().numpy()
            obs, reward, done, truncated, info = sim_env.step(action)

            if done:
                frames.append(obs["pixels"]["wrist"])
                break

        sorted_n = info.get("sorted_cubes", 0)
        if sorted_n == len(env.SORT_PAIRS):
            successes += 1
        print(f"Episode {ep + 1}/{args.episodes}: sorted {sorted_n}/{len(env.SORT_PAIRS)} cubes in {step + 1} steps", flush=True)

        if ep == 0:
            imageio.mimsave("eval_ep0.mp4", frames, fps=30)
            print("Saved rollout video to eval_ep0.mp4", flush=True)

    sim_env.close()
    print(f"Success rate: {successes}/{args.episodes} ({100 * successes / args.episodes:.0f}%)")


if __name__ == "__main__":
    main()
