import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random


GAMMA = 0.99
LR = 5e-4
BATCH_SIZE = 128
BUFFER_SIZE = 100_000
MIN_BUFFER = 5_000
TARGET_UPDATE = 1_000
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 0.995
EPISODES = 1500



env = gym.make("LunarLander-v3")
n_obs = env.observation_space.shape[0]
n_actions = env.action_space.n
print(f"n_obs = {n_obs}, n_actions = {n_actions}")


class QNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_obs, 128), nn.ReLU(),
            nn.Linear(128, 128),   nn.ReLU(),
            nn.Linear(128, n_actions),
        )
    def forward(self, x):
        return self.net(x)


online = QNet()
target = QNet()
target.load_state_dict(online.state_dict())
optimizer = torch.optim.Adam(online.parameters(), lr=LR)
buffer = deque(maxlen=BUFFER_SIZE)
epsilon = EPS_START
step_count = 0


for episode in range(EPISODES):
    state, _ = env.reset()
    done = False
    total_reward = 0

    while not done:
        if random.random() < epsilon:
            action = env.action_space.sample()
        else:
            with torch.no_grad():
                q = online(torch.tensor(state, dtype=torch.float32))
                action = int(q.argmax())

        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated

        buffer.append((state, action, reward, next_state, done))
        state = next_state
        total_reward += reward
        step_count += 1

        if len(buffer) >= MIN_BUFFER:
            batch = random.sample(buffer, BATCH_SIZE)
            s, a, r, s2, d = zip(*batch)
            s  = torch.tensor(np.array(s),  dtype=torch.float32)
            a  = torch.tensor(a,  dtype=torch.long)
            r  = torch.tensor(r,  dtype=torch.float32)
            s2 = torch.tensor(np.array(s2), dtype=torch.float32)
            d  = torch.tensor(d,  dtype=torch.float32)

            q_pred = online(s).gather(1, a.unsqueeze(1)).squeeze(1)

            with torch.no_grad():
                q_next = target(s2).max(1)[0]
                q_target = r + GAMMA * q_next * (1 - d)

            loss = F.mse_loss(q_pred, q_target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        if step_count % TARGET_UPDATE == 0:
            target.load_state_dict(online.state_dict())

    epsilon = max(EPS_END, epsilon * EPS_DECAY)
    if episode % 20 == 0:
        print(f"Ep {episode:4d} | reward {total_reward:8.1f} | eps {epsilon:.3f}")

env.close()
torch.save(online.state_dict(), "dqn_lunarlander.pth")
print("Modèle sauvegardé : dqn_lunarlander.pth")



print("\nGénération du GIF...")

try:
    from moviepy import ImageSequenceClip
except ImportError:
    from moviepy.editor import ImageSequenceClip

eval_env = gym.make("LunarLander-v3", render_mode="rgb_array")
state, _ = eval_env.reset()
frames = []
done = False
total_reward = 0

while not done:
    frames.append(eval_env.render())
    with torch.no_grad():
        q = online(torch.tensor(state, dtype=torch.float32))
        action = int(q.argmax())
    state, reward, terminated, truncated, _ = eval_env.step(action)
    done = terminated or truncated
    total_reward += reward

eval_env.close()
print(f"  Reward d'éval : {total_reward:.1f}")

clip = ImageSequenceClip(frames, fps=30)
clip.write_gif("lunarlander_trained.gif", fps=30)
print("  → lunarlander_trained.gif")