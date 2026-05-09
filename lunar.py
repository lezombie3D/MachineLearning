import gymnasium as gym
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import deque
import random
import matplotlib.pyplot as plt

# moviepy : import compatible v1 et v2
try:
    from moviepy import ImageSequenceClip
except ImportError:
    from moviepy.editor import ImageSequenceClip

# === Hyperparamètres ===
GAMMA = 0.99
LR = 1e-3
BATCH_SIZE = 64
BUFFER_SIZE = 50_000
MIN_BUFFER = 1000
TARGET_UPDATE = 500
EPS_START, EPS_END, EPS_DECAY = 1.0, 0.05, 0.995
EPISODES = 500

# === Environnement ===
env = gym.make("CartPole-v1")
n_obs = env.observation_space.shape[0]
n_actions = env.action_space.n

# === Réseau ===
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


# ====================================================================
# === FONCTION DE VISUALISATION DU RÉSEAU ===
# ====================================================================
def draw_network(layer_sizes, weights=None, max_display=8, title=None, save_path=None):
    fig, ax = plt.subplots(figsize=(12, 7))
    display_sizes = [min(s, max_display) for s in layer_sizes]
    truncated = [s > max_display for s in layer_sizes]
    n_layers = len(layer_sizes)
    h_spacing, v_spacing, radius = 2.0, 0.5, 0.15

    positions = []
    for i, n in enumerate(display_sizes):
        x = i * h_spacing
        ys = np.linspace(-(n - 1) / 2, (n - 1) / 2, n) * v_spacing
        positions.append([(x, y) for y in ys])

    # Connexions
    for i in range(n_layers - 1):
        w_disp = None
        if weights is not None and i < len(weights):
            w = weights[i]
            if hasattr(w, 'detach'):
                w = w.detach().cpu().numpy()
            w_disp = w[:display_sizes[i + 1], :display_sizes[i]]
            w_max = np.abs(w_disp).max() + 1e-8

        for src_idx, src_pos in enumerate(positions[i]):
            for dst_idx, dst_pos in enumerate(positions[i + 1]):
                if w_disp is not None:
                    weight = w_disp[dst_idx, src_idx]
                    color = '#27ae60' if weight > 0 else '#c0392b'
                    alpha = min(1.0, abs(weight) / w_max)
                    lw = 0.3 + 2.5 * (abs(weight) / w_max)
                else:
                    color, alpha, lw = 'gray', 0.3, 0.5
                ax.plot([src_pos[0], dst_pos[0]], [src_pos[1], dst_pos[1]],
                        color=color, alpha=alpha, linewidth=lw)

    # Neurones
    layer_colors = ['#3498db', '#1abc9c', '#16a085', '#9b59b6', '#e74c3c']
    for i, layer_pos in enumerate(positions):
        color = layer_colors[min(i, len(layer_colors) - 1)]
        for x, y in layer_pos:
            ax.add_patch(plt.Circle((x, y), radius, color=color, zorder=10,
                                    ec='white', linewidth=2))
        if truncated[i]:
            y_min = min(p[1] for p in layer_pos) - 0.4
            ax.text(i * h_spacing, y_min, "...", ha='center', fontsize=22, fontweight='bold')
        label = (f"Input ({layer_sizes[i]})" if i == 0 else
                 f"Output ({layer_sizes[i]})" if i == n_layers - 1 else
                 f"Hidden {i} ({layer_sizes[i]})")
        y_max = max(p[1] for p in layer_pos) + 0.5
        ax.text(i * h_spacing, y_max, label, ha='center', fontsize=11, fontweight='bold')

    ax.set_aspect('equal')
    ax.axis('off')
    if title:
        ax.set_title(title, fontsize=14, pad=20)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=120, bbox_inches='tight')
        print(f"  → sauvegardé : {save_path}")
    plt.show()


def get_weights(model):
    return [m.weight for m in model.modules() if isinstance(m, nn.Linear)]


# ====================================================================
# === VISU DU RÉSEAU AVANT ENTRAÎNEMENT ===
# ====================================================================
print("Réseau AVANT entraînement (poids random) :")
draw_network([4, 128, 128, 2], weights=get_weights(online),
             title="DQN CartPole — AVANT (random)",
             save_path="network_before.png")


# ====================================================================
# === ENTRAÎNEMENT ===
# ====================================================================
print("\n=== Entraînement ===\n")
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
    if episode % 10 == 0:
        print(f"  Ep {episode:4d} | reward {total_reward:5.0f} | eps {epsilon:.3f}")

env.close()


# ====================================================================
# === VISU DU RÉSEAU APRÈS ENTRAÎNEMENT ===
# ====================================================================
print("\nRéseau APRÈS entraînement :")
draw_network([4, 128, 128, 2], weights=get_weights(online),
             title="DQN CartPole — APRÈS entraînement",
             save_path="network_after.png")


# ====================================================================
# === GÉNÉRATION DU GIF (l'agent joue 1 partie) ===
# ====================================================================
print("\nGénération du GIF...")
eval_env = gym.make("CartPole-v1", render_mode="rgb_array")
state, _ = eval_env.reset()
frames = []
done = False
total_reward = 0

while not done:
    frames.append(eval_env.render())  # capture la frame en cours
    with torch.no_grad():
        q = online(torch.tensor(state, dtype=torch.float32))
        action = int(q.argmax())
    state, reward, terminated, truncated, _ = eval_env.step(action)
    done = terminated or truncated
    total_reward += reward

eval_env.close()
print(f"  Épisode d'éval : {total_reward:.0f} frames")

clip = ImageSequenceClip(frames, fps=30)
clip.write_gif("cartpole_trained.gif", fps=30)
print("  → sauvegardé : cartpole_trained.gif")