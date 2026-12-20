import os
import json
import time
import copy 
import random
import math
import torch
import stable_retro as retro
import matplotlib.pyplot as plt

from collections import deque
from tqdm import tqdm
from gymnasium.wrappers import MaxAndSkipObservation, FrameStackObservation
from mario.render import FrameViewer

GAME = "SuperMarioBros-Nes-v0"
# States used by stable-retro (retro.data.list_states("SuperMarioBros-Nes-v0")): 
# [
#   'Level1-1', 'Level1-1-99lives', 'Level1-4', 
#   'Level2-1', 'Level2-1-clouds', 'Level2-1-clouds-easy', 
#   'Level3-1', 'Level4-1', 'Level5-1', 'Level6-1', 'Level7-1', 'Level8-1'
# ]
LEVEL = "Level1-1"

# Button order used by stable-retro (env.unwrapped.buttons):
# ['B', None, 'SELECT', 'START', 'UP', 'DOWN', 'LEFT', 'RIGHT', 'A']
# Actions copied from COMPLEX_MOVEMENT in gym-super-mario-bros
# https://github.com/Kautenja/gym-super-mario-bros
# ACTIONS = {
#     "NONE":                 [0, 0, 0, 0, 0, 0, 0, 0, 0],
#     "RIGHT":                [0, 0, 0, 0, 0, 0, 0, 1, 0],
#     "RIGHT_JUMP":           [0, 0, 0, 0, 0, 0, 0, 1, 1],
#     "RIGHT_SPRINT":         [1, 0, 0, 0, 0, 0, 0, 1, 0],
#     "RIGHT_JUMP_SPRINT":    [1, 0, 0, 0, 0, 0, 0, 1, 1],
#     "JUMP":                 [0, 0, 0, 0, 0, 0, 0, 0, 1],
#     "LEFT":                 [0, 0, 0, 0, 0, 0, 1, 0, 0],
#     "LEFT_JUMP":            [0, 0, 0, 0, 0, 0, 1, 0, 1],
#     "LEFT_SPRINT":          [1, 0, 0, 0, 0, 0, 1, 0, 0],
#     "LEFT_JUMP_SPRINT":     [1, 0, 0, 0, 0, 0, 1, 0, 1],
#     "DOWN":                 [0, 0, 0, 0, 0, 1, 0, 0, 0],
#     "UP":                   [0, 0, 0, 0, 1, 0, 0, 0, 0],
# }
ACTIONS = {
    "NONE":                 [0, 0, 0, 0, 0, 0, 0, 0, 0],
    "RIGHT":                [0, 0, 0, 0, 0, 0, 0, 1, 0],
    "RIGHT_JUMP":           [0, 0, 0, 0, 0, 0, 0, 1, 1],
    "RIGHT_SPRINT":         [1, 0, 0, 0, 0, 0, 0, 1, 0],
    "RIGHT_JUMP_SPRINT":    [1, 0, 0, 0, 0, 0, 0, 1, 1],
}
ACTION_BUTTONS = list(ACTIONS.values())
ACTION_NAMES = list(ACTIONS.keys())

STEPS = 1000000
WARMUP = 10000 
TARGET_SYNC_STEPS = 10000
EVAL_STEPS = 50000
EVAL_EPISODES = 10 
BATCH_SIZE = 32
BUFFER_SIZE = 200000

LEARNING_RATE = 0.0001
ADAM_BETA1 = 0.9 
ADAM_BETA2 = 0.999 
ADAM_EPSILON = 1e-8

GAMMA = 0.99 
EPSILON_START = 1.0 
EPSILON_END = 0.05 
EPSILON_DECAY_STEPS = 100000

REWARD_DEATH = -5 
REWARD_COMPLETE = 50
REWARD_STEP = -0.01

PLOT_WINDOW = 100

class Grid: 

    ROWS = 13
    COLS = 16

    def __init__(self): 
        self.ram = None 

    def build(self, ram): 
        self.ram = ram  

        grid = self.get_blocks()

        # Add enemies to the grid
        enemies = self.get_enemies()
        for enemy in enemies: 
            row, col = self.to_cell(enemy[0], enemy[1])
            if 0 <= row < Grid.ROWS and 0 <= col < Grid.COLS: 
                grid[row, col] = -1 

        # Add mario to the grid 
        mario = self.get_mario()
        row, col = self.to_cell(mario[0], mario[1]) 
        if 0 <= row < Grid.ROWS and 0 <= col < Grid.COLS: 
            grid[row, col] = 2

        return grid 
    
    def read(self, address): 
        return int(self.ram[address])

    def to_cell(self, level_x, level_y):
        # Pixel value of the camera's left edfge
        camera_left_x = self.read(0x71A) * 256 + self.read(0x71C)
        
        row = (level_y // 16) - 1 
        col = (level_x // 16) - (camera_left_x // 16)
        
        return row, col
    
    def get_blocks(self):
        blocks = torch.zeros((Grid.ROWS, Grid.COLS))

        # Pixel value of the camera's left edge
        camera_left_x = self.read(0x71A) * 256 + self.read(0x71C)

        for i in range(Grid.ROWS):
            for j in range(Grid.COLS):
                # Column in the level (0 - n)
                level_col = camera_left_x // 16 + j
                # Column number in RAM (0 - 31)
                buffer_col = level_col % 32

                # Page number (0 - 1) and offset (0 - 15) of the column 
                page = buffer_col // 16
                offset = buffer_col % 16

                # Address of the specific tile
                address = 0x500 + (page * 208) + ((i * 16) + offset)
                
                if self.read(address) != 0:
                    blocks[i, j] = 1

        return blocks

    def get_enemies(self): 
        enemies = []
        for i in range(5): 
            if self.read(0xF + i) == 1: 
                # Pixel value of the camera's left edge
                camera_left_x = self.read(0x71A) * 256 + self.read(0x71C)

                # Pixel value of enemy's x and y position relative to the game
                level_x = self.read(0x6E + i) * 256 + self.read(0x87 + i) 
                level_y = self.read(0xCF + i) 

                # Pixel value of enemy's x position relative to the camera
                screen_x = level_x - camera_left_x

                enemies.append((level_x, level_y, screen_x))

        return enemies 

    def get_mario(self): 
        # Pixel value of mario's x and y position relative to the game
        level_x = self.read(0x6D) * 256 + self.read(0x86)
        level_y = self.read(0xCE)

        # Pixel value of mario's x position relative to the camera
        screen_x = self.read(0x3AD)

        return (level_x, level_y, screen_x)

class FrameStack: 

    STACK_SIZE = 4 

    def __init__(self): 
        self.frames = deque(maxlen=FrameStack.STACK_SIZE)

    def push(self, frame): 
        self.frames.append(frame)

        while len(self.frames) < FrameStack.STACK_SIZE: 
            self.frames.append(frame)

    def reset(self): 
        self.frames.clear()

    def build(self): 
        return torch.stack(list(self.frames)) 

class Network: 

    INPUT_SIZE = (FrameStack.STACK_SIZE * Grid.ROWS * Grid.COLS) + len(ACTION_BUTTONS[0])
    OUTPUT_SIZE = len(ACTIONS)

    def __init__(self): 
        self.params = {
            "w1": torch.randn(Network.INPUT_SIZE, 256) * math.sqrt(2 / Network.INPUT_SIZE), "b1": torch.zeros(256), 
            "w2": torch.randn(256, 128) * math.sqrt(2 / 256), "b2": torch.zeros(128), 
            "w3": torch.randn(128, Network.OUTPUT_SIZE) * math.sqrt(2 / 128), "b3": torch.zeros(Network.OUTPUT_SIZE), 
        }
        self.grads = { 
            "dw1": torch.zeros(Network.INPUT_SIZE, 256), "db1": torch.zeros(256), 
            "dw2": torch.zeros(256, 128), "db2": torch.zeros(128), 
            "dw3": torch.zeros(128, Network.OUTPUT_SIZE), "db3": torch.zeros(Network.OUTPUT_SIZE), 
        }
        self.cache = {}

        self.m = { 
            "mw1": torch.zeros(Network.INPUT_SIZE, 256), "mb1": torch.zeros(256), 
            "mw2": torch.zeros(256, 128), "mb2": torch.zeros(128), 
            "mw3": torch.zeros(128, Network.OUTPUT_SIZE), "mb3": torch.zeros(Network.OUTPUT_SIZE), 
        }
        self.v = { 
            "vw1": torch.zeros(Network.INPUT_SIZE, 256), "vb1": torch.zeros(256), 
            "vw2": torch.zeros(256, 128), "vb2": torch.zeros(128), 
            "vw3": torch.zeros(128, Network.OUTPUT_SIZE), "vb3": torch.zeros(Network.OUTPUT_SIZE), 
        }
        self.t = 0 

    def forward(self, x):
        x = x.flatten(start_dim=1)                          # (batch_size, 841)
        z1 = x @ self.params["w1"] + self.params["b1"]      # (batch_size, 256)
        a1 = torch.relu(z1)                                 # (batch_size, 256)
        z2 = a1 @ self.params["w2"] + self.params["b2"]     # (batch_size, 128)
        a2 = torch.relu(z2)                                 # (batch_size, 128)
        z3 = a2 @ self.params["w3"] + self.params["b3"]     # (batch_size, action_size)
        
        self.cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3}
        return z3 

    def backward(self, y): 
        batch_size = self.cache["z3"].shape[0]
        residual = torch.clamp(self.cache["z3"] - y, -1, 1) 
        dz3 = (2 / batch_size) * (residual)                 # (batch_size, action_size)
        self.grads["dw3"] = self.cache["a2"].T @ dz3        # (128, action_size)
        self.grads["db3"] = torch.sum(dz3, dim=0)           # (action_size,)

        da2 = dz3 @ self.params["w3"].T                     # (batch_size, 128)
        dz2 = da2 * (self.cache["z2"] > 0).float()          # (batch_size, 128)
        self.grads["dw2"] = self.cache["a1"].T @ dz2        # (256, 128)
        self.grads["db2"] = torch.sum(dz2, dim=0)           # (128,)

        da1 = dz2 @ self.params["w2"].T                     # (batch_size, 256)
        dz1 = da1 * (self.cache["z1"] > 0).float()          # (batch_size, 256)
        self.grads["dw1"] = self.cache["x"].T @ dz1         # (841, 256)
        self.grads["db1"] = torch.sum(dz1, dim=0)           # (256,)

    def update(self, lr):        
        self.t += 1 

        for name in self.params.keys(): 
            grad = self.grads[f"d{name}"]
            self.m[f"m{name}"] = (ADAM_BETA1 * self.m[f"m{name}"]) + ((1 - ADAM_BETA1) * grad)
            self.v[f"v{name}"] = (ADAM_BETA2 * self.v[f"v{name}"]) + ((1 - ADAM_BETA2) * (grad ** 2))
            m_hat = self.m[f"m{name}"] / (1 - (ADAM_BETA1 ** self.t))
            v_hat = self.v[f"v{name}"] / (1 - (ADAM_BETA2 ** self.t))

            self.params[name] -= lr * (m_hat / (torch.sqrt(v_hat) + ADAM_EPSILON)) 
            
    def save(self, path):
        torch.save(self.params, path)

    def load(self, path): 
        self.params = torch.load(path)

def evaluate_model(env, model):
    grid = Grid() 
    total_distance = 0 

    for _ in range(EVAL_EPISODES): 
        env.reset() 
        ram = env.unwrapped.get_ram()
        frames = FrameStack() 
        frames.push(grid.build(ram)) 
        previous_action = ACTION_BUTTONS[0]

        counter = 0 
        max_distance = 0 
        is_end = False

        while not is_end:
            state = build_state(frames, previous_action)
            
            if random.random() < EPSILON_END: 
                action_index = random.randrange(len(ACTION_BUTTONS))
            else:
                q_values = model.forward(state.unsqueeze(0))
                action_index = torch.argmax(q_values).item()
            
            action = ACTION_BUTTONS[action_index]

            observation, reward, terminated, truncated, info = env.step(action)
            ram = env.unwrapped.get_ram()
            frames.push(grid.build(ram))
            previous_action = action

            distance = info["xscrollHi"] * 256 + info["xscrollLo"] 
            counter = 0 if distance > max_distance else counter + 1 

            is_stalled = counter > 300 
            is_dead = int(ram[0x000E]) == 0x0B or int(ram[0x000E]) == 0x06
            is_complete = int(ram[0x001D]) == 3 
            is_end = terminated or truncated or is_dead or is_complete or is_stalled

            max_distance = max(max_distance, distance)

        total_distance += max_distance

    return total_distance / EVAL_EPISODES 

def calculate_reward(distance, max_distance, is_dead, is_complete): 
    return (
        (max(0, distance - max_distance) / 10) + 
        (REWARD_DEATH if is_dead else 0) + 
        (REWARD_COMPLETE if is_complete else 0) + 
        REWARD_STEP
    )

def build_state(frames, previous_action): 
    return torch.cat([ 
        frames.build().flatten(),                           # (832,)      
        torch.tensor(previous_action, dtype=torch.float32)  # (9,)
    ])
 
def train(): 
    # Initialise training folder 
    run_dir = f"runs/{time.strftime('%Y-%m-%d_%H-%M-%S')}"
    os.makedirs(run_dir)

    # Save configurations
    config = {
        "steps": STEPS,
        "warmup": WARMUP,
        "target_sync_steps": TARGET_SYNC_STEPS, 
        "eval_steps": EVAL_STEPS, 
        "eval_episodes": EVAL_EPISODES, 
        "batch_size": BATCH_SIZE,
        "buffer_size": BUFFER_SIZE, 
        "learning_rate": LEARNING_RATE, 
        "adam_beta1": 0.9,
        "adam_beta2": 0.999,
        "adam_epsilon": 1e-8,
        "gamma": GAMMA, 
        "epsilon_start": EPSILON_START, 
        "epsilon_end": EPSILON_END, 
        "epsilon_decay_steps": EPSILON_DECAY_STEPS, 
        "reward_death": REWARD_DEATH, 
        "reward_complete": REWARD_COMPLETE, 
        "reward_step": REWARD_STEP, 
    }
    with open(f"{run_dir}/config.json", "w") as f:
        json.dump(config, f)  

    # Initialise environment
    env = retro.make(game=GAME, state=LEVEL, render_mode="rgb_array")
    env = MaxAndSkipObservation(env, skip=4)
    env.reset()

    ram = env.unwrapped.get_ram()
    grid = Grid() 
    frames = FrameStack() 
    frames.push(grid.build(ram))
    previous_action = ACTION_BUTTONS[0]

    # Initialise networks 
    online_network = Network() 
    target_network = copy.deepcopy(online_network) 
    buffer = deque(maxlen=BUFFER_SIZE)
    epsilon = EPSILON_START 
    epsilon_decay = (EPSILON_START - EPSILON_END) / EPSILON_DECAY_STEPS
    
    history = {"step": [], "reward": []}
    counter = 0
    total_reward = 0
    max_distance = 0
    best_distance = 0 
    best_model = None 
    should_evaluate = False

    for step in tqdm(range(STEPS), desc="Step"): 
        # Select action
        state = build_state(frames, previous_action)
        
        if random.random() < epsilon: 
            action_index = random.randrange(len(ACTION_BUTTONS))
        else:
            q_values = online_network.forward(state.unsqueeze(0))
            action_index = torch.argmax(q_values).item()
        
        action = ACTION_BUTTONS[action_index]

        # Simulate game 
        observation, reward, terminated, truncated, info = env.step(action)
        ram = env.unwrapped.get_ram()
        frames.push(grid.build(ram))
        next_state = build_state(frames, action)
        previous_action = action

        distance = info["xscrollHi"] * 256 + info["xscrollLo"] 
        counter = 0 if distance > max_distance else counter + 1  

        is_stalled = counter > 300 
        is_dead = int(ram[0x000E]) == 0x0B or int(ram[0x000E]) == 0x06
        is_complete = int(ram[0x001D]) == 3 
        is_end = terminated or truncated or is_dead or is_complete or is_stalled

        reward = calculate_reward(distance, max_distance, is_dead or is_stalled, is_complete) 
        total_reward += reward

        max_distance = max(max_distance, distance)

        # Save transition  
        buffer.append((state, action_index, reward, next_state, is_end))

        # Model training
        if step >= WARMUP: 
            s_batch, a_batch, r_batch, s_prime_batch, e_batch = zip(*random.sample(buffer, BATCH_SIZE))
        
            s_batch = torch.stack(s_batch)
            s_prime_batch = torch.stack(s_prime_batch)

            next_q_values_online = online_network.forward(s_prime_batch)
            next_actions = torch.argmax(next_q_values_online, dim=1)
            next_q_values_target = target_network.forward(s_prime_batch)
            q_values = online_network.forward(s_batch)

            y = torch.clone(q_values)
            for i in range(BATCH_SIZE): 
                y[i, a_batch[i]] = r_batch[i] + (GAMMA * next_q_values_target[i, next_actions[i]] if not e_batch[i] else 0)

            # loss = (torch.sum((q_values - y) ** 2)) / BATCH_SIZE
            online_network.backward(y)
            online_network.update(LEARNING_RATE)

        # Target network sync 
        if step % TARGET_SYNC_STEPS == 0: 
            target_network = copy.deepcopy(online_network) 
         
        # Epsilon decay 
        epsilon = max(
            EPSILON_START - (epsilon_decay * step), 
            EPSILON_END 
        )

        # Evaluation due 
        if step >= WARMUP and step % EVAL_STEPS == 0: 
            should_evaluate = True 

        # Episode reset  
        if is_end:
            history["step"].append(step)
            history["reward"].append(total_reward)

            if should_evaluate: 
                eval_distance = evaluate_model(env, online_network) 
                if eval_distance > best_distance: 
                    best_distance = eval_distance  
                    best_model = copy.deepcopy(online_network) 
                should_evaluate = False

            env.reset() 
            ram = env.unwrapped.get_ram()
            frames.reset() 
            frames.push(grid.build(ram))
            previous_action = ACTION_BUTTONS[0]
            counter = 0 
            total_reward = 0 
            max_distance = 0

    model = copy.deepcopy(best_model)
    model.save(f"{run_dir}/model.pth")

    rewards = history["reward"]
    average = []
    for end in range(PLOT_WINDOW, len(rewards) + 1): 
        episodes = rewards[end - PLOT_WINDOW : end]
        average.append(sum(episodes) / PLOT_WINDOW)
        
    plt.plot(history["step"], rewards, alpha=0.3, label="reward")
    plt.plot(history["step"][PLOT_WINDOW - 1:], average, label="average reward")
    plt.axvline(WARMUP, color="grey", ls="--", label="training starts")
    plt.title("Reward over Steps")
    plt.xlabel("Step")
    plt.ylabel("Reward")
    plt.legend()
    plt.savefig(f"{run_dir}/reward.png") 
    plt.show() 

    env.close()

def play(): 
    # Initialise environment
    env = retro.make(game=GAME, state=LEVEL, render_mode="rgb_array")
    env = MaxAndSkipObservation(env, skip=4)
    env.reset()

    model = Network() 
    model.load("runs/2026-12-19_15-24-51/model.pth")

    # Main loop
    start_time = time.perf_counter()

    ram = env.unwrapped.get_ram() 
    grid = Grid() 
    frames = FrameStack()
    frames.push(grid.build(ram))
    previous_action = ACTION_BUTTONS[0]

    actions = []  
    counter = 0 
    max_distance = 0
    is_end = False 

    while not is_end: 
        state = build_state(frames, previous_action)
        q_values = model.forward(state.unsqueeze(0))
        action = ACTION_BUTTONS[torch.argmax(q_values)]
        actions.append(action) 

        observation, reward, terminated, truncated, info = env.step(action) 
        ram = env.unwrapped.get_ram() 
        frames.push(grid.build(ram))
        previous_action = action

        distance = info["xscrollHi"] * 256 + info["xscrollLo"] 
        counter = 0 if distance > max_distance else counter + 1 
        max_distance = max(max_distance, distance)

        is_stalled = counter > 300
        is_dead = int(ram[0x000E]) == 0x0B or int(ram[0x000E]) == 0x06
        is_complete = int(ram[0x001D]) == 3 
        is_end = terminated or truncated or is_dead or is_complete or is_stalled

    end_time = time.perf_counter()
    total_time = end_time - start_time

    print(f"Evaluation complete! Time taken: {total_time:.2f}s")
    print(f"Distance: {max_distance}")

    env.close() 

    # Replay
    replay_env = retro.make(game=GAME, state=LEVEL, render_mode="rgb_array")
    replay_env.reset()  

    viewer = FrameViewer() 
    for action in actions:
        for _ in range(4): 
            observation, reward, terminated, truncated, info = replay_env.step(action) 

            frame = replay_env.render()
            viewer.show(frame)

    replay_env.close()

if __name__ == "__main__": 
    # train() 
    play() 