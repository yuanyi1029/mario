import os
import json
import time
import copy 
import random
import torch
import stable_retro as retro
import matplotlib.pyplot as plt

from tqdm import tqdm
from gymnasium.wrappers import MaxAndSkipObservation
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
ACTIONS = {
    "NONE":                 [0, 0, 0, 0, 0, 0, 0, 0, 0],
    "RIGHT":                [0, 0, 0, 0, 0, 0, 0, 1, 0],
    "RIGHT_JUMP":           [0, 0, 0, 0, 0, 0, 0, 1, 1],
    "RIGHT_SPRINT":         [1, 0, 0, 0, 0, 0, 0, 1, 0],
    "RIGHT_JUMP_SPRINT":    [1, 0, 0, 0, 0, 0, 0, 1, 1],
    "JUMP":                 [0, 0, 0, 0, 0, 0, 0, 0, 1],
    "LEFT":                 [0, 0, 0, 0, 0, 0, 1, 0, 0],
    "LEFT_JUMP":            [0, 0, 0, 0, 0, 0, 1, 0, 1],
    "LEFT_SPRINT":          [1, 0, 0, 0, 0, 0, 1, 0, 0],
    "LEFT_JUMP_SPRINT":     [1, 0, 0, 0, 0, 0, 1, 0, 1],
    "DOWN":                 [0, 0, 0, 0, 0, 1, 0, 0, 0],
    "UP":                   [0, 0, 0, 0, 1, 0, 0, 0, 0],
}
ACTION_BUTTONS = list(ACTIONS.values())
ACTION_NAMES = list(ACTIONS.keys())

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
        # Pixel value of the camera's left edge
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

class Network: 

    def __init__(self): 
        self.params = {
            "w1": torch.randn(208, 32), "b1": torch.zeros(32), 
            "w2": torch.randn(32, 16), "b2": torch.zeros(16), 
            "w3": torch.randn(16, 12), "b3": torch.zeros(12), 
        }
        self.grads = { 
            "dw1": torch.zeros(208, 32), "db1": torch.zeros(32), 
            "dw2": torch.zeros(32, 16), "db2": torch.zeros(16), 
            "dw3": torch.zeros(16, 12), "db3": torch.zeros(12), 
        }
        self.cache = {}

    def forward(self, x):
        x = x.flatten(start_dim=1)                      # (batch_size, 208)
        z1 = x @ self.params["w1"] + self.params["b1"]  # (batch_size, 32)
        a1 = torch.relu(z1)                             # (batch_size, 32)
        z2 = a1 @ self.params["w2"] + self.params["b2"] # (batch_size, 16)
        a2 = torch.relu(z2)                             # (batch_size, 16)
        z3 = a2 @ self.params["w3"] + self.params["b3"] # (batch_size, 12)
        
        self.cache = {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2, "z3": z3}
        return z3 

    def backward(self, y): 
        batch_size = self.cache["z3"].shape[0]
        dz3 = (2 / batch_size) * (self.cache["z3"] - y) # (batch_size, 12)
        self.grads["dw3"] = self.cache["a2"].T @ dz3    # (16, 12)
        self.grads["db3"] = torch.sum(dz3, dim=0)       # (12,)

        da2 = dz3 @ self.params["w3"].T                 # (batch_size, 16)
        dz2 = da2 * (self.cache["z2"] > 0).float()      # (batch_size, 16)
        self.grads["dw2"] = self.cache["a1"].T @ dz2    # (32, 16)
        self.grads["db2"] = torch.sum(dz2, dim=0)       # (16,)

        da1 = dz2 @ self.params["w2"].T                 # (batch_size, 32)
        dz1 = da1 * (self.cache["z1"] > 0).float()      # (batch_size, 32)
        self.grads["dw1"] = self.cache["x"].T @ dz1     # (208, 32)
        self.grads["db1"] = torch.sum(dz1, dim=0)       # (32,)

    def update(self, lr):        
        for name in self.params.keys(): 
            self.params[name] -= lr * self.grads[f"d{name}"]

    def save(self, path):
        torch.save(self.params, path)

    def load(self, path): 
        self.params = torch.load(path)
