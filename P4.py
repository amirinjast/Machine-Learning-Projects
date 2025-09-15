# -*- coding: utf-8 -*-
"""
==============================================================================
 K. N. Toosi University of Technology
 Machine Learning Course - Mini Project 4
==============================================================================
This script provides a complete solution for Mini Project 4, covering:
1.  McCulloch-Pitts Neuron for classifying a triangular region.
2.  Neural Network for weather prediction based on a CML approach.
3.  (Optional) Q-learning for solving the Wumpus World problem.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import tensorflow as tf
from tensorflow import keras
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
import random
import os

def setup_plot_directory():
    """Creates the directory for saving plots if it doesn't exist."""
    if not os.path.exists('project4_plots'):
        os.makedirs('project4_plots')
        print("Poosheye 'project4_plots' sakhte shod.")

# =============================================================================
# Porseshe Avval: Tafkike Nahieye Mosallas ba Noron-e McCulloch-Pitts
# =============================================================================
def question_one_mcculloch_pitts():
    """
    Solves the first question of the project.
    Designs and implements a simple neural network to classify points inside a triangle.
    """
    print("="*60)
    print("Ejraye Porseshe Avval: Tafkike Nahieye Mosallas")
    print("="*60)

    def mcculloch_pitts_neuron(inputs, weights, bias):
        """Simulates a single McCulloch-Pitts neuron with a step activation function."""
        net_input = np.dot(inputs, weights) + bias
        return 1 if net_input >= 0 else 0

    def triangle_classifier_network(point):
        """Implements the designed 2-layer network to classify a point."""
        # Layer 1: Three perceptrons for the triangle's sides
        output1 = mcculloch_pitts_neuron(point, weights=np.array([4, -1]), bias=-6)
        output2 = mcculloch_pitts_neuron(point, weights=np.array([-4, -1]), bias=10)
        output3 = mcculloch_pitts_neuron(point, weights=np.array([0, 1]), bias=0)

        # Layer 2: One neuron acting as an AND gate
        layer1_outputs = np.array([output1, output2, output3])
        final_output = mcculloch_pitts_neuron(layer1_outputs, weights=np.array([1, 1, 1]), bias=-2.5)
        return final_output

    # Generate random points and classify them
    num_points = 2000
    points = np.random.uniform(low=[0, -1], high=[4, 3], size=(num_points, 2))
    
    inside_points = np.array([p for p in points if triangle_classifier_network(p) == 1])
    outside_points = np.array([p for p in points if triangle_classifier_network(p) == 0])

    # Plotting the results
    plt.figure(figsize=(10, 8))
    if len(outside_points) > 0:
        plt.scatter(outside_points[:, 0], outside_points[:, 1], c='red', s=10, label='Kharej az Mosallas (Khorooji = 0)')
    if len(inside_points) > 0:
        plt.scatter(inside_points[:, 0], inside_points[:, 1], c='green', s=10, label='Dakhel-e Mosallas (Khorooji = 1)')

    triangle_x = [1.5, 2.0, 2.5, 1.5]
    triangle_y = [0, 2.0, 0, 0]
    plt.plot(triangle_x, triangle_y, 'b-', linewidth=2, label='Marz-e Mosallas')
    plt.fill(triangle_x, triangle_y, 'pink', alpha=0.5, hatch='/', label='Nahiye Hadaf')

    plt.title('Tabaghe-bandie Noghat ba Shabakeye McCulloch-Pitts')
    plt.xlabel('Mehvar-e X')
    plt.ylabel('Mehvar-e Y')
    plt.xlim(0, 4)
    plt.ylim(-1, 3)
    plt.grid(True)
    plt.legend()
    plt.gca().set_aspect('equal', adjustable='box')
    plt.savefig('project4_plots/plot1_mcculloch_pitts.png', dpi=300)
    print("Nemoodare Porseshe 1 dar 'project4_plots/plot1_mcculloch_pitts.png' zakhire shod.")
    plt.show()

# =============================================================================
# Porseshe Dovom: Pish-binie Ab o Hava ba Shabakeye Asabi
# =============================================================================
def question_two_weather_prediction():
    """
    Solves the second question of the project.
    Implements a neural network for weather forecasting.
    """
    print("\n" + "="*60)
    print("Ejraye Porseshe Dovom: Pish-binie Ab o Hava")
    print("="*60)

    # --- 1. Bargozari va Pish-pardazeshe Dade-ha ---
    try:
        df = pd.read_csv('weather_prediction_dataset.csv')
    except FileNotFoundError:
        print("Khata: File 'weather_prediction_dataset.csv' peyda nashod.")
        print("Lotfan file-e dataset ra dar kenare script gharar dahid.")
        return

    # Filter kardan baraye shahre TOURS
    france_cities = ["TOURS"]
    columns_to_keep = ["DATE", "MONTH"] + [col for col in df.columns if any(city in col for city in france_cities)]
    df_france = df[columns_to_keep]
    
    # Modiriate maghadire gomshode
    for col in df_france.columns:
        if df_france[col].dtype != 'object':
            df_france[col].fillna(df_france[col].mean(), inplace=True)

    # Normal-sazi
    scaler = MinMaxScaler()
    feature_cols = [col for col in df_france.columns if col not in ['DATE', 'MONTH']]
    df_france[feature_cols] = scaler.fit_transform(df_france[feature_cols])

    # Ijade panjere-haye zamani
    def create_sliding_windows(data, window_size, overlap):
        X, y = [], []
        step = window_size - overlap
        for i in range(0, len(data) - window_size, step):
            X.append(data[i:i+window_size])
            y.append(data[i+window_size])
        return np.array(X), np.array(y)

    df_france['DATE'] = pd.to_datetime(df_france['DATE'], format='%Y%m%d')
    train_df = df_france[df_france['DATE'].dt.year != 2009]
    test_df = df_france[df_france['DATE'].dt.year == 2009]

    X_train_raw = train_df[feature_cols].values
    X_test_raw = test_df[feature_cols].values

    window_size = 5
    overlap = 4
    X_train, y_train = create_sliding_windows(X_train_raw, window_size, overlap)
    X_test, y_test = create_sliding_windows(X_test_raw, window_size, overlap)
    
    # Taghire shekle voroodi baraye shabakeye asabi
    X_train = X_train.reshape(X_train.shape[0], -1)
    X_test = X_test.reshape(X_test.shape[0], -1)

    # --- 2. Tarrahi va Amoozeshe Shabakeye Asabi ---
    def build_and_train_model(X_train, y_train, X_test, y_test, learning_rate, hidden_layers=1):
        model = keras.Sequential()
        model.add(keras.layers.Input(shape=(X_train.shape[1],)))
        
        for _ in range(hidden_layers):
            model.add(keras.layers.Dense(64, activation='relu')) # Laye-ye penhan
            
        model.add(keras.layers.Dense(y_train.shape[1], activation='linear')) # Laye-ye khorooji

        optimizer = keras.optimizers.SGD(learning_rate=learning_rate)
        model.compile(optimizer=optimizer, loss='mse')

        print(f"\n--- Amoozeshe model ba nerkh-e yadgiri: {learning_rate} va {hidden_layers} laye-ye penhan ---")
        history = model.fit(X_train, y_train, epochs=200, validation_data=(X_test, y_test), verbose=0)
        return history

    learning_rates = [0.1, 0.01, 0.001]
    histories_simple = {}
    for lr in learning_rates:
        histories_simple[lr] = build_and_train_model(X_train, y_train, X_test, y_test, lr, hidden_layers=1)

    # --- 3. Tahlile Natayej ---
    plt.figure(figsize=(12, 6))
    for lr, history in histories_simple.items():
        plt.plot(history.history['val_loss'], label=f'LR = {lr}')
    plt.title('Tasir-e Nerkh-e Yadgiri bar Khataye Etebarsanji (Shabakeye Sade)')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('project4_plots/plot2_simple_nn_loss.png', dpi=300)
    print("Nemoodare Shabakeye Sade dar 'project4_plots/plot2_simple_nn_loss.png' zakhire shod.")
    plt.show()

    # --- 4. Modele Amigh-tar ---
    print("\n--- Barresie Tasir-e Amigh-tar Kardane Shabake ---")
    histories_deep = {}
    for lr in learning_rates:
        histories_deep[lr] = build_and_train_model(X_train, y_train, X_test, y_test, lr, hidden_layers=3)
        
    plt.figure(figsize=(12, 6))
    for lr, history in histories_deep.items():
        plt.plot(history.history['val_loss'], label=f'LR = {lr}')
    plt.title('Tasir-e Nerkh-e Yadgiri bar Khataye Etebarsanji (Shabakeye Amigh)')
    plt.xlabel('Epoch')
    plt.ylabel('MSE Loss')
    plt.legend()
    plt.grid(True)
    plt.savefig('project4_plots/plot3_deep_nn_loss.png', dpi=300)
    print("Nemoodare Shabakeye Amigh dar 'project4_plots/plot3_deep_nn_loss.png' zakhire shod.")
    plt.show()

# =============================================================================
# Porseshe Sevom: Hal-e Donyaye Wumpus ba Q-learning (Entekhabi)
# =============================================================================
def question_three_wumpus_world():
    """
    (Optional) Solves the third question of the project.
    Implements a Q-learning agent to navigate the Wumpus World.
    """
    print("\n" + "="*60)
    print("Ejraye Porseshe Sevom (Entekhabi): Hal-e Donyaye Wumpus")
    print("="*60)

    class WumpusWorld:
        def __init__(self, size=4):
            self.size = size
            self.agent_pos = [0, 0]
            self.gold_pos = [2, 2]
            self.wumpus_pos = [1, 2]
            self.pit_pos = [[0, 2], [2, 0], [3, 3]]
            self.reset()

        def reset(self):
            self.agent_pos = [0, 0]
            return tuple(self.agent_pos)

        def step(self, action):
            # 0: up, 1: down, 2: left, 3: right
            if action == 0: self.agent_pos[0] = max(0, self.agent_pos[0] - 1)
            elif action == 1: self.agent_pos[0] = min(self.size - 1, self.agent_pos[0] + 1)
            elif action == 2: self.agent_pos[1] = max(0, self.agent_pos[1] - 1)
            elif action == 3: self.agent_pos[1] = min(self.size - 1, self.agent_pos[1] + 1)

            state = tuple(self.agent_pos)
            if self.agent_pos == self.gold_pos:
                return state, 1000, True
            if self.agent_pos == self.wumpus_pos or self.agent_pos in self.pit_pos:
                return state, -1000, True
            return state, -1, False

    # Parameter-haye Q-learning
    alpha = 0.1
    gamma = 0.9
    epsilon = 1.0
    epsilon_decay = 0.999
    min_epsilon = 0.01
    episodes = 5000

    env = WumpusWorld()
    q_table = np.zeros((env.size, env.size, 4))
    rewards = []

    for episode in range(episodes):
        state = env.reset()
        total_reward = 0
        done = False
        
        while not done:
            if random.uniform(0, 1) < epsilon:
                action = random.randint(0, 3) # Ekteshaf
            else:
                action = np.argmax(q_table[state[0], state[1]]) # Bahre-bardari

            next_state, reward, done = env.step(action)
            
            old_value = q_table[state[0], state[1], action]
            next_max = np.max(q_table[next_state[0], next_state[1]])
            
            new_value = (1 - alpha) * old_value + alpha * (reward + gamma * next_max)
            q_table[state[0], state[1], action] = new_value
            
            state = next_state
            total_reward += reward

        rewards.append(total_reward)
        if epsilon > min_epsilon:
            epsilon *= epsilon_decay
            
    # Namayeshe natayej
    plt.figure(figsize=(12, 6))
    plt.plot(pd.Series(rewards).rolling(100).mean()) # Miyangin-e motaharrek baraye hamvar-sazi
    plt.title('Padash-e Tajamo\'i dar har Episode (Q-learning)')
    plt.xlabel('Episode')
    plt.ylabel('Miyangin-e Padash-e 100 Episode-e Akhir')
    plt.grid(True)
    plt.savefig('project4_plots/plot4_q_learning_reward.png', dpi=300)
    print("Nemoodare Q-learning dar 'project4_plots/plot4_q_learning_reward.png' zakhire shod.")
    plt.show()

if __name__ == '__main__':
    # Ijade pooshe baraye zakhire-ye nemoodarha
    setup_plot_directory()
    
    # Ejraye porseshe avval
    question_one_mcculloch_pitts()
    
    # Ejraye porseshe dovom
    question_two_weather_prediction()
    
    # Ejraye porseshe sevom (entekhabi)
    # Baraye ejraye in bakhsh, an ra az halate comment kharej konid
    # question_three_wumpus_world()
