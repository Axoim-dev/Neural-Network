from objects import layer_dense, Activation_ReLU, Activation_Softmax
import numpy as np
import gymnasium as gym
import time


layer1 = layer_dense(9, 50)
layer2 = layer_dense(50, 15)
layer3 = layer_dense(15, 4)

relu1 = Activation_ReLU()
relu2 = Activation_ReLU()
softmax = Activation_Softmax()
max_steps = 1000
env = gym.make("LunarLander-v3")
env = gym.wrappers.TimeLimit(env, max_episode_steps=2000)

observation, info = env.reset()
for batch in range(100):
    batch_actions = []
    batch_returns = []
    batch_states = []
    batch_rewards = []

    for episode in range(10):
        states = []
        actions = []
        rewards = []

        observation, info = env.reset()

        terminated = False
        truncated = False
        step = 0

        while not (terminated or truncated):
            time_remaining = (max_steps - step) / max_steps
            state = np.append(observation, time_remaining)
            inputs = state.reshape(1,9)

            z1 = relu1.forward(layer1.forward(inputs))
            z2 = relu2.forward(layer2.forward(z1))
            z3 = layer3.forward(z2)

            probs = softmax.forward(z3)

            action = np.random.choice(4, p=probs[0])

            states.append(state)
            actions.append(action)

            observation, reward, terminated, truncated, info = env.step(action)
            time_penalty = 0.05
            reward -= time_penalty
            rewards.append(reward)

        gamma = 0.99
        returns = []
        G = 1

        for reward in reversed(rewards):
            G = reward + gamma * G
            returns.insert(0, G)

        batch_states.extend(states)
        batch_actions.extend(actions)
        batch_returns.extend(returns)
        batch_rewards.extend(rewards)

        episode_reward = sum(rewards)

        print(
            f"batch {batch + 1}, "
            f"episode {episode + 1}/10, "
            f"reward: {episode_reward:.2f}"
        )

    batch_returns = np.array(batch_returns)

    batch_returns = (batch_returns - np.mean(batch_returns)) / (np.std(batch_returns) + 1e-8)
    batch_average = np.mean(batch_rewards)
    print(f"batch average reward: {batch_average:.2f}")

    d_w1 = np.zeros_like(layer1.weights)
    d_b1 = np.zeros_like(layer1.biases)

    d_w2 = np.zeros_like(layer2.weights)
    d_b2 = np.zeros_like(layer2.biases)

    d_w3 = np.zeros_like(layer3.weights)
    d_b3 = np.zeros_like(layer3.biases)



    for state, action, G in zip(batch_states, batch_actions, batch_returns):
        inputs = state.reshape(1,9)

        z1 = relu1.forward(layer1.forward(inputs))
        z2 = relu2.forward(layer2.forward(z1))
        z3 = layer3.forward(z2)

        probs = softmax.forward(z3)

        one_hot = np.zeros_like(probs)
        one_hot[0, action] = 1

        d_scores = (probs-one_hot) * G

        d = layer3.backward(d_scores)

        d = relu2.backward(d)
        d = layer2.backward(d)

        d = relu1.backward(d)
        d = layer1.backward(d)

        d_w1 += layer1.d_weights
        d_b1 += layer1.d_biases

        d_w2 += layer2.d_weights
        d_b2 += layer2.d_biases

        d_w3 += layer3.d_weights
        d_b3 += layer3.d_biases

    n = len(batch_states)

    layer1.update_weights(d_w1 / n, d_b1 / n)
    layer2.update_weights(d_w2 / n, d_b2 / n)
    layer3.update_weights(d_w3 / n, d_b3 / n)

    print(f"UPDATED AFTER 10 EPISODES | training steps: {n}\n")


weights = [layer1.weights.tolist(), layer2.weights.tolist(), layer3.weights.tolist()]
biases = [layer1.biases.tolist(), layer2.biases.tolist(), layer3.biases.tolist()]

import json
with open("weights.json", "w", encoding="utf-8") as f:
    json.dump(weights, f, indent=2)
with open("biases.json", "w", encoding="utf-8") as f:
    json.dump(biases, f, indent=2)

