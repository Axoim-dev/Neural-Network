import numpy as np
import gymnasium as gym
from objects import test_layer_dense, Activation_Softmax, Activation_ReLU




layer1 = test_layer_dense(9, 50, 0)
layer2 = test_layer_dense(50, 15, 1)
layer3 = test_layer_dense(15, 4, 2)

relu1 = Activation_ReLU()
relu2 = Activation_ReLU()
softmax = Activation_Softmax()



env = gym.make(
    "LunarLander-v3",
    render_mode="human"
)
max_steps = 1000

observation, info = env.reset()


episode_step = 0

for step in range(5000000):

    # Time remaining, normalized from 1 → 0
    time_remaining = 1 - (episode_step / max_steps)

    # Add time as the 9th input
    inputs = np.append(observation, time_remaining).reshape(1, 9)

    # Forward pass
    o1 = layer1.forward(inputs)
    o1 = relu1.forward(o1)

    o2 = layer2.forward(o1)
    o2 = relu2.forward(o2)

    scores = layer3.forward(o2)

    probs = softmax.forward(scores)

    action = np.argmax(probs)

    print(
        "step:",
        episode_step,
        "time remaining:",
        time_remaining,
        "action:",
        action,
        "probs:",
        probs
    )

    observation, reward, terminated, truncated, info = env.step(action)

    x = observation[0]
    y = observation[1]
    vx = observation[2]
    vy = observation[3]
    angle = observation[4]
    angular_velocity = observation[5]

    landed = (
    abs(y) < 0.1 and
    abs(vx) < 0.05 and
    abs(vy) < 0.1 and
    abs(angle) < 0.1 and
    abs(angular_velocity) < 0.1
    )

    if landed:
        terminated = True

    episode_step += 1

    if terminated or truncated:

        print("Episode finished")
        print("Final reward:", reward)

        observation, info = env.reset()

        episode_step = 0

env.close()