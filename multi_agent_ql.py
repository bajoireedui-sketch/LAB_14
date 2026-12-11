import gymnasium as gym
import numpy as np
import math
import pygame


class CartPoleQLearning:
    def __init__(self, agent_id, discount_factor=0.99, min_lr=0.1):
        self.agent_id = agent_id
        self.env = gym.make("CartPole-v1")

        self.buckets = (1, 1, 6, 3)
        self.state_bounds = list(
            zip(self.env.observation_space.low, self.env.observation_space.high)
        )
        self.state_bounds[1] = (-0.5, 0.5)
        self.state_bounds[3] = (-math.radians(50), math.radians(50))

        self.min_explore_rate = 0.01
        self.min_learning_rate = min_lr
        self.discount_factor = discount_factor

        self.num_actions = self.env.action_space.n
        self.q_table = np.zeros(self.buckets + (self.num_actions,))

    def discretize_state(self, obs):
        upper_bounds = [self.state_bounds[i][1] for i in range(len(obs))]
        lower_bounds = [self.state_bounds[i][0] for i in range(len(obs))]
        ratios = [
            (obs[i] - lower_bounds[i]) / (upper_bounds[i] - lower_bounds[i])
            for i in range(len(obs))
        ]
        new_obs = [
            int(round((self.buckets[i] - 1) * ratios[i])) for i in range(len(obs))
        ]
        new_obs = [
            min(self.buckets[i] - 1, max(0, new_obs[i])) for i in range(len(obs))
        ]
        return tuple(new_obs)

    def get_explore_rate(self, t):
        return max(self.min_explore_rate, min(1.0, 1.0 - math.log10((t + 1) / 25)))

    def get_learning_rate(self, t):
        return max(self.min_learning_rate, min(1.0, 1.0 - math.log10((t + 1) / 25)))

    def select_action(self, state, explore_rate):
        if np.random.random() < explore_rate:
            return self.env.action_space.sample()
        return int(np.argmax(self.q_table[state]))

    def train(self, num_episodes=1000):
        for episode in range(num_episodes):
            obs = self.env.reset()[0]
            state = self.discretize_state(obs)
            explore_rate = self.get_explore_rate(episode)
            learning_rate = self.get_learning_rate(episode)
            done = truncated = False

            while not (done or truncated):
                action = self.select_action(state, explore_rate)
                obs, reward, done, truncated, _ = self.env.step(action)
                new_state = self.discretize_state(obs)

                best_q = np.max(self.q_table[new_state])
                self.q_table[state + (action,)] += learning_rate * (
                    reward + self.discount_factor * best_q - self.q_table[state + (action,)]
                )
                state = new_state

        self.env.close()


def watch_agents(agents, rounds=3, max_win_w=1280, max_win_h=800):
    pygame.init()
    num_agents = len(agents)

    # Агентын тооноос хамаарч хүснэгтийн мөр, багана, нүдний хэмжээг автоматаар тооцоолох
    cols = math.ceil(math.sqrt(num_agents))
    rows = math.ceil(num_agents / cols)

    cell_w = min(450, max_win_w // cols)
    cell_h = int(cell_w * 2 / 3)  # CartPole-ийн 3:2 харьцааг хадгалах
    if cell_h * rows > max_win_h:
        cell_h = max_win_h // rows
        cell_w = int(cell_h * 3 / 2)

    screen = pygame.display.set_mode((cell_w * cols, cell_h * rows))
    pygame.display.set_caption(f"CartPole — {num_agents} агент")

    font_size = max(11, int(cell_w * 0.045))
    font = pygame.font.SysFont("arial", font_size, bold=True)
    clock = pygame.time.Clock()

    envs = [gym.make("CartPole-v1", render_mode="rgb_array") for _ in agents]

    running = True
    for r in range(rounds):
        if not running:
            break

        states = [agent.discretize_state(env.reset()[0]) for agent, env in zip(agents, envs)]
        done_flags = [False] * num_agents
        rewards = [0.0] * num_agents
        frames = [env.render() for env in envs]

        while not all(done_flags) and running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    running = False

            screen.fill((30, 30, 30))

            for i, (agent, env) in enumerate(zip(agents, envs)):
                if not done_flags[i]:
                    action = agent.select_action(states[i], explore_rate=0)
                    obs, reward, done, truncated, _ = env.step(action)
                    states[i] = agent.discretize_state(obs)
                    rewards[i] += reward
                    frames[i] = env.render()
                    if done or truncated:
                        done_flags[i] = True

                surf = pygame.surfarray.make_surface(np.transpose(frames[i], (1, 0, 2)))
                surf = pygame.transform.scale(surf, (cell_w, cell_h))
                x = (i % cols) * cell_w
                y = (i // cols) * cell_h
                screen.blit(surf, (x, y))

                # Нүд хоорондын хүрээ зурах
                pygame.draw.rect(screen, (50, 50, 50), (x, y, cell_w, cell_h), 1)

                # Агентын дугаар ба оноо
                color = (180, 0, 0) if done_flags[i] else (20, 20, 20)
                label = font.render(
                    f"#{agent.agent_id} | {int(rewards[i])}",
                    True,
                    color,
                )
                screen.blit(label, (x + 6, y + 6))

            pygame.display.flip()
            clock.tick(60)

        print(f"Round {r + 1} дундаж оноо: {np.mean(rewards):.1f} | Дээд оноо: {int(max(rewards))}")

    for env in envs:
        env.close()
    pygame.quit()


if __name__ == "__main__":
    NUM_AGENTS = 16  # Энд хүссэн тоогоо бичнэ (жишээ нь: 9, 16, 25)

    agents = [CartPoleQLearning(agent_id=i + 1) for i in range(NUM_AGENTS)]

    print(f"{NUM_AGENTS} агентыг сургаж байна...")
    for i, agent in enumerate(agents):
        # 100-аас 1000 хүртэл өөр өөр түвшинд сургах
        episodes = int(100 + (900 * i / max(1, NUM_AGENTS - 1)))
        agent.train(num_episodes=episodes)
    print("Сургалт дууслаа!")

    watch_agents(agents, rounds=3)