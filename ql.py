    import gym
    import numpy as np
    import math

    class CartPoleQLearning:
        def __init__(self):
            self.env = gym.make('CartPole-v1')
            
            # Discretize the continuous state space
            self.buckets = (1, 1, 6, 3)  # (x, x', theta, theta')
            self.state_bounds = list(zip(self.env.observation_space.low, self.env.observation_space.high))
            self.state_bounds[1] = (-0.5, 0.5)
            self.state_bounds[3] = (-math.radians(50), math.radians(50))
            
            # Q-learning parameters
            self.min_explore_rate = 0.01
            self.min_learning_rate = 0.1
            self.discount_factor = 0.99
            
            # Initialize Q-table
            self.num_actions = self.env.action_space.n
            self.q_table = np.zeros(self.buckets + (self.num_actions,))
        
        def discretize_state(self, obs):
            """Convert continuous state into a discrete state"""
            upper_bounds = [self.state_bounds[i][1] for i in range(len(obs))]
            lower_bounds = [self.state_bounds[i][0] for i in range(len(obs))]
            ratios = [(obs[i] - lower_bounds[i]) / (upper_bounds[i] - lower_bounds[i]) for i in range(len(obs))]
            new_obs = [int(round((self.buckets[i] - 1) * ratios[i])) for i in range(len(obs))]
            new_obs = [min(self.buckets[i] - 1, max(0, new_obs[i])) for i in range(len(obs))]
            return tuple(new_obs)
        
        def get_explore_rate(self, t):
            """Get exploration rate based on time step"""
            return max(self.min_explore_rate, min(1.0, 1.0 - math.log10((t + 1) / 25)))
        
        def get_learning_rate(self, t):
            """Get learning rate based on time step"""
            return max(self.min_learning_rate, min(1.0, 1.0 - math.log10((t + 1) / 25)))
        
        def select_action(self, state, explore_rate):
            """Select action using epsilon-greedy policy"""
            if np.random.random() < explore_rate:
                return self.env.action_space.sample()
            else:
                return np.argmax(self.q_table[state])
        
        def train(self, num_episodes=1000):
            """Train the Q-learning agent"""
            for episode in range(num_episodes):
                obs = self.env.reset()[0]  # Get initial observation
                current_state = self.discretize_state(obs)
                
                explore_rate = self.get_explore_rate(episode)
                learning_rate = self.get_learning_rate(episode)
                
                done = False
                truncated = False
                
                while not (done or truncated):
                    action = self.select_action(current_state, explore_rate)
                    obs, reward, done, truncated, _ = self.env.step(action)
                    new_state = self.discretize_state(obs)
                    
                    # Q-learning update
                    best_q = np.max(self.q_table[new_state])
                    self.q_table[current_state + (action,)] += learning_rate * (
                        reward + self.discount_factor * best_q - self.q_table[current_state + (action,)]
                    )
                    current_state = new_state
                
                if episode % 100 == 0:
                    print(f"Episode {episode} completed")
        
        def run_episode(self, render=True):
            """Run a single episode with the trained agent"""
            obs = self.env.reset()[0]
            state = self.discretize_state(obs)
            done = False
            truncated = False
            total_reward = 0
            
            while not (done or truncated):
                action = self.select_action(state, 0)  # No exploration during evaluation
                obs, reward, done, truncated, _ = self.env.step(action)
                state = self.discretize_state(obs)
                total_reward += reward
                
                if render:
                    self.env.render()
            
            return total_reward

    # Example usage
    if __name__ == "__main__":
        agent = CartPoleQLearning()
        
        # Train the agent
        print("Training started...")
        agent.train(num_episodes=1000)
        print("Training completed!")
        
        # Test the trained agent
        print("Testing the trained agent...")
        test_rewards = []
        for _ in range(10):
            reward = agent.run_episode(render=True)
            test_rewards.append(reward)
            print(f"Test episode reward: {reward}")
        
        print(f"Average test reward: {np.mean(test_rewards)}")
        agent.env.close()
