# Atelier thématique: Principles of Reinforcement Learning

Université Lumière Lyon 2, 2026 · Pegah Alizadeh (pegah.alizadeh@univ-lyon2.fr)

In this atelier you learn reinforcement learning by building agents: short theory blocks, then you code.
There is no exam.

## Before Session 1

1. Get the course files:
   ```bash
   git clone https://github.com/pegahani/Atelier-thematique-Principles-of-Reinforcement-Learning.git
   ```
   (or *Code → Download ZIP* on this page).
2. Set up your Python environment: follow [`setup/README.md`](setup/README.md) and run `setup/check_setup.ipynb`.

Before each session, run `git pull` in the course folder to get the new material.

## Sessions

| Session | Duration | Topic | Material |
|---|---|---|---|
| 1 | 2h | MDPs, Bellman equations, value iteration on FrozenLake | [`session-1/`](session-1/) |
| 2 | 3h | Tabular RL: Monte Carlo, TD, SARSA, Q-learning | [`session-2/`](session-2/) |
| 3 | 3h | Function approximation: from Q-learning to DQN | [`session-3/`](session-3/) |
| 4 | 3h | Policy gradient: from REINFORCE to actor-critic | [`session-4/`](session-4/) |
| 5 | 3h | PPO: proximal policy optimization, and RL for LLMs | [`session-5/`](session-5/) |

Session 5 ends with a **LunarLander leaderboard**.
To see where we are going, try the demo agent of Session 1: [`session-1/demo/`](session-1/demo/).

### Session 3 exercises

- **In class:** [`session-3/s3_mountain_car.ipynb`](session-3/s3_mountain_car.ipynb), the only notebook of the session.
  🟢 Core: Parts 1, 2 and 5, then the comparison of Part 4 together. 🟠 Stretch: Part 3.
- **At home, before Session 4: DQN from scratch.** Add experience replay and a target network to Part 5, and solve CartPole.
  The notebook is `homework_pytorch_debug.ipynb` in the folder
  [`week04_approx_rl`](https://github.com/yandexdataschool/Practical_RL/tree/master/week04_approx_rl) of Practical RL
  (it is not in this repository: open it in Colab, or clone the Practical RL repository, since it needs the helper files of that folder).
- **Optional** (Sutton & Barto), at home or if you finish early:
  [`session-3/baird_student.py`](session-3/baird_student.py) (Example 11.1, the deadly triad) and
  [`session-3/mountain_car_exo.py`](session-3/mountain_car_exo.py) (Example 10.1, tile coding).

### Session 4 exercises

- **In class:** [`session-4/s4_reinforce.ipynb`](session-4/s4_reinforce.ipynb), REINFORCE on **Acrobot**, a new environment.
  🟢 Core: Parts 0–3 (sample an action, reward-to-go, the REINFORCE loss, a baseline). 🟠 Stretch: Part 4 (normalised returns).
- **At home, before Session 5:** Part 5 of the notebook, train your agent on **LunarLander** and keep your score.
  Optional: push it to the Hugging Face Hub to get a page with a video of your agent
  (needs a free Hugging Face account, and `huggingface_hub` and `imageio[ffmpeg]`, now in `setup/requirements.txt`).
- **Optional** (Sutton & Barto): [`session-4/short_corridor_exo.py`](session-4/short_corridor_exo.py)
  (Example 13.1 and Figure 13.2: REINFORCE with and without a baseline).
- **Solutions:** [`session-4/s4_reinforce_solution.ipynb`](session-4/s4_reinforce_solution.ipynb) and
  [`session-4/short_corridor_sol.py`](session-4/short_corridor_sol.py) (the answers to its questions are at the top of the file).

### Session 5 exercises

- **In class:** [`session-5/s5_ppo.ipynb`](session-5/s5_ppo.ipynb), PPO from scratch on **LunarLander**.
  🟢 Core: Parts 0–3 (GAE, the clipped loss, train PPO). 🟠 Stretch: Part 4 (no clip, 1 epoch, $\lambda = 0$: what matters most?).
- **The leaderboard:** Part 5, train longer and push your agent to the Hugging Face Hub. All the agents of the class are listed at
  [huggingface.co/models?other=lyon2-rl-atelier](https://huggingface.co/models?other=lyon2-rl-atelier): the best score wins.

## Notebooks

Each notebook has three levels: 🟢 **core** (everyone finishes it), 🟠 **stretch** (if you have time) and 🔴 **bonus** (for the curious).
Each `TODO` is followed by a check cell: if it runs without error, you are on the right track.
Solutions are added to the repository after each session.

## Main references

- R. S. Sutton and A. G. Barto, *Reinforcement Learning: An Introduction*, 2nd ed., 2018. Free online: <http://incompleteideas.net/book/the-book-2nd.html>
- D. Silver, UCL course on RL (videos): <https://www.youtube.com/playlist?list=PLqYmG7hTraZDM-OYHWgPebj2MfCFzFObQ>
- Gymnasium documentation: <https://gymnasium.farama.org>

The slides reuse material from David Silver's UCL RL course (CC BY-NC 4.0).
