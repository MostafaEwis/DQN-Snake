import asyncio 
import os
import json
import random
import math
import torch
from torch import nn
from torch import optim
import torch.nn.functional as f
import websockets
from websockets.exceptions import ConnectionClosed
from collections import namedtuple
from collections import deque
#training loop:
# receive state
# send action
# receive state dash
# save transition
actions = [0,1,2,3]
Transition = namedtuple("transition", ["pState", "action", "reward", "nState"])
replay_buffer = deque(maxlen = 10000)
batch_size = 32
gamma = 0.99
e_start = 0.9
e_end = 0.01
e_decay = 2500
state = None
action = None
steps = 0
class DQN(nn.Module):
    def __init__(self):
        super(DQN, self).__init__()
        #I'm doing 700 * 700 with cellSize 50 => 14 * 14
        self.layer1 = nn.Linear(14 * 14, 128)
        self.layer2 = nn.Linear(128, 128)
        self.layer3 = nn.Linear(128, 128)
        self.layer4 = nn.Linear(128, 4)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.relu(self.layer3(x))
        return self.layer4(x)


pdqn = DQN()
tdqn = DQN()
tdqn.load_state_dict(pdqn.state_dict())
optimizer = optim.AdamW(pdqn.parameters(), lr = 1e-4, amsgrad=True)
criteria = nn.SmoothL1Loss()


def optimize_model():
   global steps
   if len(replay_buffer) < 32: 
       return
   #sample the batch 
   mini_batch = random.sample(replay_buffer, k = 32)
   mini_batch = Transition(*zip(*mini_batch))

   non_final_mask = torch.tensor(tuple(map(lambda s: s is not None, mini_batch.nState)), dtype=torch.bool)
   non_final_next_states = torch.cat([s for s in mini_batch.nState if s is not None])
   state_batch = torch.cat(mini_batch.pState) 
   action_batch = torch.cat(mini_batch.action)
   reward_batch = torch.cat(mini_batch.reward)

   #predict
   actual_rewards = pdqn(state_batch).gather(1, action_batch).squeeze(1)
   #future
   next_state_values = torch.zeros(32)
   with torch.no_grad():
       next_state_values[non_final_mask] = tdqn(non_final_next_states).max(1).values

   total_reward = gamma * next_state_values + reward_batch

   loss = criteria(actual_rewards, total_reward)
   optimizer.zero_grad()
   loss.backward()
   torch.nn.utils.clip_grad_norm_(pdqn.parameters(), 1.0)
   optimizer.step()
   if steps % 100 == 0: 
       tdqn.load_state_dict(pdqn.state_dict())
       print(steps)
       print(loss)
   if steps % 10000 == 0:
       torch.save(pdqn, os.path.join("./", "best.pth"))


   

def preprocess_state(s):
    return (
            torch.tensor(s, dtype=torch.float32)
            .flatten()
            .unsqueeze(0)
    )


def select_action(state):
    global steps
    sample = random.random()
    e_threshhold = e_end + (e_start - e_end) * math.exp(-1 * steps / e_decay)
    steps += 1
    if sample < e_threshhold:
        return torch.tensor(random.choices(actions))
    else:
        with torch.no_grad():
            preds = pdqn(state)
            return preds.argmax() 

async def loop(websocket):
    try:
        raw_msg = await websocket.recv()
        msg = json.loads(raw_msg)
        state = torch.tensor(msg['map'])
    except ValueError:
        print("val error", msg)

    while True:
        try:
            with torch.no_grad():
                #get the maximum reward action
                #preprocess state
                state = preprocess_state(state)
                action = select_action(state)
            await websocket.send(
                json.dumps(
                    {"action": action.item()}
            ))
            tr_raw = await websocket.recv()
            tr = json.loads(tr_raw)
            nextState = None if tr["died"] else preprocess_state(tr["map"])
            replay_buffer.append(
                    Transition(
                        state,
                        action.view(1, 1),
                        torch.tensor(tr["reward"], dtype=torch.float32).view(1),
                        nextState,
                    )
            )
            optimize_model()

            state = torch.tensor(tr["map"])
        except ValueError as e:
            print("the other error", e)
        except ConnectionClosed:
            break;


async def main():
    async with websockets.serve(loop, "0.0.0.0", 8080):
        print("loaded")
        await asyncio.Future()

if __name__ == "__main__":
    asyncio.run(main())
