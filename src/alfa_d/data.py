import torch
import torch.nn as nn
from torch.utils.data import Sampler

import numpy as np

device = "cuda" if torch.cuda.is_available() else "cpu"

class TrajBuffer:
    """ Store trajectories into a buffer"""
    def __init__(self):
        self.keys = []
        self.traj_data = {}
        self.data = {}
        self.traj_start_idx = [0]
        self.num_trajs = 0
        self.max_size = 1000000

    def add_key(self, key):
        self.keys.append(key)
        self.traj_data[key] = []
        self.data[key] = []

    def ensure_max_size(self):
        """ Ensure the buffer does not exceed max size """
        if len(self) > self.max_size:
            steps_to_remove = len(self) - self.max_size
            trajs_to_remove = np.searchsorted(self.traj_start_idx[1:], steps_to_remove, side='right')
            if trajs_to_remove > 0:
                self.traj_start_idx = self.traj_start_idx[trajs_to_remove:]
                self.traj_start_idx = self.traj_start_idx - self.traj_start_idx[0]
                self.traj_start_idx = list(self.traj_start_idx)
                for k in self.data.keys():
                    self.data[k] = self.data[k][trajs_to_remove:]
                self.num_trajs -= trajs_to_remove

    def add_step(self, **step):
        """ Add a step to the current trajectory """
        for k, v in step.items():
            if k not in self.keys:
                self.add_key(k)
            self.traj_data[k].append(torch.as_tensor(v).float())
    
    def add_trajectory(self, **traj):
        """ Add a complete trajectory to the buffer """
        for k, v in traj.items():
            if k not in self.keys:
                self.add_key(k)
            value = torch.as_tensor(v).float()
            self.data[k].append(value)
        self.traj_start_idx.append(self.traj_start_idx[-1] + len(value))
        progress = torch.arange(1, len(value) + 1, device=device).float() / len(value)
        if 'progress' not in self.data:
            self.data['progress'] = []
            self.keys.append('progress')
        self.data['progress'].append(progress)
        self.num_trajs += 1
        self.ensure_max_size()

    def finalize_trajectory(self):
        """ Finalize the current trajectory and reset the buffer """
        for k, seq in self.traj_data.items():
            if len(seq) <= 1:
                self.traj_data = {k:[] for k in self.traj_data.keys()}
                return
            traj =  torch.stack(seq, dim=1)
            if k == 'progress':
                traj = traj / traj.shape[-1]
            trajs = traj.unbind(0)  # Unbind the first dimension
            self.data[k]+= trajs
        self.traj_start_idx += list(np.cumsum([len(traj) for traj in trajs]) + self.traj_start_idx[-1])
        self.num_trajs += len(trajs)
        self.traj_data = {k:[] for k in self.traj_data.keys()}
        self.ensure_max_size()
    
    def reset(self):
        """ Reset the buffer """
        self.keys = []
        self.data = {}
        self.traj_data = {}
        self.traj_start_idx = [0]
        self.num_trajs = 0

    def __len__(self):
        return self.traj_start_idx[-1]
    
    def global_to_local_idx(self, idx):
        idx = np.asarray(idx)
        traj_id = np.searchsorted(self.traj_start_idx[1:], idx, side='right')
        local_idx = idx - self.traj_start_idx[traj_id]
        return traj_id, local_idx
    
    def __getitem__(self, idx):
        traj_id, local_idx = self.global_to_local_idx(idx)
        sample = {}
        # Only include keys whose per-trajectory list matches num_trajs.
        # Keys that lack a batch dim during multi-env collection (e.g. a
        # learned policy log-std) accumulate at 1 traj/episode instead of
        # num_envs, breaking the collate. Drop them globally so batches stay
        # uniform.
        for k, v in self.data.items():
            if len(v) != self.num_trajs:
                continue
            sample[k] = v[traj_id][local_idx]
        return sample
    
    def sample(self, batch_size):
        """ Sample a batch of data from the buffer """
        if len(self) == 0:
            return {}
        indices = torch.randint(0, len(self), (batch_size,))
        batch = {k: [] for k in self.keys}
        for idx in indices:
            traj_id, local_idx = self.global_to_local_idx(idx)
            for k in self.keys:
                batch[k].append(self.data[k][traj_id][local_idx])
        # Convert lists to tensors
        for k in batch.keys():
            batch[k] = torch.stack(batch[k], dim=0)
        return batch
    
    def get_trajectory(self, traj_id):
        """ Get a complete trajectory by its ID """
        traj = {}
        for k, v in self.data.items():
            if len(v) > traj_id and len(v[traj_id]) > 0:
                traj[k] = v[traj_id]
        return traj
    
    def get_padded_tensor(self, key):
        """ Get a padded tensor for a specific key """
        padded = torch.nested.to_padded_tensor(self.data[key], padding=0.0)
        # flatten the first two dimensions
        padded = padded.view(-1, *padded.shape[2:])
        return padded

class BalancedSampler(Sampler):
    def __init__(self, split_point: int, total: int):
        self.split_point = split_point
        self.total = total

    def __iter__(self):
        batch = []
        # sample 50% of batch size from online buffer
        online_indices = torch.randint(0, self.split_point, (self.batch_size // 2,))
        batch.extend(online_indices.tolist())
        # sample 50% of batch size from offline buffer
        offline_indices = torch.randint(self.split_point, self.total, (self.batch_size // 2,))
        batch.extend(offline_indices.tolist())
        return iter(batch)

    def __len__(self):
        return self.total

class CombinedTrajBuffer:
    def __init__(self, online_buffer, offline_buffer, agent_label = 0, expert_label=1):
        self.data = {}
        for k in online_buffer.data.keys():
            if k in offline_buffer.data:
                self.data[k] = online_buffer.data[k] + offline_buffer.data[k]
        self.split_point = online_buffer.traj_start_idx[-1]
        self.traj_start_idx = online_buffer.traj_start_idx + list(offline_buffer.traj_start_idx[1:] + online_buffer.traj_start_idx[-1])
        self.label1 = agent_label
        self.label2 = expert_label
        # create a weighted sampler to sample closer to 50% from online and 50% from offline
        num_samples = min(len(online_buffer), len(offline_buffer)) * 2
        self.sampling_weights = np.ones(self.traj_start_idx[-1])
        self.sampling_weights[:self.split_point] = 0.5 / len(online_buffer)
        self.sampling_weights[self.split_point:] = 0.5 / len(offline_buffer)
        self.sampling_weights = torch.tensor(self.sampling_weights, dtype=torch.float32)
        self.sampler = torch.utils.data.WeightedRandomSampler(
            self.sampling_weights,
            num_samples=num_samples,
            replacement=True
        )

    def _sample_batch(self, batch_size):
        agent_batch = self.agent.online_step_buffer.sample(batch_size)
        expert_batch = self.agent.offline_buffer.sample(batch_size)
        # add labels to expert and agent data
        expert_batch['label'] = torch.ones(batch_size, dtype=torch.bool, device=device)
        agent_batch['label'] = torch.zeros(batch_size, dtype=torch.bool, device=device)
        # Combine agent and expert data
        shared_keys = set(agent_batch.keys()).intersection(set(expert_batch.keys()))
        combined_batch = {key: torch.cat([agent_batch[key], expert_batch[key]], dim=0).to(device) for key in shared_keys}
        # randomly shuffle the combined batch
        indices = torch.randperm(combined_batch['observation'].size(0))
        for key in combined_batch:
            combined_batch[key] = combined_batch[key][indices]
        return combined_batch

    def __len__(self):
        return self.traj_start_idx[-1]
    
    def global_to_local_idx(self, idx):
        idx = np.asarray(idx)
        traj_id = np.searchsorted(self.traj_start_idx[1:], idx, side='right')
        local_idx = idx - self.traj_start_idx[traj_id]
        return traj_id, local_idx
    
    def __getitem__(self, idx):
        traj_id, local_idx = self.global_to_local_idx(idx)
        sample = {}
        for k, v in self.data.items():
            sample[k]= v[traj_id][local_idx]
        sample['label'] = self.label1 if idx<=self.split_point else self.label2
        return sample
    
class StepBuffer:
    """ Buffer for storing individual steps """
    def __init__(self):
        self.data = {}
        self.keys = []
        self.max_size = 1000000
    
    def add_key(self, key):
        if key not in self.keys:
            self.keys.append(key)
            self.data[key] = []

    def add_step(self, **step):
        for k, v in step.items():
            if k not in self.keys:
                self.add_key(k)
            v = torch.as_tensor(v).float()
            v = v.unbind(0)
            self.data[k]+= list(v)
            if len(self) > self.max_size:
                self.data[k] = self.data[k][-self.max_size:]
    
    def add_trajectory(self, **traj):
        """ Add a complete trajectory to the buffer """
        for k, v in traj.items():
            if k not in self.keys:
                self.add_key(k)
            value = torch.as_tensor(v).float()
            value = value.unbind(0)
            self.data[k] += list(value)

    def append_buffer_data(self, other_buffer):
        for k, v in other_buffer.data.items():
            if k not in self.keys:
                self.add_key(k)
            for t in v:
                self.data[k]+= t.unbind(0)
            if len(self) > self.max_size:
                self.data[k] = self.data[k][-self.max_size:]

    def sample(self, batch_size):
        """ Sample a batch of data from the buffer """
        if len(self) == 0:
            return {}
        indices = torch.randint(0, len(self), (batch_size,))
        batch = {k: [] for k in self.keys}
        for idx in indices:
            for k in self.keys:
                try:
                    batch[k].append(self.data[k][idx])
                except IndexError:
                    raise IndexError(f"Index {idx} out of range for key '{k}' with length {len(self.data[k])}")
        # Convert lists to tensors
        for k in batch.keys():
            batch[k] = torch.stack(batch[k], dim=0)
        return batch
    
    def sample_robot_embedding(self):
        idx = np.random.randint(0, len(self.data['robot_embedding']))
        return self.data['robot_embedding'][idx]
    
    def __len__(self):
        return len(self.data[self.keys[0]]) if self.keys else 0



def interleave_loaders(loaders):
    """Round-robin batches across loaders until all are exhausted, so one epoch
    covers every per-task demo buffer without mixing tasks inside a batch."""
    if len(loaders) == 1:
        yield from loaders[0]
        return
    iterators = [iter(loader) for loader in loaders]
    while iterators:
        for iterator in list(iterators):
            try:
                yield next(iterator)
            except StopIteration:
                iterators.remove(iterator)
