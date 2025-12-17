# -*- coding: utf-8 -*-
"""
Created on Fri Aug 12 15:28:21 2022

@author: Maryam
"""

from AoI_Env import Environment
import time
import math
import torch
import os
import scipy.io
import numpy as np
import matplotlib.pyplot as plt
from local_critic import Agent
from global_critic import Global_Critic
from Classes.buffer import ReplayBuffer
os.environ["KMP_DUPLICATE_LIB_OK"]="TRUE"

np.random.seed(1378)
start = time.time()
#%% ________________Params____________________
number_user = 20                      # Total number of user
size_uav = 4
number_uav = 4                        # Total number of UAV-BSs 
number_node_fog = 1  
number_subchannel = 10                # Total number of sub-channels, 2 per UAV and each sub supports 2 users
number_task = 5
number_subchannel_uav = 10            # Total number of UAV-UAV subchannels
user_per_sub = 2                      # number of user in each subchannel
z_max = 100                           # limitation of area in z
z_max_fog = 200
x_max = 200                           # limitation of area in x
y_max = 200                           # limitation of area in y
max_uav_power = 0.5
task_size = 1e6                       
max_velocity = 20                     
avg_bandwidth = (2*1e5)/number_subchannel
bandwidths_per_user = np.random.uniform(low=avg_bandwidth*0.8, high=avg_bandwidth*1.2, size=number_user)
bandwith_fog = 5*1e5
time_slot = 1
sigma_noise = 10e-15
cpu = 200                             # required cpu per bit 
cpu_h = 500
cpu_max = 1*1e8                       # Maximum cpu UAV-BS
cpu_max_fog = 0.1* 1e9                # Maximum cpu HAP
alf = 3
warpi = 1
ric_k = 3                             # Rician factor
lambda_l = .001                       #  wavelength

# --- MODIFIED: Create arrays for per-user parameters ---
# Each of the 20 users will now have a unique max power and movement speed
max_powers_per_user = np.random.uniform(low=0.1, high=0.2, size=number_user)
max_steps_per_user = np.random.uniform(low=3.0, high=7.0, size=number_user)

n_2 = number_user*number_task 
n_3 = number_uav*number_user *number_task

memory_size = 50000
gamma = 0.99
alpha = 0.0000001
beta = 0.0000001
tau = 0.005
update_actor_interval = 2
noise = 0
C_fc1_dims = 512
C_fc2_dims = 256
C_fc3_dims = 128

l_c1_dims = 256
l_c2_dims = 128

A_fc1_dims = 512
A_fc2_dims = 256
#%% _____ Learning params________
n_episode = 200
n_step_per_episode = 200
Tf = 50000
n_episode_test = 20                   # test episodes
batch_size = 8
#%% _____ Federated Learning ______
Omega = 0.2
FDR = 0 #0 for MADDPG 1 for FL
#%%
IS_TRAIN = 1
IS_TEST = 1 - IS_TRAIN
label = 'marl_model'
UAV_loc_plot = []
User_loc_plot = []
Rem_Task_hap = []
Ini_task = []
Rem_task_uav =[]
Age_mem = []
Cpu_usage = []
User_has_task= []
Flag_task1 = []
Flag_task2 = []
Flag_system_mem = []
Age_system_mem = []
Cpu_fog_usage = []

#%%
n_input_uav = number_user*2+2*n_3+5*n_2+number_uav*3+2*number_user
n_input_fog = number_uav*3+6*n_2+n_3+2*number_user
n_input = max(n_input_uav, n_input_fog)
n_output_uav = 3 + number_user * number_subchannel + number_user + number_user * number_task
n_output_fog = number_uav*number_user + number_user * number_task 
n_output = max(n_output_uav, n_output_fog)

# --- MODIFIED: Pass the new per-user parameter arrays to the Environment ---
env = Environment(number_user, number_uav, number_subchannel, number_task, number_node_fog, \
                  size_uav, x_max, y_max, z_max, z_max_fog, max_steps_per_user, max_powers_per_user, bandwidths_per_user,\
                  bandwith_fog, time_slot, user_per_sub, sigma_noise, task_size, cpu, cpu_h, cpu_max, cpu_max_fog)
    
record_reward_ = np.zeros([n_episode, number_uav + number_node_fog], dtype=np.float16)
new_rew = np.zeros(n_step_per_episode)
new_rew2 = np.zeros(n_episode)
#%%
agents = []
bb = 1 
for id_agent in range(number_uav + number_node_fog):
    
    if id_agent == 0:
        
        print("Initializing agent HAPS", id_agent + 1)
        agent = Agent(alpha, beta, n_input, tau, n_output, gamma, l_c1_dims, l_c2_dims,
                      A_fc1_dims, A_fc2_dims, batch_size, number_uav+number_node_fog, id_agent, noise)
        
    else:
        print("Initializing agent UAV", id_agent)
        agent = Agent(alpha, beta, n_input, tau, n_output, gamma, l_c1_dims, l_c2_dims,
                      A_fc1_dims, A_fc2_dims, batch_size, number_uav+number_node_fog, id_agent, noise)
        
    agents.append(agent)
    
memory = ReplayBuffer(memory_size, n_input, n_output, number_uav+number_node_fog)  
memory_uav = ReplayBuffer(memory_size, n_input_uav, n_output_uav, number_uav)
memory_fog = ReplayBuffer(memory_size, n_input_fog, n_output_fog, number_node_fog)
global_agent = Global_Critic(beta, n_input, tau, n_output, gamma, C_fc1_dims, C_fc2_dims, C_fc3_dims, batch_size, number_uav+number_node_fog, update_actor_interval, noise)    
global_agent_fog = Global_Critic(beta, n_input_fog, tau, n_output_fog, gamma, C_fc1_dims, C_fc2_dims, C_fc3_dims, batch_size, number_node_fog, update_actor_interval, noise)
#%%
def federated_learning(nets, fl_discount):
    # federated learning: aggregation phase at each agent
    omega_mat = np.full([number_uav+number_node_fog, number_uav+number_node_fog], (1 - fl_discount) / (number_uav+number_node_fog - 1)) - np.diag(
        np.ones(number_uav+number_node_fog) * (1 - fl_discount) / (number_uav+number_node_fog - 1)) \
              + np.diag(np.ones(number_uav+number_node_fog) * fl_discount)
              
    actor_net_labels = list(dict(nets[1].actor.named_parameters())) # to acquire the labels of actor networks
    critic_net_labels = list(dict(nets[1].critic.named_parameters())) # to acquire the labels of critic networks
    
    # Actor networks aggregation
    T_actor_nets = []
    
    for i in range(number_uav+number_node_fog):
        T_actor_nets.append(list(dict(nets[i].actor.named_parameters()).values()))
    T_actor_nets_copy = T_actor_nets.copy()  
    
    for j in range(number_uav+number_node_fog):
        for i in range(len(actor_net_labels)):
            T_actor_nets_copy[j][i] = T_actor_nets_copy[j][i].detach()
            
    agents_actor_weights = np.transpose(np.array(T_actor_nets_copy, dtype=object))
    FL_actor_aggregation = np.dot(agents_actor_weights, omega_mat)

    for i in range(number_uav+number_node_fog):
        nets[i].actor.load_state_dict(dict(zip(actor_net_labels, list(FL_actor_aggregation[:,i]))))
        
    #Critic networks aggregation
    T_critic_nets = []
    for i in range(number_uav+number_node_fog):
        T_critic_nets.append(list(dict(nets[i].critic.named_parameters()).values()))
        
    T_critic_nets_copy = T_critic_nets.copy()
    
    for j in range(number_uav+number_node_fog):
        for i in range(len(critic_net_labels)):
            T_critic_nets_copy[j][i] = T_critic_nets_copy[j][i].detach()
            
    agents_critic_weights = np.transpose(np.array(T_critic_nets_copy, dtype=object))
    FL_critic_aggregation = np.dot(agents_critic_weights, omega_mat)

    for i in range(number_uav+number_node_fog):
        nets[i].critic.load_state_dict(dict(zip(critic_net_labels, list(FL_critic_aggregation[:,i]))))
    # update the target networks either
    for i in range(number_uav+number_node_fog):
        nets[i].update_network_parameters()

#%%
bb = 1
mem_reward=[]
mem_reward_ep = np.zeros([n_episode, n_step_per_episode])
mem_reward_ep2 = []

for episode in  range(n_episode):
    ep_reward = 0
    obs, obs_norm = env.start_point()
    mem_rem_haps = []
    done = False
    Explore = 10000.
    epsilon = 1
    record_reward = np.zeros([number_uav+number_node_fog, n_step_per_episode], dtype=np.float16)
    
    for i_step in range(n_step_per_episode):
        if FDR == 1 and i_step>0:
            federated_learning(agents, Omega)
        epsilon -= 1 / Explore
        state_new_all = []
        action_all = []
        
        for j in range(number_node_fog + number_uav):
                
                action = np.clip(agents[j].choose_action(obs_norm[j]), -1, 1)
                n_noise = np.random.normal(0, bb, n_output)
                bb = bb * 0.994
                action += n_noise    
                action = np.clip(action, -1, 1)
                action_all.append(action)
                
        new_states, rewards, new_states_norm = env.step(action_all, obs, i_step, mem_rem_haps) 
        
        #____ state memorization ____
        User_loc_plot.append(new_states[1][0:number_user*2].reshape(number_user, 2))
        Cpu_usage.append(new_states[1][number_user*2:number_user*2+n_3].reshape(number_uav, number_user, number_task))
        Ini_task.append(new_states[1][number_user*2+n_3:number_user*2+n_3+n_2].reshape(number_user, number_task))
        UAV_loc_plot.append(new_states[0][0:number_uav*3].reshape(number_uav, 3))
        counter1 = number_user*2+n_3+n_2+number_uav*3
        User_has_task.append(new_states[1][counter1:counter1+n_2].reshape(number_user, number_task)) 
        Age_mem.append(new_states[1][counter1+n_2:counter1+2*n_2].reshape(number_user, number_task))
        Rem_task_uav.append(new_states[1][counter1+2*n_2:counter1+2*n_2+n_3].reshape(number_uav, number_user, number_task))
        Flag_task1.append(new_states[1][counter1+2*n_2+n_3:counter1+3*n_2+n_3].reshape(number_user, number_task))
        Flag_task2.append(new_states[1][counter1+3*n_2+n_3:counter1+4*n_2+n_3].reshape(number_user, number_task))
        counter1_2 = number_uav*3+4*n_2+n_3
        Age_system_mem.append(new_states[0][counter1_2:counter1_2+number_user].reshape(number_user))
        Flag_system_mem.append(new_states[0][counter1_2+number_user:counter1_2+2*number_user].reshape(number_user))
        counter2 = number_uav*3+4*n_2+n_3+2*number_user
        Cpu_fog_usage.append(new_states[0][counter2:counter2+n_2].reshape(number_user, number_task))
        Rem_Task_hap.append(new_states[0][counter2+n_2:counter2+2*n_2].reshape(number_user, number_task))
        
        mem_rem_haps.append(new_states[1][2*number_user+3*n_2+n_3+number_uav*3:2*number_user+3*n_2
                                     +2*n_3+number_uav*3].reshape(number_uav, number_user, number_task))
        
        for i in range(number_uav+number_node_fog):
            record_reward[i, i_step] = np.mean(rewards)
            
        reward_ = np.sum(record_reward[:, i_step])
        global_reward = reward_
        mem_reward.append(reward_/(number_uav+number_node_fog))
            
        mem_reward_ep[episode, i_step] = reward_
            
        if i_step == n_step_per_episode - 1: 
            done = True
        memory.store_transition(np.asarray(obs_norm).flatten(), np.asarray(action_all).flatten(),
                                global_reward, record_reward[:, i_step], np.asarray(new_states_norm).flatten(), done)
        
        if memory.mem_cntr >= batch_size:
            states, actions, rewards_g, rewards_l, states_, dones = memory.sample_buffer(batch_size)
            global_agent.global_learn(agents, states, actions, rewards_g, rewards_l, states_, dones)
        
        obs = new_states
        print("-----------------------------------")
        print('Episode:', episode)
        print('iteration:', i_step)
        print('agents rewards :\n', reward_/(number_uav+number_node_fog))

    mem_reward_ep2.append(mem_reward)    
    record_reward_[episode, :] = np.mean(record_reward, axis=1)

# --- Save all relevant data arrays to .mat files ---
print("\nSimulation finished. Converting all data arrays to .mat files...")

# Save the state-action pairs from the replay buffer for supervised learning
scipy.io.savemat('state_action_data.mat', 
                 {'states': memory.state_memory[:memory.mem_cntr],
                  'actions': memory.action_memory[:memory.mem_cntr]})

# Convert other memory arrays
User_loc_plot = np.array(User_loc_plot)
Cpu_usage = np.array(Cpu_usage)
Ini_task = np.array(Ini_task)
UAV_loc_plot = np.array(UAV_loc_plot)
User_has_task = np.array(User_has_task)
Age_mem = np.array(Age_mem)
Rem_task_uav = np.array(Rem_task_uav)
Flag_task1 = np.array(Flag_task1)
Flag_task2 = np.array(Flag_task2)
Age_system_mem = np.array(Age_system_mem)
Flag_system_mem = np.array(Flag_system_mem)
Cpu_fog_usage = np.array(Cpu_fog_usage)
Rem_Task_hap = np.array(Rem_Task_hap)
mem2_reward = np.array(mem_reward)

# Save each array to a separate .mat file
scipy.io.savemat('UAV_loc_plot.mat', {'UAV_loc_plot': UAV_loc_plot})
scipy.io.savemat('User_loc_plot.mat', {'User_loc_plot': User_loc_plot})
scipy.io.savemat('Age_mem.mat', {'Age_mem': Age_mem})
scipy.io.savemat('Cpu_usage.mat', {'Cpu_usage': Cpu_usage})
# Add more save commands for any other arrays you want to analyze
# e.g., scipy.io.savemat('Rewards.mat', {'Rewards': mem2_reward})

print("...All files saved.")

end = time.time()
print("simulation took this much time ... ", end - start)