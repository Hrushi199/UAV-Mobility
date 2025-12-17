# -*- coding: utf-8 -*-
"""
Created on Sat Aug 27 15:10:23 2022

@author: Maryam Ansarifard
"""
import numpy as np
import random
import math
import time
from scipy.stats import rayleigh 
from scipy.stats import rice
np.random.seed(1378)

class Environment:
    
    def __init__(self, number_user, number_uav, number_subchannel, number_task, number_node_fog, \
                 size_uav, x_max, y_max, z_max, z_max_fog, max_steps, max_user_powers,\
                     bandwidths, bandwith_fog, time_slot, user_per_sub, sigma_noise, task_size, cpu, cpu_h, cpu_max, cpu_max_fog):
        
        self.number_user = number_user
        self.number_uav = number_uav
        self.number_subchannel = number_subchannel
        self.number_subchannel_uav = 10
        self.max_step = 5 # Default step size for UAV boundary checks
        self.number_task = number_task
        self.number_node_fog = number_node_fog
        self.size_uav = size_uav
        self.user_per_sub = user_per_sub
        self.task_size = task_size
        self.cpu = cpu
        self.cpu_h = cpu_h
        self.cpu_max = cpu_max
        self.cpu_max_fog = cpu_max_fog
        self.sigma_noise = sigma_noise
        self.x_max = x_max
        self.y_max = y_max
        self.z_max = z_max
        self.z_max_fog = z_max_fog
        # MODIFIED: Changed from single values to arrays for per-user settings
        self.max_steps = max_steps
        self.max_user_powers = max_user_powers
        self.time_slot = time_slot
        self.max_velocity = 20 # Kept global max_velocity for UAVs
        self.bandwidths = bandwidths
        self.bandwith_fog = bandwith_fog
        self.n_2 = self.number_user * self.number_task
        self.n_3 = self.number_uav * self.number_user * self.number_task
        self.n_input_uav = self.number_user*2+2*self.n_3+5*self.n_2+self.number_uav*3+2*self.number_user
        self.n_input_fog = self.number_uav*3+6*self.n_2+self.n_3+2*self.number_user
        self.n_input = max(self.n_input_uav, self.n_input_fog)
        self.n_output_uav = 3 + self.number_user * self.number_subchannel + self.number_user + self.number_user * self.number_task
        self.n_output_fog = self.number_uav*self.number_user + self.number_user * self.number_task 
        self.n_output = max(self.n_output_uav, self.n_output_fog)
        
    def user_initial_loc(self):    
        user_ini_loc = np.zeros([self.number_user, 2])
        for u in range(self.number_user):

            user_ini_loc[u, 0] = np.round(np.random.rand()*self.x_max)
            user_ini_loc[u, 1] = np.round(np.random.rand()*self.y_max)
        
        return user_ini_loc
    
    def uav_initial_loc(self):  # number of uavs

            uav_ini_loc = np.zeros([self.number_uav, 3], dtype=float)
            for uav in range(self.number_uav):          
                x_uav = np.fix( self.x_max * np.random.rand() )
                y_uav = np.fix( self.y_max * np.random.rand() )
                z_uav = np.fix( self.z_max * np.random.rand() )
                uav_ini_loc[uav, 0] = x_uav
                uav_ini_loc[uav, 1] = y_uav
                uav_ini_loc[uav, 2] = z_uav
                
            return uav_ini_loc
        
    def fog_loc(self):
        
        fog_loc = np.zeros([self.number_node_fog, 3], dtype=float)
        
        for i in range(self.number_node_fog):
            x_fog = np.fix( self.x_max * np.random.rand() )
            y_fog = np.fix( self.y_max * np.random.rand() )
            z_fog = np.fix( self.z_max_fog * np.random.rand() )
            fog_loc[i, 0] = x_fog
            fog_loc[i, 1] = y_fog
            fog_loc[i, 2] = z_fog
            
        return fog_loc
    
    def user_movement(self, user_loc1):
        user_loc = np.zeros([self.number_user, 2], dtype=float) 
        for i in range(self.number_user):
            # MODIFIED: Use the individual max_step for each user
            user_loc[i, 0:2] = user_loc1[i, 0:2] + (2 * np.random.randn(1, 2) - .1) * self.max_steps[i]
            
            if user_loc[i, 0] > self.x_max:
                user_loc[i, 0] = user_loc[i, 0] - self.max_steps[i]
            elif  user_loc[i, 0] < 0:
                user_loc[i, 0] = user_loc[i, 0] + self.max_steps[i]
                
            if user_loc[i, 1] > self.y_max:
                user_loc[i, 1] = user_loc[i, 1] - self.max_steps[i]
            elif  user_loc[i, 1] < 0:
                user_loc[i, 1] = user_loc[i, 1] + self.max_steps[i]
                
        return user_loc
    #__________ Random task generator for users___________
    def uav_trajectory(self, uav_loc, uav_v, t_du):   # location of uav, velocity of uav, time duration

        uav_loc_ = np.zeros([self.number_uav, 3], dtype=float)
        uav_loc_ = uav_loc + uav_v * t_du
        for i in range(self.number_uav):
            if uav_loc_[i, 0] > self.x_max:
                
                uav_loc_[i, 0] = uav_loc_[i, 0] - max(self.max_step, uav_v[i, 0])
                
            elif  uav_loc_[i, 0] < 0:
                
                uav_loc_[i, 0] = uav_loc_[i, 0] + self.max_step
                
            if uav_loc_[i, 1] > self.y_max:
                
                uav_loc_[i, 1] = uav_loc_[i, 1] - self.max_step
                
            elif  uav_loc_[i, 1] < 0:
                
                uav_loc_[i, 1] = uav_loc_[i, 1] + self.max_step
                
            if uav_loc_[i, 2] > self.z_max:
                
                uav_loc_[i, 2] = uav_loc_[i, 2] - self.max_step
                
            elif  uav_loc_[i, 2] <= 50:
                
                uav_loc_[i, 2] = uav_loc_[i, 2] + self.max_step
                
        for i in range(self.number_uav):
            if uav_loc_[i, 2] <= 50:
                uav_loc_[i, 2] = 50  
        
        return uav_loc_
         
    def first_task_generator(self, user_has_task, flag_task, flag_task2): # To generate task in user side 
        user_check = np.zeros(self.number_user)
        user_check2 = np.zeros(self.number_user)
        flag_check = np.zeros([self.number_user, self.number_task])
        flag_check2 = np.zeros([self.number_user, self.number_task])
        
        for i in range(self.number_user):
            for k in range(self.number_task-1, -1, -1):
                if flag_task[i, k]==1 and user_check[i]==0: 
                    user_check[i] = 1
                    if not k==0:
                        flag_check[i, 0:k] = 1
                
        for i in range(self.number_user):
            for k in range(self.number_task-1, -1, -1):
                if flag_task2[i, k]==1 and flag_task[i, k]==0: 
                    
                    if not k==0:
                        flag_check2[i, 0:k] = 1
                          
                        
        for j in range(self.number_user):
            for k in range(self.number_task):
                if user_check2[j]==0:
                    if flag_task[j, k]==1 or flag_task2[j, k]==1:
                        if flag_check[j, k]==0 and flag_check2[j, k]==0:
                            user_has_task[j, k] = 0
                            user_check2[j] = 1
                            if not k==self.number_task-1:
                                user_has_task[j, k+1] = 1
                                # m = random.random()
                                # if m >= 0.5:
                                    #user_has_task[j, k+1] = 1
                 
        return user_has_task
    
    #_____________ Channel deffinition ___________     
    def channel (self, user_loc, uav_loc, fog_loc):
        
        self.user_loc = user_loc
        self.uav_loc = uav_loc
        d_uav_user = np.zeros([self.number_uav, self.number_user])
        # d_uav_uav = np.zeros([self.number_uav, self.number_uav])
        d_uav_fog = np.zeros([self.number_uav, self.number_node_fog])
        path_loss_uav_user = np.zeros([self.number_uav, self.number_user])
        # path_loss_uav_uav = np.zeros([self.number_uav, self.number_uav])
        path_loss_uav_fog = np.zeros([self.number_uav, self.number_node_fog])
        
        ray_pr = np.zeros([self.number_uav, self.number_user, self.number_subchannel])
        ray_h = rayleigh.rvs(ray_pr)
        ray_p = np.zeros([self.number_uav, self.number_user, self.number_subchannel])
        channel_uav_user = np.zeros([self.number_uav, self.number_user, self.number_subchannel], dtype=complex)
        warpi = 1
        alf = 3
        for uav in range(self.number_uav):
            for user in range(self.number_user):
                
                dx = self.user_loc[user, 0]-self.uav_loc[uav, 0]
                dy = self.user_loc[user, 1]-self.uav_loc[uav, 1]
                dz = self.uav_loc[uav, 2]
                d_uav_user[uav, user] = np.sqrt((dx) ** 2 + (dy)**2 + (dz) ** 2)
                dis = (d_uav_user[uav, user]) ** (-alf)
                path_loss_uav_user[uav, user] = warpi * dis
                
                for k in range(self.number_subchannel):
                    
                    ray_p[uav, user, k] = ray_h[uav, user, k] * dis #* (np.random.randn()*0.5 + 1)# uncertainty 
                    channel_uav_user[uav, user, k] = ray_p[uav, user, k]
                    
        ric_pr = np.zeros([self.number_uav, self.number_node_fog, self.number_subchannel_uav])
        ric_h = rice.rvs(ric_pr) #        ric_h = rice.rvs(0.775, ric_pr)
        ric_p = np.zeros([self.number_uav, self.number_node_fog, self.number_subchannel_uav])
        channel_uav_fog = np.zeros([self.number_uav, self.number_node_fog, self.number_subchannel_uav], dtype=complex)
                
        for i in range(self.number_uav):
            for j in range(self.number_node_fog):
                
                dx = uav_loc[i, 0] - fog_loc[j, 0]
                dy = uav_loc[i, 1] - fog_loc[j, 1]
                dz = uav_loc[i, 2] - fog_loc[j, 2]
                d_uav_fog[i, j] = np.sqrt((dx) ** 2 + (dy)**2 + (dz) ** 2) 
                dis = (d_uav_fog[i, j]) ** (-alf)
                path_loss_uav_fog[i, j] = warpi * dis 
                
                for k in range(self.number_subchannel_uav):
                    ric_p[i, j, k] = ric_h[i, j, k]
                    channel_uav_fog[i, j, k] = ric_p[i, j, k]
       
        return channel_uav_user, channel_uav_fog, d_uav_user 
        
                
    #___________ intra-cell interferences ___________
    def intra_interference(self, p_user, channel_user, ch_assignment):
        
        intra_int = np.zeros(channel_user.shape)
        i = 0
        done = 1
        while done:
            for jj in range(self.number_user):
                for j in range(self.number_user):
                    if not j==jj:
                       for k in range(self.number_subchannel):
                        
                            intra_int[i, jj, k] +=( p_user[i, j, k] *ch_assignment [i, j, k] \
                                                   * ch_assignment [i, jj, k] * abs(channel_user[i, jj, k]))            
            i += 1
            if not i < (self.number_uav):
                done = 0
        return intra_int  
    #___________ inter-cell interferences ___________
         
    def inter_interference(self, p_user, channel_user, ch_assignment):
        
        inter_int = np.zeros(channel_user.shape)
        i = 0
        m = 0
        for m in range(self.number_uav):    
            for i in range(self.number_uav):
                if not m==i:
                    for jj in range(self.number_user):
                        for j in range(self.number_user):
                            for k in range(self.number_subchannel):
                                for kk in range(self.number_subchannel):
                                    if not ch_assignment[m, jj, k]==ch_assignment[i, jj, kk]:
                                
                                        inter_int[m, jj, k] +=(p_user[m, j, kk] * ch_assignment [m, j, kk]\
                                                                 * ch_assignment [i, jj, k] \
                                                                     * abs(channel_user[i, jj, k]))            
                                        
        return inter_int
    
    #_____________ user data rate ______________
    def user_rate(self, p_user, channel_user, ch_assignment, intra_int, inter_int):
        user_rate = np.zeros(ch_assignment.shape)
        pwr_assignment =  p_user * ch_assignment

    # Reshape bandwidths array to (1, num_users, 1) to allow broadcasting
        bw_reshaped = self.bandwidths.reshape(1, -1, 1)

       # This is the corrected line
        user_rate = bw_reshaped * np.log2(1+ np.divide(pwr_assignment * abs(channel_user), \
                                                 intra_int + inter_int + ((np.mean(self.bandwidths) * self.number_subchannel) * self.sigma_noise)))# Note: Noise term may need adjustment

        return user_rate
    #_____________ uav data rate _____________    
    def uav_rate(self, p_uav, channel_uav, ch_uav_assignment):
        pwr_assignment =  p_uav * ch_uav_assignment
        uav_rate = self.bandwidth * np.log2(1+ np.divide(pwr_assignment * abs(channel_uav),\
                                                         (self.bandwidth * self.sigma_noise)))
         
        return uav_rate   
     #_____________ uav-fog data rate _____________    
    def uav_fog_rate(self, bw_assignment): #channel_fog, p_uav, bandwidth_fog
        spectral_eff = 1
        uav_fog_rate = spectral_eff * bw_assignment
        # pwr_assignment =  p_uav * ch_fog_assignment
        # uav_fog_rate = bandwidth_fog * np.log2(1+ np.divide(pwr_assignment * abs(channel_fog)**2, (bandwidth_fog * self.sigma_noise)))
         
        return uav_fog_rate
    
    
    def age_one(self, user_rate, ch_assignment, age, cpu_allocation, cpu_usage_slot,\
                cpu_usage, cpu_fog_usage, user_has_task, ini_task, rem_task_uav, rem_task_hap, flag_task,\
                    age_check, flag_task2, Flag_first):
        flag_task_ = flag_task.copy()
        flag_task2_ = flag_task2.copy()
        ini_task_ = ini_task.copy()
        ch_assignment = sum(ch_assignment.T).T
        
        #if not Flag_first==1:
        j_was_accepted_by_i = np.zeros([self.number_uav, self.number_user])
        j_not_accepted_at_all = np.zeros(self.number_user)
        t_pdone_task = np.zeros([self.number_user, self.number_task])
        task_received = np.zeros([self.number_user, self.number_task])
        
        for i in range(self.number_uav):
            for j in range(self.number_user):
                for k in range(self.number_task):
                        
                    if np.sum(ch_assignment[:, j]) == 0 and user_has_task[j, k] == 1\
                        and not j_was_accepted_by_i[i, j]==1 and not j_not_accepted_at_all[j]==1 \
                            and ini_task_[j, k]!=0:
                        
                        age[j, k] += 1
                        j_not_accepted_at_all[j] = 1
                        
                        if np.sum(rem_task_uav[:, j, k])!=0 or np.sum(rem_task_hap[j, k])!=0:
                            
                            age_check[j, k] = 1
                            
                    if ch_assignment[i, j] == 1 and user_has_task[j, k] == 1:
                        
                        if user_rate[i, j]!=0:
                            age[j, k] += 1
                            
                        j_was_accepted_by_i[i, j] = 1
                        if user_rate[i, j]!=0 and ini_task_[j, k]!=0: 
                            t_pdone_task[j, k] = ini_task_[j, k] / (user_rate[i, j] + 0.000000001)
                            ini_task_[j, k] = ini_task_[j, k] - user_rate[i, j]
                        
                        if math.isclose(np.sum(cpu_usage[:, j, k])+ np.sum(cpu_fog_usage[j, k]), \
                                        self.task_size, rel_tol=1e-5)==False:
                            
                            if np.sum(rem_task_uav[:, j, k])!=0 or np.sum(rem_task_hap[j, k])!=0:
                                
                                age_check[j, k] = 1
                                
                        if t_pdone_task[j, k] <= 1:
                            
                            task_received[j, k] = 1
                                  
                    if math.isclose(np.sum(cpu_usage[:, j, k]), self.task_size, rel_tol=1e-5)==True \
                        and task_received[j, k] ==1:
                        flag_task_[j, k] = 1
                        ini_task_[j, k] = 0
                    
                    if math.isclose(np.sum(cpu_usage[:, j, k])+np.sum(cpu_fog_usage[j, k]), \
                                    self.task_size, rel_tol=1e-5)==True and flag_task2_[j, k]==0:    
                        flag_task_[j, k] = 1    
        age_one = age                  
        return age_one, cpu_usage, ini_task_, flag_task_, age_check
                         
    def age_two(self, age_one, uav_fog_rate, cpu_usage, cpu_fog_usage, cpu_fog_usage_slot,\
                cpu_fog_allocation, rem_task_uav, user_has_task, flag_task, flag_task2, rem_task_hap,\
                    age_check, Flag_first2):
        
        flag_task_ = flag_task.copy()
        flag_task2_ = flag_task2.copy()
        task_checked2 = np.zeros([self.number_user, self.number_task])
        user_ck_once = np.zeros(self.number_user)
        
        
        for j in range(self.number_user):
            for k in range(self.number_task):
                if (flag_task2_[j, k]+flag_task_[j, k])==0 and task_checked2[j, k]==0 and user_ck_once[j]==0:
            
                    if math.isclose(np.sum(cpu_usage[:, j, k]) + np.sum(cpu_fog_usage[j, k]),
                                    self.task_size, rel_tol=1e-5)==True: 
                            
                        flag_task2_[j, k] = 1
                        
                    if rem_task_hap[j, k]!=0:
                            
                        if math.isclose(np.sum(cpu_usage[:, j, k]) + np.sum(cpu_fog_usage[j, k]), 
                                        self.task_size, rel_tol=1e-5)==False and age_check[j, k]==0: 
                            
                            age_one[j, k] += 1
                            task_checked2[j, k] = 1
                            user_ck_once[j] = 1   
                        
        age_two =  age_one  
        return  age_two, cpu_fog_usage, flag_task2_         
     
    def start_point(self):    
        
        first_states = []
        first_states_norm = []
        loc_user = self.user_initial_loc()
        cpu_usage = np.zeros([self.number_uav, self.number_user, self.number_task])
        ini_task = self.task_size * np.ones([self.number_user, self.number_task])
        
        # --- 1. Get initial locations (randomly) ---
        loc_uav = self.uav_initial_loc()

        # --- 2. FORCE OVERWRITE: Make UAV 4 (index 3) identical to UAV 1 (index 0) ---
        # This ensures they start at the exact same spot, ignoring whatever random
        # values were generated for UAV 4.
        loc_uav[3, :] = loc_uav[0, :] 
        # ---------------------------------------------------------------------------

        user_has_task = np.zeros(ini_task.shape)
        user_has_task[:, 0] = 1
        age = np.zeros(ini_task.shape)
        rem_task_uav = np.zeros(cpu_usage.shape)
        flag_task = np.zeros(ini_task.shape)
        flag_task2 = np.zeros(ini_task.shape)
        age_system = 50 * np.ones(self.number_user)
        flag_system = np.zeros(self.number_user)
        cpu_fog_usage = np.zeros(ini_task.shape)
        rem_task_hap = np.zeros(ini_task.shape)

        # Combine everything into the state vector
        all_first_states = np.concatenate((np.reshape(loc_user, -1), np.reshape(cpu_usage, -1), 
                                np.reshape(ini_task, -1), np.reshape(loc_uav, -1),
                                np.reshape(user_has_task, -1), np.reshape(age, -1),
                                np.reshape(rem_task_uav, -1), np.reshape(flag_task, -1), 
                                np.reshape(flag_task2, -1), np.reshape(age_system, -1),
                                np.reshape(flag_system, -1), np.reshape(cpu_fog_usage, -1),\
                                np.reshape(rem_task_hap, -1)), axis = 0)
            
        all_first_states_normalized = all_first_states/max(all_first_states)
        
        state_uav = np.zeros(self.n_input)
        state_uav_norm = np.zeros(self.n_input)
        
        # Calculate indices
        c1 = self.number_user*2 + self.number_uav*3 + 5*self.n_2 + 2*self.n_3 + 2*self.number_user
        c2 = self.number_user*2 + self.n_3 + self.n_2
        c3 = c2 + self.number_uav*3 + 6*self.n_2 + self.n_3 + 2*self.number_user
        
        state_uav[0: c1] = all_first_states[0: c1]
        state_uav_norm[0: c1] = all_first_states_normalized[0:c1]
        state_fog = np.zeros(self.n_input)
        state_fog_norm = np.zeros(self.n_input)
        state_fog[0:self.number_uav*3+6*self.n_2+self.n_3+2*self.number_user] = all_first_states[c2: c3]
        state_fog_norm[0:self.number_uav*3+6*self.n_2+self.n_3+2*self.number_user] = all_first_states_normalized[c2: c3]
        
        for i in range(self.number_node_fog + self.number_uav):
            if i==0:
                first_states.append(state_fog)
                first_states_norm.append(state_fog_norm)
            else:
                first_states.append(state_uav)
                first_states_norm.append(state_uav_norm)
                
        return  first_states, first_states_norm
    
    
    def step(self, actions, old_states, i_step, mem_rem_haps):
        
        action_all = []
        action_all_training = np.zeros([self.number_uav, self.n_output_uav], dtype=float)
        action_all_training_fog = np.zeros([self.number_node_fog, self.n_output_fog], dtype=float) 
        for i in range(self.number_node_fog + self.number_uav):
            
            if i==0:
                j = self.number_uav*self.number_user + self.number_user*self.number_task
                action_all_training_fog[i, 0:self.number_uav*self.number_user] = (np.clip(((actions[i][0:self.number_uav*self.number_user]+1)/2) * self.bandwith_fog, 10*1e4, self.bandwith_fog)) # 10*1e4
                action_all_training_fog[i, self.number_uav*self.number_user:j] = (np.clip(((actions[i][self.number_uav*self.number_user:j]+1)/2) * np.round(self.cpu_max_fog/self.cpu_h), 1e5, np.round(self.cpu_max_fog/self.cpu_h)))
                
                a1 = np.zeros(self.n_output)
                a1[0:self.n_output_fog] = actions[i][0:self.n_output_fog]
                action_all.append(a1)
            else:
                jj = 0
                action_all_training[i-1, 0:3] = (actions[i][jj:jj+3])* self.max_velocity  # velocity of uav at each direction
                action_all_training[i-1, 3:3+self.number_user*self.number_subchannel] = actions[i][jj+3:jj+3+self.number_user*self.number_subchannel]
                
                # MODIFIED: Apply power scaling on a per-user basis
                power_start_index = jj+3+self.number_user*self.number_subchannel
                power_end_index = power_start_index + self.number_user
                
                # First, scale agent's actions from [-1, 1] to [0, 1]
                raw_power_actions = (actions[i][power_start_index:power_end_index] + 1) / 2
                
                # Scale each user's power action by their individual max power
                scaled_powers = raw_power_actions * self.max_user_powers
                
                # Clip the power to be within the allowed range for each user
                clipped_powers = np.clip(scaled_powers, 0.08, self.max_user_powers)
                
                action_all_training[i-1, power_start_index:power_end_index] = clipped_powers
                
                action_all_training[i-1, 3+self.number_user*self.number_subchannel+self.number_user:3+self.number_user*self.number_subchannel+self.number_user+self.number_user*self.number_task] = \
                    (np.clip(((actions[i][jj+3+self.number_user*self.number_subchannel+self.number_user:jj+3+self.number_user*self.number_subchannel+self.number_user+self.number_user*self.number_task]+1)/2)\
                                * self.cpu_max/self.cpu, 1e4, self.cpu_max/self.cpu))
                action_all.append(actions[i])   
                
        uav_action = action_all_training.copy()
        fog_action = action_all_training_fog.copy()
        
        #_____ Getting old states _____
        user_loc = old_states[1][0: self.number_user*2].reshape(self.number_user, 2)
        cpu_usage = old_states[1][self.number_user*2:self.number_user*2+self.n_3].reshape(self.number_uav, self.number_user, self.number_task)
        nn1 = self.number_user*2+self.n_3
        ini_task = old_states[1][nn1:nn1+self.n_2].reshape(self.number_user, self.number_task)
        nn2 = nn1+self.n_2
        uav_loc = old_states[1][nn2:nn2+self.number_uav*3].reshape(self.number_uav, 3)
        nn3 = nn2+self.number_uav*3
        user_has_task = old_states[1][nn3:nn3+self.n_2].reshape(self.number_user, self.number_task)
        age = old_states[1][nn3+self.n_2:nn3+2*self.n_2].reshape(self.number_user, self.number_task)
        nn4 = nn3+2*self.n_2
        rem_task_uav = old_states[1][nn4:nn4+ self.n_3].reshape(self.number_uav, self.number_user, self.number_task)
        nn5 = nn4 + self.n_3
        flag_task = old_states[1][nn5:nn5+self.n_2].reshape(self.number_user, self.number_task)
        flag_task2 = old_states[1][nn5+self.n_2:nn5+2*self.n_2].reshape(self.number_user, self.number_task)
        cpu_usage_slot = np.zeros([self.number_uav, self.number_user, self.number_task])
        # if i_step!=0:
        #     cpu_usage_slot = np.zeros([self.number_uav, self.number_user, self.number_task])
        # else:
        #     cpu_usage_slot = 50 * np.ones([self.number_uav, self.number_user, self.number_task])
        
        #______ System ______
        age_system = old_states[1][nn5+2*self.n_2:nn5+2*self.n_2+self.number_user].reshape(self.number_user)
        flag_system = old_states[1][nn5+2*self.n_2+self.number_user:nn5+2*self.n_2+2*self.number_user].reshape(self.number_user)
        
        #______ HAP states ______
        nn6 = self.number_uav*3+4*self.n_2+self.n_3+2*self.number_user
        cpu_fog_usage = old_states[0][nn6:nn6+self.n_2].reshape(self.number_user, self.number_task)
        rem_task_hap = old_states[0][nn6+self.n_2:nn6+2*self.n_2].reshape(self.number_user, self.number_task)
        cpu_fog_usage_slot = np.zeros([self.number_user, self.number_task])  #**********
        # if i_step!=0:
        #     cpu_fog_usage_slot = np.zeros([self.number_user, self.number_task])
        # else:
        #     cpu_fog_usage_slot = 50* np.ones([self.number_user, self.number_task])     
        age_check = np.zeros([self.number_user, self.number_task])
        # _____ Applying actions____    
        velocity_x = uav_action[:, 0].reshape(int(self.number_uav), 1)
        velocity_y = uav_action[:, 1].reshape(int(self.number_uav), 1)
        velocity_z = uav_action[:, 2].reshape(int(self.number_uav), 1)
        channel_assignment = uav_action[:, 3:3+self.number_user*self.number_subchannel].reshape(self.number_uav, self.number_user, self.number_subchannel)
        power_assignment = uav_action[:, 3+self.number_user*self.number_subchannel:3+self.number_user*self.number_subchannel+self.number_user].reshape(self.number_uav, self.number_user)
        cpu_assignment = uav_action[:, 3+self.number_user*self.number_subchannel+self.number_user:3+self.number_user*self.number_subchannel+self.number_user+self.number_user*self.number_task].reshape(self.number_uav, self.number_user, self.number_task)
        #______ HAPS agent______
        bw_assignment = fog_action[:, 0:self.number_uav*self.number_user].reshape(self.number_uav, self.number_user)
        cpu_fog_assignment = fog_action[:, self.number_uav*self.number_user:self.number_uav*self.number_user+self.number_user*self.number_task].reshape(self.number_user, self.number_task)
        #____ UAV velocity ______
        uav_v = np.zeros([self.number_uav, 3])
        uav_v[:, 0] = velocity_x[:, 0]
        uav_v[:, 1] = velocity_y[:, 0]
        uav_v[:, 2] = velocity_z[:, 0]
        
        uav_loc_ = self.uav_trajectory(uav_loc, uav_v, self.time_slot) 
        
                
        user_loc_ = self.user_movement(user_loc) 
        user_has_task_= self.first_task_generator(user_has_task, flag_task, flag_task2)
        channel_user_, channel_fog_, dis_uav_user = self.channel(user_loc_, uav_loc_, self.fog_loc()) 
        # ____ channel_assignment_____
        ch_assignment = np.zeros([self.number_uav, self.number_user, self.number_subchannel])   #***************
        p_user =  np.zeros([self.number_uav, self.number_user, self.number_subchannel])         #****************
        
        for i in range(self.number_uav):
            for j in range(self.number_user):
                for jj in range(self.number_user):
                    if j!=jj:
                        for k in range(self.number_subchannel):
                            if not sum(flag_task[j, :])==self.number_task:
                                if np.sum(ch_assignment[:, j, :])<1 and np.sum(user_has_task_[j, :])==1:
                                    m = np.where(user_has_task_[j, :]==1)[0][0]
                                    if ini_task[j, m]!=0:
                                        if np.sum(ch_assignment[i, :, :])<self.size_uav:
                                            if np.sum(ch_assignment[:, :, k])< self.user_per_sub:
                                                if dis_uav_user[i, j]<= dis_uav_user[i, jj] and not sum(flag_task[jj, :])==self.number_task:
                                                    if channel_assignment[i, j, k]>=0:
                                                        ch_assignment[i, j, k] = 1
                                                        p_user[i, j, k] = power_assignment[i, j]
                                                else:
                                                    if channel_assignment[i, j, k]>=0:
                                                        ch_assignment[i, j, k] = 1
                                                        p_user[i, j, k] = power_assignment[i, j]
                                                
        intra_int_ = self.intra_interference(p_user, abs(channel_user_), ch_assignment)
        inter_int_ = self.inter_interference(p_user, abs(channel_user_), ch_assignment)
        user_rate_ = self.user_rate(p_user, abs(channel_user_), ch_assignment, intra_int_, inter_int_)
        
        for i in range(self.number_uav):
            for j in range(self.number_user):
                for k in range(self.number_subchannel):
                    if not user_rate_[i, j, k]<=self.task_size:
                        user_rate_[i, j, k] = self.task_size
                        
        #_________ cpu allocation _________
        cpu_allocation = np.zeros([self.number_uav, self.number_user, self.number_task])  #*********
        op = sum(ch_assignment.T).T
        user_rate2_ = sum(user_rate_.T).T
        rem_checked = np.zeros([self.number_uav, self.number_user, self.number_task])
        
        for i in range(self.number_uav):
            for j in range(self.number_user):
                for k in range(self.number_task):
                    if user_has_task_[j, k]==1:
                        user_rate2_[i, j] = min(user_rate2_[i, j], ini_task[j, k])
        rem_task_uav_ = rem_task_uav.copy()                
                                        
        for i in range(self.number_uav):
            for j in range(self.number_user):
                if not user_rate2_[i, j]==0:
                    for k in range(self.number_task):
                        
                        if user_has_task_[j, k]==1:
                            
                            if rem_checked[i, j, k]==0:
                               
                                rem_task_uav_[i, j, k] += min(user_rate2_[i, j], ini_task[j, k])
                                rem_checked[i, j, k] = 1
                            if np.sum(cpu_usage_slot[i, :, :])<=self.cpu_max/self.cpu and rem_task_uav_[i, j, k]!=0:
                                # if uav choose to process the user task of its own, from rem_task_uav uav allocate cpu
                                rem_cpu = self.cpu_max/self.cpu-np.sum(cpu_usage_slot[i, :, :])
                                cpu_allocation[i, j, k] = min(cpu_assignment[i, j, k], user_rate2_[i, j], ini_task[j, k], rem_cpu)
                                cpu_usage[i, j, k] += min(cpu_assignment[i, j, k], user_rate2_[i, j], ini_task[j, k], rem_cpu) 
                                cpu_usage_slot[i, j, k] += min(cpu_assignment[i, j, k], user_rate2_[i, j], ini_task[j, k], rem_cpu) 
                                rem_task_uav_[i, j, k] -= min(cpu_assignment[i, j, k], user_rate2_[i, j], ini_task[j, k], rem_cpu)
                                                 
        age_, cpu_usage_, ini_task_, flag_task_, age_check_ = self.age_one(user_rate2_, \
                    ch_assignment, age, cpu_allocation, cpu_usage_slot, cpu_usage, cpu_fog_usage, \
                        user_has_task_, ini_task, rem_task_uav_, rem_task_hap, flag_task, age_check, flag_task2, Flag_first=0)      
        
        rem_task_hap_ = rem_task_hap.copy()    
        flag_task2_ = flag_task2.copy()
        cpu_fog_allocation = np.zeros([self.number_user, self.number_task])
        if i_step==0:
            
            flag_task2_ = np.zeros([self.number_user, self.number_task])
            cpu_fog_usage_ = np.zeros([self.number_user, self.number_task])
            age_final = age_
        if not i_step==0:
            mem_rem = mem_rem_haps[i_step-1]
            age_final = age_

            if not np.sum(mem_rem[:])==0 or not np.sum(rem_task_hap_)==0:
                
                #_______ BW allocation fog_______
                bw_allocation = np.zeros([self.number_uav, self.number_user])
                for i in range(self.number_uav):
                    for j in range(self.number_user):
                        if not np.sum(mem_rem[i, j, :])==0:
                            bw_allocation[i, j] = bw_assignment[i, j]
                            
                uav_fog_rate_ = self.uav_fog_rate(bw_allocation)
                
                for i in range(self.number_uav):
                    for j in range(self.number_user):
                        
                        if uav_fog_rate_[i, j]>self.task_size:
                            uav_fog_rate_[i, j] = self.task_size
                            
                #_______ Cpu allocation fog______
                flag_hap_cpu = np.zeros([self.number_user, self.number_task])
                for i in range(self.number_uav):
                    for j in range(self.number_user):
                        for k in range(self.number_task):
                            
                            if not uav_fog_rate_[i, j]==0 and not mem_rem[i, j, k]==0:
                                rem_task_hap_[j, k] += min(uav_fog_rate_[i, j], mem_rem[i, j, k])
                                rem_task_uav_[i, j, k] -= min(uav_fog_rate_[i, j], mem_rem[i, j, k])
                for j in range(self.number_user):
                    for k in range(self.number_task):      
                            
                        if np.sum(cpu_fog_usage_slot[:, :])<=self.cpu_max_fog/self.cpu_h:
                            if rem_task_hap_[j, k]!=0 and (flag_task_[j, k]+flag_task2_[j, k])==0:
                                flag_hap_cpu[j, k] = 1
                                rem_cpu_h = self.cpu_max_fog/self.cpu_h - np.sum(cpu_fog_usage_slot[:, :])
                                cpu_fog_allocation[j, k] = min(cpu_fog_assignment[j, k], rem_task_hap_[j, k], rem_cpu_h)
                                cpu_fog_usage[j, k] += min(cpu_fog_assignment[j, k], rem_task_hap_[j, k], rem_cpu_h)
                                cpu_fog_usage_slot[j, k] += min(cpu_fog_assignment[j, k], rem_task_hap_[j, k], rem_cpu_h)
                                rem_task_hap_[j, k] -= cpu_fog_usage_slot[j, k]
                                
                                for i in range(self.number_uav):
                                    if rem_task_uav_[i, j, k]<=1e-5:
                                        rem_task_uav_[i, j, k] = 0
                                        
                age_final, cpu_fog_usage_, flag_task2_= self.age_two(age_,\
                            uav_fog_rate_, cpu_usage_, cpu_fog_usage, cpu_fog_usage_slot, \
                                cpu_fog_allocation, rem_task_uav_, user_has_task_, flag_task_,\
                                    flag_task2_, rem_task_hap_, age_check_, Flag_first2=0)
            else:
                flag_task2_ = flag_task2_.copy()
                cpu_fog_usage_ = cpu_fog_usage.copy()
                
        user_ch = np.zeros([self.number_user, self.number_task])
        for j in range(self.number_user):
            if flag_system[j] ==0:
                for k in range(self.number_task):
                    if sum(user_ch[j,:])==0 and (flag_task[j, k]+flag_task2[j, k])==0:
                        user_ch[j, k] = 1
                        if (flag_task_[j, k]+flag_task2_[j, k])==1:
                            age_system[j] = age_final[j, k]
                            
                            if sum(flag_task_[j, :]+flag_task2_[j, :])==self.number_task:
                                flag_system[j] = 1
                        else:
                            age_system[j] += 1
                            
        print("hap cpu", age_final)
        
        all_new_states = np.concatenate((np.reshape(user_loc_, -1), np.reshape(cpu_usage_, -1), 
                                np.reshape(ini_task_, -1), np.reshape(uav_loc_, -1),
                                np.reshape(user_has_task_, -1), np.reshape(age_final, -1),
                                np.reshape(rem_task_uav_, -1), np.reshape(flag_task_, -1), 
                                np.reshape(flag_task2_, -1), np.reshape(age_system, -1),
                                np.reshape(flag_system, -1), np.reshape(cpu_fog_usage_, -1),\
                                np.reshape(rem_task_hap_, -1)), axis = 0)
        
        all_new_states_normalized = all_new_states/max(all_new_states)
       
        new_states = []  
        new_states_norm = []
        state_new_uav = np.zeros(self.n_input)
        state_new_uav_norm = np.zeros(self.n_input)
        c1 = self.number_user*2 + self.number_uav*3 + 5*self.n_2 + 2*self.n_3 + 2*self.number_user
        c2 = self.number_user*2 + self.n_3 + self.n_2
        c3 = c2 + self.number_uav*3 + 6*self.n_2 + self.n_3 + 2*self.number_user
        state_new_uav[0: c1] = all_new_states[0: c1]
        state_new_uav_norm[0: c1] = all_new_states_normalized[0: c1]
        state_new_fog = np.zeros(self.n_input)
        state_new_fog_norm = np.zeros(self.n_input)
        state_new_fog[0:self.number_uav*3+6*self.n_2+self.n_3+2*self.number_user] = all_new_states[c2: c3]
        state_new_fog_norm[0:self.number_uav*3+6*self.n_2+self.n_3+2*self.number_user] = all_new_states_normalized[c2: c3]
        
        for i in range(self.number_node_fog + self.number_uav):
            if i==0:
                new_states.append(state_new_fog)
                new_states_norm.append(state_new_fog_norm)
            else:
                new_states.append(state_new_uav)                    
                new_states_norm.append(state_new_uav_norm)
        rewards = -((age_system[:])) #- (-(120 * np.ones(self.number_user)))
        
        return new_states, rewards, new_states_norm 
    
        
    