
from abm.monitoring.util import sliding_window_ori, color_gradient, beeswarm
from abm.monitoring.util import name_to_metric, names_to_metric, find_top_val_gen

import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import matplotlib.patches as mpatches
import numpy as np
from pathlib import Path
import pickle


# ------------------------------- iterative trajectory maps ---------------------------------------- #

def plot_map_iterative_traj(plot_data, x_max, y_max, w=8, h=8, save_name=None, ellipses=False, ex_lines=False, act_mat=False, envconf=None, extra='', landmarks=(), dpi=50):

    ag_data, res_data = plot_data

    fig, axes = plt.subplots() 
    axes.set_xlim(0, x_max)
    axes.set_ylim(0, y_max)
    # axes.set_facecolor('black')

    # rescale plotting area to square
    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

    if extra == 'turn':
        turn = abs(ag_data[:,:,2])
        min_turn, max_turn = 0, np.pi/2
        turn = (turn - min_turn) / (max_turn - min_turn)
        ag_data[:,:,2] = turn

    # agent trajectories as gradient lines
    N_ag = ag_data.shape[0]
    delay = 25
    for agent in range(N_ag):
    # for agent in range(N_ag)[::100]:
        pos_x = ag_data[agent,:,0]
        pos_y = ag_data[agent,:,1]

        if extra == 'turn':
            turn = ag_data[agent,:,2]
            # norm = mpl.colors.Normalize(vmin=0, vmax=np.pi/8)
            # axes.add_collection(plt.scatter(pos_x, pos_y, 
            #                             c=turn, cmap='plasma_r', norm=norm, alpha=.01, s=1))
            axes.scatter(pos_x[delay:], pos_y[delay:], c=turn[delay:], cmap='Blues', alpha=turn[delay:]*.1, s=5)
        else:
            axes.add_collection(color_gradient(pos_x[delay:], pos_y[delay:]))

    # resource patches via circles
    N_res = res_data.shape[0]
    for res in range(N_res):
        pos_x, pos_y, radius = res_data[res,0,:]
        if 'locpert-600600' in extra:
            pos_x, pos_y = 600,400 # for patch600600
        axes.add_patch( plt.Circle((pos_x, pos_y), radius, edgecolor='k', fill=False, zorder=1) )
    
    # landmarks via circles
    if landmarks:
        lm_radius, pts = landmarks
        for pos in pts:
            axes.add_patch( plt.Circle(pos, lm_radius, edgecolor='k', fill=False, zorder=1) )
    
    if ellipses:
        pts = get_ellipses()
        plt.scatter(pts[:,0], pts[:,1], c='black', alpha=.1, s=10)

    if ex_lines:
        from scipy import spatial

        inits = [
            [800, 200, np.pi], #BR-W
            # # [800, 300, 0], #BR-N
            [800, 900, 3*np.pi/2], #TR-S
            # [800, 900, np.pi/2], #TR-W
            [100, 200, np.pi/2], #BL-N
            [100, 900, 3*np.pi/2], #TL-S
        ]

        colors = [
            'cornflowerblue',
            'tomato',
            'forestgreen',
            'gold',
        ]

        for pt,color in zip(inits,colors):

            # search across xy plane
            distance, index_xy = spatial.KDTree(ag_data[:,0,:2]).query(pt[:2])
            # search locally for best ori
            array = ag_data[index_xy:index_xy+16,0,2]
            ori = pt[2]
            index_ori = (np.abs(array - ori)).argmin()
            # combine + find traj
            index = index_xy + index_ori
            pos_x = ag_data[index,:,0]
            pos_y = ag_data[index,:,1]
            # ori = ag_data[index,:,2]
            # turn = ag_data[index,:3]

            axes.plot(pos_x, pos_y, color, linewidth=3)
            axes.plot(pos_x, pos_y, 'k:', linewidth=3)
            axes.plot(pos_x[0], pos_y[0], marker='o', c=color, markeredgecolor='k', markeredgewidth=2, ms=15)
    
    # if isinstance(act_mat, np.ndarray):
    #     from scipy import spatial

    #     # inits = [ # CNN12
    #     #     [150, 650, np.pi/2, [.75,.725,.2,.2]],
    #     #     [200, 750, np.pi/2, [.75,.5,.2,.2]],
    #     #     [430, 320, np.pi, [.75,.275,.2,.2]],
    #     #     [380, 332, np.pi, [.75,.05,.2,.2]],
    #     # ]
    #     inits = [ # CNN14, vis24, rep18
    #         [400, 300, np.pi/2, 0, [.75,.725,.2,.2]],
    #         [600, 250, np.pi/2, 0, [.75,.5,.2,.2]],
    #         [400, 300, np.pi/2, 62, [.75,.275,.2,.2]],
    #         [600, 250, np.pi/2, 52, [.75,.05,.2,.2]],
    #     ]

    #     colors = [
    #         'cornflowerblue',
    #         'tomato',
    #         'forestgreen',
    #         'gold',
    #     ]

    #     width, height = tuple(eval(envconf["ENV_SIZE"]))
    #     x_min, x_max = 0, width
    #     y_min, y_max = 0, height
    #     coll_boundary_thickness = int(envconf["RADIUS_AGENT"])
    #     space_step = 25

    #     x_range = np.linspace(x_min + coll_boundary_thickness, 
    #                         x_max - coll_boundary_thickness + 1, 
    #                         int((width - coll_boundary_thickness*2) / space_step))
    #     y_range = np.linspace(y_min + coll_boundary_thickness, 
    #                         y_max - coll_boundary_thickness + 1, 
    #                         int((height - coll_boundary_thickness*2) / space_step))

    #     for (x,y,ori,t,inset_loc),color in zip(inits,colors):

    #         distance, index_xy = spatial.KDTree(ag_data[:,0,:2]).query(np.array([x,y]))
    #         array = ag_data[index_xy:index_xy+16,0,2]
    #         index_ori = (np.abs(array - ori)).argmin()
    #         index = index_xy + index_ori
    #         pos_x = ag_data[index,:,0]
    #         pos_y = ag_data[index,:,1]
    #         # ori = ag_data[index,:,2]
    #         # turn = ag_data[index,:3]
    #         # print(ag_data[index,0,:])

    #         # axes.plot(pos_x, pos_y, color)
    #         axes.plot(pos_x, pos_y, 'k:')
    #         # axes.plot(pos_x[0], pos_y[0], marker='o', c=color, markeredgecolor='k', ms=10)
    #         axes.plot(pos_x[t], pos_y[t], marker='o', c=color, markeredgecolor='k', ms=10)


    #         # find action array
    #         x,y = pos_x[t], pos_y[t]
    #         x_idx = (np.abs(x_range - x)).argmin()
    #         y_idx = (np.abs(y_range - y)).argmin()
    #         act_arr = act_mat[x_idx,y_idx,:]
    #         act_len = len(act_arr)

    #         print(x,y,ori)
    #         print(act_arr)
    #         # axes.plot(x, y, marker='x', c='k', markeredgecolor=None, ms=5)

    #         ins = axes.inset_axes(inset_loc, polar=True)
    #         ins.set_yticks([])
    #         ins.set_xticks([])
    #         # labels = ['$0$', r'$\pi/4$',  r'$\pi/2$', r'$3\pi/4$', r'$\pi$', r'$5\pi/4$', r'$3\pi/2$', r'$7\pi/4$', ]
    #         # ins.set_xticks(ins.get_xticks())
    #         # ins.set_xticklabels(labels)
    #         ins.spines[:].set_color(color)

    #         orient_range = np.arange(0, 2*np.pi, 2*np.pi/act_len)
    #         widths = np.ones(act_len)*(2*np.pi/act_len)

    #         # calc radii, where fwd/turn : area
    #         area = act_arr / act_len
    #         radius = (area / np.pi) ** .5

    #         my_cmap = plt.get_cmap('plasma')
    #         rescale = lambda z: (z - np.min(z)) / (np.max(z) - np.min(z))
    #         ins.bar(orient_range, radius, align='edge', width=widths, 
    #                 edgecolor=my_cmap(act_arr), fill=False, linewidth=1, alpha=.7)
    #         # ins.set_theta_offset(offset=0)

    axes.set_xticklabels([])
    axes.set_yticklabels([])
    plt.tight_layout()

    if save_name:
        if ellipses:
            plt.savefig(fr'{save_name}_ellipses_{dpi}.png', dpi=dpi)
        elif extra == 'turn':
            plt.savefig(fr'{save_name}_turn_{dpi}.png', dpi=dpi)
        elif ex_lines:
            plt.savefig(fr'{save_name}_ex_lines_{dpi}.png', dpi=dpi)
        elif isinstance(act_mat, np.ndarray):
            plt.savefig(fr'{save_name}_act_arr_{dpi}.png', dpi=dpi)
        else:
            plt.savefig(fr'{save_name}_{dpi}.png', dpi=dpi)
        plt.close()
    else:
        plt.show()


def get_ellipses(fov=.4, grid_length=1000):

    from itertools import combinations
    from math import isclose

    phis = np.linspace(-fov*np.pi, fov*np.pi, 8)
    positions = np.arange(0, grid_length, 1)

    pts = []

    # east wall
    angles = np.arange(0, 90, .1)
    angles = np.append(angles, np.arange(270.1, 360, .1))

    for angle in angles:
        view = angle * np.pi / 180 - phis

        for x_diff in positions:
            for ray1, ray2 in combinations(view, 2):

                y1 = np.tan(ray1) * x_diff
                if y1 < 0: # should be positive
                    continue

                y2 = np.tan(ray2) * x_diff
                if y2 > 0: # should negative
                    continue

                # if np.cos(ray1) < 0: # should be positive
                #     continue
                # if np.cos(ray2) < 0: # should be positive
                #     continue
                
                y_sep = y1 - y2
                if isclose(y_sep, grid_length, abs_tol=.2):
                    pts.append((grid_length-x_diff, grid_length-y1, angle))
    
    
    # north wall
    angles = np.arange(.1, 180, .1)

    for angle in angles:
        view = angle * np.pi / 180 - phis

        for y_diff in positions:
            for ray1, ray2 in combinations(view, 2):

                x1 = np.tan(ray1 - np.pi/2) * y_diff
                if x1 < 0: # should be positive
                    continue

                x2 = np.tan(ray2 - np.pi/2) * y_diff
                if x2 > 0: # should negative
                    continue

                # if np.cos(ray1) < 0: # should be positive
                #     continue
                # if np.cos(ray2) < 0: # should be positive
                #     continue

                y_sep = x1 - x2
                if isclose(y_sep, grid_length, abs_tol=.2):
                    pts.append((x1, grid_length-y_diff, angle))
    
    # west wall
    angles = np.arange(90.1, 270, .1)

    for angle in angles:
        view = angle * np.pi / 180 - phis
        for x_diff in positions:
            for ray1, ray2 in combinations(view, 2):

                y1 = np.tan(ray1) * x_diff
                if y1 < 0: # should be positive
                    continue

                y2 = np.tan(ray2) * x_diff
                if y2 > 0: # should negative
                    continue

                # if np.cos(ray1) < 0: # should be positive
                #     continue
                # if np.cos(ray2) < 0: # should be positive
                #     continue
                
                y_sep = y1 - y2
                if isclose(y_sep, grid_length, abs_tol=.2):
                    pts.append((x_diff, y1, angle))
    
    # south wall
    angles = np.arange(180.1, 360, .1)

    for angle in angles:
        view = angle * np.pi / 180 - phis
        for y_diff in positions:
            for ray1, ray2 in combinations(view, 2):

                x1 = np.tan(ray1 + np.pi/2) * y_diff
                if x1 < 0: # should be positive
                    continue

                x2 = np.tan(ray2 + np.pi/2) * y_diff
                if x2 > 0: # should negative
                    continue

                # if np.cos(ray1) < 0: # should be positive
                #     continue
                # if np.cos(ray2) < 0: # should be positive
                #     continue
                
                y_sep = x1 - x2
                if isclose(y_sep, grid_length, abs_tol=.2):
                    pts.append((grid_length-x1, y_diff, angle))
    
    return np.array(pts)


def plot_map_iterative_traj_3d(plot_data, x_max, y_max, w=8, h=8, save_name=None, plt_type='scatter', var='turn'):
    print(f'plotting 3d: {plt_type} | {var}')

    ag_data, res_data = plot_data

    fig = plt.figure(
        # figsize=(25, 25), 
        )
    axes = fig.add_subplot(projection='3d')
    axes.set_xlim3d(0, x_max)
    axes.set_ylim3d(0, y_max)
    axes.set_zlim3d(0, np.pi*2)

    # pull out first X timesteps
    ag_data = ag_data[:,30:,:]

    if plt_type == 'scatter':
        # flatten
        N_ag, N_ts, N_feat = ag_data.shape
        ag_data_flat = ag_data.reshape((N_ag*N_ts, N_feat))

        # pull apart flattened feature vectors
        pos_x = ag_data_flat[:,0]
        pos_y = ag_data_flat[:,1]
        ori = ag_data_flat[:,2]
        turn = ag_data_flat[:,3]

        # color turning only
        if var == 'cturn':
            axes.scatter(pos_x, pos_y, ori, c=turn, cmap='plasma', alpha=.025, s=.1)

        # differentiate straight manifolds (colored via ori) vs turning (black)
        elif var == 'str_manif':
            min_turn = np.min(abs(turn))
            max_turn = np.max(abs(turn))
            turn_morevis_norm = (abs(turn) - min_turn) / (max_turn - min_turn) # turns more visible
            turn_lessvis_norm = -(abs(turn) - max_turn) / (max_turn - min_turn) # turns less visible

            axes.scatter(pos_x, pos_y, ori, c='k', alpha=turn_morevis_norm*.025, s=turn_morevis_norm*.01)
            axes.scatter(pos_x, pos_y, ori, c=ori, cmap='plasma', alpha=turn_lessvis_norm*.025, s=turn_lessvis_norm*.1)


    # agent trajectories as gradient lines
    elif plt_type == 'lines':

        if var == 'ctime_arrows_only':
            pass
        else:
            N_ag = ag_data.shape[0]
            for agent in range(N_ag):
                pos_x = ag_data[agent,:,0]
                pos_y = ag_data[agent,:,1]
                ori = ag_data[agent,:,2]
                turn = ag_data[agent,:,3]

                cm = plt.get_cmap('plasma')
                cm_disc = cm(np.linspace(0, 1, len(pos_x)-1, endpoint=False)) # edges bw points, thus 1 less

                if var == 'cturn':
                    line = Line3DCollection(sliding_window_ori(zip(pos_x, pos_y, ori), 2),
                                            cmap='plasma_r',
                                            array=turn,
                                            capstyle="round",
                                            linewidth=.1, alpha=.1, zorder=0)

                elif var == 'ctime' or var == 'ctime_arrows':
                    line = Line3DCollection(sliding_window_ori(zip(pos_x, pos_y, ori), 2),
                                            colors=cm_disc,
                                            capstyle="round",
                                            linewidth=.1, alpha=.1, zorder=0)

                elif var == 'ctime_flat':
                    line = Line3DCollection(sliding_window_ori(zip(pos_x, pos_y, ori/20), 2),
                                            colors=cm_disc,
                                            capstyle="round",
                                            linewidth=.1, alpha=.1, zorder=0)

                axes.add_collection(line)

        
        if var == 'ctime_arrows':
            per_ag = 2000
            per_ts = 1
            ag_data = ag_data[::per_ag,::per_ts,:]

            for agent in range(ag_data.shape[0]):
                pos_x = ag_data[agent,:,0]
                pos_y = ag_data[agent,:,1]
                ori = ag_data[agent,:,2]
                turn = ag_data[agent,:3]

                line = Line3DCollection(sliding_window_ori(zip(pos_x, pos_y, ori), 2),
                                        colors='black',
                                        capstyle='round',
                                        linewidth=1, alpha=.5, zorder=1)
                axes.add_collection(line)
        
        elif var == 'ctime_arrows_only':
            per_ag = 2000
            per_ts = 1
            ag_data = ag_data[::per_ag,::per_ts,:]

            for agent in range(ag_data.shape[0]):
                pos_x = ag_data[agent,:,0]
                pos_y = ag_data[agent,:,1]
                ori = ag_data[agent,:,2]
                turn = ag_data[agent,:3]

                # test if within patch + clip traj
                center_x, center_y = 400, 600
                radius = 50
                for i, (x,y) in enumerate(zip(pos_x,pos_y)):
                    if (x - center_x)**2 + (y - center_y)**2 <= radius**2:
                        break

                # before patch
                sw = sliding_window_ori(zip(pos_x[:i], pos_y[:i], ori[:i]),2)
                line = Line3DCollection(sw,
                                        cmap=plt.get_cmap('plasma'),
                                        norm=plt.Normalize(0,np.pi*2),
                                        capstyle='round',
                                        linewidth=1, alpha=.5, zorder=1)
                sw = sliding_window_ori(zip(pos_x[:i], pos_y[:i], ori[:i]),2) # reinitate generator for coloring
                ori_array = np.array([seg[0][2] for seg in sw]) # array of orientation of first point in segment
                line.set_array(ori_array) # --> use for ori cmap
                # line.set_array(np.linspace(0, i/len(ori_array), i-1, endpoint=False)) # --> use for time cmap
                axes.add_collection(line)

                # after reaching patch
                line = Line3DCollection(sliding_window_ori(zip(pos_x[i:], pos_y[i:], ori[i:]), 2),
                                        colors='black',
                                        capstyle='round',
                                        linewidth=1, alpha=.5, zorder=1)
                axes.add_collection(line)
    
    # axes.set_zticks(np.arange(0, 2*np.pi+0.01, np.pi/2))
    # labels = ['$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$']
    # axes.set_zticklabels(labels)
    axes.set_xticklabels([])
    axes.set_yticklabels([])
    axes.set_zticklabels([])

    if save_name:
        plt.savefig(fr'{save_name}_{plt_type}_{var}.png', dpi=100)
        plt.close()

    else:
        plt.show()


def plot_map_iterative_trajall(plot_data, x_max, y_max, w=8, h=8, save_name=None, var_pos=-1, inv=False, change=True, wall=0):

    ag_data, res_data = plot_data
    print(f'traj matrix {ag_data.shape}; var_pos [{var_pos}]; inv [{inv}]; change[{change}]; wall [{wall}]')

    vis_field_res = 8

    fig, axes = plt.subplots() 
    axes.set_xlim(0, x_max)
    axes.set_ylim(0, y_max)

    # rescale plotting area to square
    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

    # configure coloring
    if var_pos == -1: # action --> narrow around zero (straight)
        ag_data[:,:,-1] = abs(ag_data[:,:,-1])
        
        local_max = np.max(ag_data[:,:,-1])
        local_min = np.min(ag_data[:,:,-1])
        print(f'local max: {round(local_max,2)}, local min: {round(local_min,2)}')
        cmap = 'Blues'
        norm = mpl.colors.Normalize(vmin=0, vmax=local_max)
    elif var_pos == 0: # sensory input change --> binary
        if change: cmap = mpl.colors.ListedColormap(['w','k']) # black : changing 
        else:      cmap = mpl.colors.ListedColormap(['k','w']) # black : no change
        norm = mpl.colors.Normalize()
    else: # Nact --> cmap limits as broad as outermost value
        cmap = mpl.cm.bwr
        # CNN_output_size = 2
        # global_max = np.max(ag_data[:,:, 3+vis_field_res : 3+vis_field_res+CNN_output_size])
        # global_min = np.min(ag_data[:,:, 3+vis_field_res : 3+vis_field_res+CNN_output_size])
        # print(f'global max: {round(global_max,2)}, global min: {round(global_min,2)}')
        local_max = np.max(ag_data[:,:, var_pos])
        local_min = np.min(ag_data[:,:, var_pos])
        print(f'local max: {round(local_max,2)}, local min: {round(local_min,2)}')
        # lim = round(np.maximum(abs(max), abs(min)),2)
        # norm = mpl.colors.Normalize(vmin=-lim, vmax=lim)
        norm = mpl.colors.Normalize(vmin=local_min, vmax=local_max)
    fig.colorbar(mpl.cm.ScalarMappable(norm=norm, cmap=cmap), ax=axes)

    # loop over iterations, plotting variable of interest
    N_ag = ag_data.shape[0]
    # for agent in range(0,N_ag,100):
    for agent in range(N_ag):

        # unpack data array
        pos_x = ag_data[agent,:,0]
        pos_y = ag_data[agent,:,1]

        # flip sign if func calls for inverse
        if inv: var = -ag_data[agent,:,var_pos]
        else: var = ag_data[agent,:,var_pos]

        if var_pos == 0 and wall == 0: # sensory input change
            sens = ag_data[agent,:,3:3+vis_field_res]    # gather matrix (timesteps, vis_field_res)
            var = abs(np.diff(sens, axis=0))             # take abs(diff) along timestep axis
            var = np.any(var>0, axis=1).astype(int)      # 0 if no change, 1 if change
            pos_x, pos_y = pos_x[1:], pos_y[1:]          # cut first pos point

        elif var_pos == 0 and wall != 0: # wall input change
            sens = ag_data[agent,:, 3 : 3+vis_field_res]     # gather matrix (timesteps, vis_field_res)
            var = np.diff(sens, axis=0)                   # take diff along timestep axis
            var = sens[:-1,:]*(var != 0)                  # pass mask over sensory input for varying elements
            var = np.any(var==wall, axis=1).astype(int)   # 0 if wall input did not change during timestep, 1 if change
            pos_x, pos_y = pos_x[:-1], pos_y[:-1]         # cut last pos point
        
        # plot variable, whether sensory input or neural activity
        if var_pos == -1 or var_pos == 0:
            axes.scatter(pos_x[25:], pos_y[25:], c=var[25:], alpha=var[25:]*.1,
                        s=1, cmap=cmap, norm=norm)
        else:
            axes.scatter(pos_x[25:], pos_y[25:], c=var[25:], alpha=.01,
                        s=1, cmap=cmap, norm=norm) 

    # add resource patches via circles
    N_res = res_data.shape[0]
    for res in range(N_res):
        x,y,radius = res_data[res,0,:]
        axes.add_patch( plt.Circle((x, y), radius, edgecolor='k', fill=False, zorder=1) )

    if save_name:
        plt.savefig(fr'{save_name}.png')
        plt.close()
    else:
        plt.show()



def plot_map_iterative_collisions(spike_locs, res_data, x_max, y_max, ag_rad, save_name=None, dpi=50):

    for i,key in enumerate(spike_locs.keys()):

        if not (key == 'SC' or key == 'DC'):
            continue

        print(f'plotting {i} - {key}')

        ag_data = np.array(spike_locs[key])
        x = ag_data[:,0]
        y = ag_data[:,1]
        ori = ag_data[:,2]


        ### scatter

        fig, axes = plt.subplots() 
        axes.set_xlim(0, x_max)
        axes.set_ylim(0, y_max)
        h,w = 8,8
        l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
        fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

        # print(x.min(), x.max(), y.min(), y.max(), ori.min(), ori.max())

        # collisions at each loc + colored via ori
        sc = axes.scatter(x, y, c=ori, cmap='hsv', alpha=0.01, s=5)
        # cbar = axes.figure.colorbar(sc, cax=axes, fraction=0.046, pad=0.04,
        #             ticks=np.arange(0, 2*np.pi+0.01, np.pi/2),
        #             format=mpl.ticker.FixedFormatter([r'$0$', r'$\pi/2$', r'$\pi$', r'$3\pi/2$', r'$2\pi$']),
        #             )
        # cbar.solids.set(alpha=1)
        axes.set_title(key)

        # resource patches via circles
        N_res = res_data.shape[0]
        for res in range(N_res):
            patch_x, patch_y, patch_rad = res_data[res,0,:]
            axes.add_patch( plt.Circle((patch_x, patch_y), patch_rad, edgecolor='k', fill=False, zorder=1) )

        fig.tight_layout()
        plt.savefig(fr'{save_name}_plot{i}_scatter_{dpi}.png', dpi=dpi)
        plt.close()


        ### heatmap

        fig, axes = plt.subplots() 
        axes.set_xlim(0, x_max)
        axes.set_ylim(0, y_max)
        h,w = 8,8
        l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
        fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

        coll_boundary_thickness = ag_rad
        scale = 1
        space_step = 25
        x_bins = np.linspace(coll_boundary_thickness, 
                            x_max - coll_boundary_thickness + 1, 
                            int(scale*(x_max - coll_boundary_thickness*2) / space_step+1))
        y_bins = np.linspace(coll_boundary_thickness, 
                            y_max - coll_boundary_thickness + 1, 
                            int(scale*(y_max - coll_boundary_thickness*2) / space_step+1))
        X,Y = np.meshgrid(x_bins, y_bins)

        H,_,_ = np.histogram2d(x,y, bins=[x_bins, y_bins])

        # im = axes.pcolormesh(X, Y, H.T, cmap='plasma')
        min = H.min()
        max = H.max()

        if key == 'SC' or key == 'DC':
            cbar_scale = .1
        else:
            cbar_scale = .1

        norm = mpl.colors.Normalize(vmin=min, vmax=(max-min)*cbar_scale+min)
        im = axes.pcolormesh(X, Y, H.T, cmap='plasma', norm=norm)

        cbar = axes.figure.colorbar(im, ax=axes, fraction=0.046, pad=0.04, label='Count', extend='max')
        axes.add_patch( plt.Circle((patch_x, patch_y), patch_rad, edgecolor='k', fill=False, zorder=1) )

        fig.tight_layout()
        plt.savefig(fr'{save_name}_plot{i}_heatmap_{dpi}.png', dpi=dpi)
        plt.close()



# ------------------------------- EA trends ---------------------------------------- #

def plot_mult_EA_trends(names, inter=False, val=None, group_est=None, order='min', scoring='time', num_agents=1, val_perturb=None, max=None, save_name=None, archive=False):

    # establish load directory
    save_data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    if archive:
        data_dir = Path(__file__).parent.parent / r'data/simulation_data/archive - ISBDDP/'
    else:
        data_dir = save_data_dir

    # # init plot details
    fig, ax1 = plt.subplots(figsize=(15,10)) 
    # # ax2 = ax1.twinx()
    cmap = plt.get_cmap('hsv')
    cmap_range = len(names)
    lns = []
    val_avgs = []
    val_diffs = []
    top_vals_overall = np.zeros((3,0))
    group_avg = []
    group_top = []
    
    # iterate over each file
    for i, name in enumerate(names):
        print(name)

        if not Path(fr'{data_dir}/{name}/fitness_spread_per_generation.bin').is_file():
            print(f'{data_dir}/{name}/fitness_spread_per_generation.bin is not a file')
            continue

        with open(fr'{data_dir}/{name}/fitness_spread_per_generation.bin','rb') as f:
            data = pickle.load(f)

        data_genxpop = np.mean(data, axis=2)
        if inter: data_genxpop = np.ma.masked_equal(data_genxpop, 0)

        # score per agent
        data_genxpop /= num_agents

        if order == 'min':
            top_data = np.min(data_genxpop, axis=1) # min : top
            top_ind = np.argsort(top_data)[:3] # min : top
        elif order == 'max':
            top_data = np.max(data_genxpop, axis=1) # max : top
            top_ind = np.argsort(top_data)[-1:-4:-1] # max : top
        top_fit = [top_data[i] for i in top_ind]
        for g,f in zip(top_ind, top_fit):
            print(f'trn | gen {int(g)}: fit {int(f)}')

        l1 = ax1.plot(top_data, 
                        label = f'top {name}',
                        # label = f'top {name} | t: {int(time/60)} min',
                        color=cmap(i/cmap_range), 
                        alpha=0.1
                        )
        lns.append(l1[0])

        if top_data.shape[0] > 1000:
            top_data = top_data[-1000:]

        group_top.append(top_data)

        # avg_trend_data = np.mean(data_genxpop, axis=1)
        # l2 = ax1.plot(avg_trend_data, 
        #                 label = f'avg {name}',
        #                 # label = f'avg {name} | t: {int(time)} sec',
        #                 color=cmap(i/cmap_range), 
        #                 linestyle='dotted',
        #                 alpha=0.2
        #                 )
        # # lns.append(l2[0])
        # group_avg.append(avg_trend_data)

        # parse val results text file if exists
        if val is not None:
            if val == 'top': filename = 'val_results'
            elif val == 'cen': filename = 'val_results_cen'

            if Path(fr'{data_dir}/{name}/{filename}.txt').is_file():
                with open(fr'{data_dir}/{name}/{filename}.txt') as f:
                    lines = f.readlines()

                    val_data = np.zeros((len(lines)-1, 3))
                    for n, line in enumerate(lines[1:]):
                        data = [item.strip() for item in line.split(' ')]
                        val_data[n,0] = data[1] # generation
                        val_data[n,1] = data[4] # train fitness
                        val_data[n,2] = data[7] # val fitness

                    # print(i, val_data[:,2])

                    # score per agent
                    val_data[:,1:] /= num_agents

                    if order == 'min':
                        top_ind = np.argsort(val_data[:,2])[:3] # min : top
                    elif order == 'max':
                        top_ind = np.argsort(val_data[:,2])[-1:-4:-1] # max : top

                    top_gen = [val_data[i,0] for i in top_ind]
                    top_valfit = [val_data[i,2] for i in top_ind]
                    for g,f in zip(top_gen, top_valfit):
                        print(f'val | gen {int(g)}: fit {int(f)}')

                    top_vals_current = np.array(([i], [top_gen[0]], [top_valfit[0]]))
                    top_vals_overall = np.hstack((top_vals_overall, top_vals_current))

                val_diff = np.mean((val_data[:,2] - val_data[:,1])**2)
                print(f'mean sq val diff: {int(val_diff)}')
                val_diffs.append(val_diff)

                ax1.vlines(val_data[:,0], val_data[:,1], val_data[:,2],
                        color='black',
                        alpha=0.5
                        )
                ax1.scatter(val_data[:,0], val_data[:,2], color=cmap(i/cmap_range), edgecolor='black')
                
                avg_val = np.mean(val_data[:,2])
                val_avgs.append(avg_val)

                ax1.hlines(avg_val, i*1, data_genxpop.shape[0] + i*1,
                        color=cmap(i/cmap_range),
                        linestyle='dashed',
                        alpha=0.5
                        )
            else:
                print(fr'{data_dir}/{name}/{filename}.txt is not a file')

    
        if val_perturb is not None:
            filename = 'val_matrix_cen'+'_'+val_perturb+'_perturb'

            if Path(fr'{data_dir}/{name}/{filename}.bin').is_file():
                with open(fr'{data_dir}/{name}/{filename}.bin','rb') as f:
                    data = pickle.load(f)
                data /= num_agents
                
                top_perturb = np.mean(data[top_ind,:], axis=1)
                for g,f in zip(top_gen, top_perturb):
                    print(f'{val_perturb} | gen {int(g)}: fit {int(f)}')

                avg_perturb = np.mean(data)
                ax1.hlines(avg_perturb, i*1, data_genxpop.shape[0] + i*1,
                        color=cmap(i/cmap_range),
                        linestyle='solid',
                        alpha=0.5
                        )
            else:
                print(fr'{data_dir}/{name}/{filename}.txt is not a file')
    
    group_top = np.array(group_top)
    if group_est == 'mean':
        est_trend = np.mean(group_top, axis=0)
        lt = ax1.plot(est_trend, 
                        label = f'{group_est} of group top',
                        color='k', 
                        alpha=.5
                        )
        lns.append(lt[0])
    elif group_est == 'median':
        est_trend = np.median(group_top, axis=0)
        lt = ax1.plot(est_trend, 
                        label = f'{group_est} of group top',
                        color='k', 
                        alpha=.5
                        )
        lns.append(lt[0])
    
    # group_avg = np.array(group_avg)
    # if group_est == 'mean':
    #     est_trend = np.mean(group_avg, axis=0)
    # elif group_est == 'median':
    #     est_trend = np.median(group_avg, axis=0)
    # la = ax1.plot(est_trend, 
    #                 label = f'{group_est} of group avg',
    #                 color='k', 
    #                 linestyle='dotted',
    #                 alpha=.5
    #                 )
    # lns.append(la[0])

    ax1.set_xlabel('Generation')

    # labs = [l.get_label() for l in lns]
    # # ax1.legend(lns, labs, loc='upper right')
    # ax1.legend(lns, labs, loc='lower right')
    # # ax1.legend(lns, labs, loc='upper left')

    if scoring == 'time':
        ax1.set_ylabel('Time to Find Patch')
    elif scoring == 'res':
        ax1.set_ylabel('Resources Collected per Agent')
    # ax1.set_ylim(-20,1520)
    if max is not None:
        ax1.set_ylim(-20,max)

    # ax1.set_ylabel('# Patches Found')
    # ax1.set_ylim(0,8)

    if val is not None:
        top_val_inds = np.argsort(top_vals_overall[2,:])
        top_reps = top_vals_overall[0,:][top_val_inds]
        top_gens = top_vals_overall[1,:][top_val_inds]
        top_vals = top_vals_overall[2,:][top_val_inds]
        
        # ax1.set_title(f'overall validated run avg: {int(np.mean(val_avgs))} | val var: {int((np.mean(val_diffs))**.5)} | top val run: {int(top_vals[0])}')

        top_num = 50
        if order == 'min':
            for rep, gen, val_fit in zip(top_reps[:top_num], top_gens[:top_num], top_vals[:top_num]):
                print(f'overall val | rep {names[int(rep)]} | gen {int(gen)} | fit {int(val_fit)}')
        elif order == 'max':
            for rep, gen, val_fit in zip(top_reps[-1:-top_num-1:-1], top_gens[-1:-top_num-1:-1], top_vals[-1:-top_num-1:-1]):
                print(f'overall val | rep {names[int(rep)]} | gen {int(gen)} | fit {int(val_fit)}')

    if save_name: 
        plt.savefig(fr'{save_data_dir}/{save_name}.png')
    plt.show()



def plot_mult_EA_trends_groups(groups, inter=False, val=None, group_est='mean', order='min', scoring='time', num_agents=1, val_perturb=None, max=None, save_name=None, archive=False):

    # establish load directory
    save_data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    if archive:
        data_dir = Path(__file__).parent.parent / r'data/simulation_data/archive - ISBDDP/'
    else:
        data_dir = save_data_dir

    # # init plot details
    # fig, ax1 = plt.subplots(figsize=(15,10)) 
    fig, ax1 = plt.subplots(figsize=(6,4)) 
    cmap = plt.get_cmap('plasma')
    cmap_range = len(groups)
    lns = []
    
    # iterate over each file
    for g_num, (group_name, run_names) in enumerate(groups):

        num_runs = len(run_names)
        top_stack = np.zeros((num_runs,1000))
        avg_stack = np.zeros((num_runs,1000))
        val_stack = np.zeros(num_runs)
        val_perturb_stack = np.zeros(num_runs)

        for r_num, name in enumerate(run_names):

            if not Path(fr'{data_dir}/{name}/fitness_spread_per_generation.bin').is_file():
                print(f'{data_dir}/{name}/fitness_spread_per_generation.bin is not a file')
                continue

            with open(fr'{data_dir}/{name}/fitness_spread_per_generation.bin','rb') as f:
                data = pickle.load(f)

            data_genxpop = np.mean(data, axis=2)
            if inter: data_genxpop = np.ma.masked_equal(data_genxpop, 0)

            # score per agent
            data_genxpop /= num_agents

            if order == 'min':
                top_data = np.min(data_genxpop, axis=1) # min : top
            elif order == 'max':
                top_data = np.max(data_genxpop, axis=1) # max : top
            top_stack[r_num,:] = top_data

            avg_trend_data = np.mean(data_genxpop, axis=1)
            avg_stack[r_num,:] = avg_trend_data

            if val is not None:
                if val == 'top': filename = 'val_matrix'
                elif val == 'cen': filename = 'val_matrix_cen'
                if 'ghost' in name: filename = 'val_matrix_cen_ghostexploiter_perturb' # override for these guys

                with open(fr'{data_dir}/{name}/{filename}.bin','rb') as f:
                    data = pickle.load(f)

                avg = np.mean(data)
                avg /= num_agents
                val_stack[r_num] = avg

                if Path(fr'{data_dir}/{name}/val_results_cen.txt').is_file():
                    with open(fr'{data_dir}/{name}/val_results_cen.txt') as f:
                        lines = f.readlines()

                        val_data = np.zeros((len(lines)-1, 3))
                        for n, line in enumerate(lines[1:]):
                            data = [item.strip() for item in line.split(' ')]
                            val_data[n,0] = data[1] # generation
                            val_data[n,1] = data[4] # train fitness
                            val_data[n,2] = data[7] # val fitness

                    # score per agent
                    val_data[:,1:] /= num_agents

                    # avg_val = np.mean(val_data[:,2])
                    # val_stack[r_num] = avg_val

                    # find top val fitness
                    if order == 'min':
                        top_ind = np.argsort(val_data[:,2])[0] # min : top
                    elif order == 'max':
                        top_ind = np.argsort(val_data[:,2])[-1] # max : top
                    top_gen = int(val_data[top_ind,0])
                    top_valfit = int(val_data[top_ind,2])
                    # if top_valfit < 500:
                    print(f'{name}, gen {top_gen}: fit {top_valfit}')


            if val_perturb is not None:
                filename = 'val_matrix_cen'+'_'+val_perturb+'_perturb'
                with open(fr'{data_dir}/{name}/{filename}.bin','rb') as f:
                    data = pickle.load(f)

                data /= num_agents
                avg = np.mean(data)
                val_perturb_stack[r_num] = avg

                top_perturb = np.mean(data[top_ind,:])
                print(f'{name}, gen {top_gen}: {val_perturb} perturb {top_valfit}')

            # la = ax1.plot(top_data, 
            #                 # label = f'{group_name}: top individual (avg of {num_runs} runs)',
            #                 label = f'{group_name}',
            #                 color=cmap(g_num/cmap_range), 
            #                 alpha=.01,
            #                 linewidth=.1,
            #                 )
            # lns.append(la[0])

        #top_indices = np.argsort(val_stack)[:10]
        #for i in top_indices:
        #    print(int(val_stack[i]), run_names[i])

        if group_est == 'mean':
            est_trend = np.mean(top_stack, axis=0)
        elif group_est == 'median':
            est_trend = np.median(top_stack, axis=0)
        la = ax1.plot(est_trend, 
                        # label = f'{group_name}: top individual (avg of {num_runs} runs)',
                        label = f'{group_name}',
                        color=cmap(g_num/cmap_range), 
                        alpha=0.4
                        )
        lns.append(la[0])

        # l2 = ax1.plot(np.mean(avg_stack, axis=0), 
        #                 label = f'{group_name}: population average (avg of {num_runs} runs)',
        #                 color=cmap(g_num/cmap_range), 
        #                 linestyle='dotted', 
        #                 alpha=0.5
        #                 )
        # # lns.append(l2[0])
    
        if val is not None:
            if group_est == 'mean':
                val_group = np.mean(val_stack)
            elif group_est == 'median':
                val_group = np.median(val_stack)
            print(f'{group_name} | avg val: {int(val_group)}')
            if val_group != 0:
                ax1.hlines(val_group, g_num*5, data_genxpop.shape[0] + g_num*5,
                        color=cmap(g_num/cmap_range),
                        linestyle='dashed',
                        alpha=0.5
                        )

        if val_perturb is not None:
            if group_est == 'mean':
                val_perturb_group = np.mean(val_perturb_stack)
            elif group_est == 'median':
                val_perturb_group = np.median(val_perturb_stack)
            print(f'{group_name} | avg {val_perturb} perturb: {int(val_perturb_group)}')
            if val_perturb_group != 0:
                ax1.hlines(val_perturb_group, g_num*5, data_genxpop.shape[0] + g_num*5,
                        color=cmap(g_num/cmap_range),
                        linestyle='solid',
                        alpha=0.5
                        )
    
    if 'WF_scaling' in save_name:
        # add perfect trajectory
        with open(fr'{data_dir.parent}/nonNN/perfect.bin','rb') as f:
            data = pickle.load(f)
        if group_est == 'mean':
            perf = np.mean(data)
        elif group_est == 'median':
            perf = np.median(data)
        l = ax1.hlines(perf, -5, 1000-5,
            label='perfect',
            color='k',
            linestyle='dotted',
            alpha=0.7
            )
        lns.append(l)

    ax1.set_xlabel('Generation')

    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper right')
    # ax1.legend(lns, labs, loc='lower right')

    # ax1.set_ylabel('Performance')
    if scoring == 'time':
        ax1.set_ylabel('Time to Find Patch')
    elif scoring == 'res':
        ax1.set_ylabel('Resources Collected per Agent')
    
    if max is not None:
        ax1.set_ylim(-20,max)
    else:
        ax1.set_ylim(100,1350)

    if save_name: 
        plt.tight_layout()
        plt.savefig(fr'{save_data_dir}/{save_name}.png', dpi=100)
    plt.show()


def plot_mult_EA_trends_groups_endonly(groups, val=None, scoring='dist', num_agents=1, max=None, bees=False, trunc=False, title=None, save_name=None, archive=False):

    # establish load directory
    save_data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    if archive:
        data_dir = Path(__file__).parent.parent / r'data/simulation_data/archive - ISBDDP/'
    else:
        data_dir = save_data_dir

    # # init plot details
    # fig, ax1 = plt.subplots(figsize=(15,10)) 
    fig, ax1 = plt.subplots(figsize=(6,4)) 
    cmap = plt.get_cmap('plasma')
    cmap_range = len(groups)
    violin_labs = []
    
    # iterate over each file
    for g_num, (group_name, run_names) in enumerate(groups):

        data_group = []        
        for r_num, name in enumerate(run_names):

            if val == 'top': filename = 'val_matrix'
            elif val == 'cen': filename = 'val_matrix_cen'
            if 'ghost' in name: filename = 'val_matrix_cen_ghostexploiter_perturb' # override for these guys

            with open(fr'{data_dir}/{name}/{filename}.bin','rb') as f:
                data = pickle.load(f)
            data /= num_agents
            
            data_group.append(data.flatten())

            # print(data, data.shape)
            # mean_vals = np.mean(data, axis=1)
            # print(mean_vals, mean_vals.shape)
        
            # l0 = ax1.violinplot(data.flatten(), 
            #             positions=[r_num],
            #             widths=1, 
            #             showmeans=False, 
            #             showextrema=True,
            #             )
            # color = l0["bodies"][0].get_facecolor().flatten()
            # violin_labs.append((mpatches.Patch(color=color), name))
    
        data = np.array(data_group).flatten()
        l0 = ax1.violinplot(data, 
                    positions=[g_num],
                    widths=1, # KDE plot area proportional to navigator ratio 
                    showmedians=True, 
                    showextrema=False,
                    # bw_method='silverman',
                    # bw_method=.25,
                    )
        for part in l0["bodies"]:
            part.set_edgecolor(cmap(g_num/cmap_range))
            part.set_facecolor(cmap(g_num/cmap_range))
        l0["cmedians"].set_edgecolor(cmap(g_num/cmap_range))
        # color = l0["bodies"][0].get_facecolor().flatten()
        # violin_labs.append((mpatches.Patch(color=color), group_name))
        # violin_labs.append((mpatches.Patch(color=color), labs[g_num]))
        print(f'{group_name}: {int(np.mean(data))}')

    # ax1.legend(*zip(*violin_labs), loc='upper left')
    # ax1.legend(*zip(*violin_labs), bbox_to_anchor=(1.1, 1.05))
    labs = [group_name for group_name,_ in groups]

    ax1.set_xticks(np.linspace(0,len(groups)-1,len(groups)))
    # labs = [1000, 10000, 20000, 30000, 40000]
    # ax1.set_xlabel('Starting Seed')
    # labs = [2,3,4,5,6,7]
    # ax1.set_xlabel('# CNN Outputs')
    # labs = [6,8,10,12,14,16,18,20,24,32]
    # ax1.set_xlabel('Visual Resolution')
    # labs = [1,2,4,16,'2x2','2x4','2x16']
    # ax1.set_xlabel('FNN Size')
    # labs = [0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.875]
    # ax1.set_xlabel('Field of Vision (% of total)')
    # labs = [1,0.8,0.6,0.5,0.4,0.3,0.2,0.1,0]
    # labs = [1,0.5,0.4,0.3,0.2,0.1,0]
    # labs = [1,0.8,0.5,0.2,0]
    # ax1.set_xlabel('Distance Scaling Factor')
    # ax1.set_xticklabels([fr'{lab}({rat})' for lab,rat in zip(labs, ratio_missed)])
    ax1.set_xticklabels(labs)
    # ax1.set_xticks([])
    if scoring == 'dist':
        ax1.set_ylabel('Time to Find Patch')
    elif scoring == 'res':
        ax1.set_ylabel('Resources Collected per Agent')
    
    if max is not None:
        ax1.set_ylim(-20,max)
    
    if title is not None:
        ax1.set_title(title)

    if save_name: 
        plt.savefig(fr'{save_data_dir}/{save_name}.png', dpi=100)
    plt.show()



# def plot_mult_EA_trends_groups_endonly_split(groups, val=None, scoring='dist', num_agents=1, max=None, bees=False, trunc=False, title=None, save_name=None):

#     # establish load directory
#     root_dir = Path(__file__).parent.parent
#     data_dir = Path(root_dir, r'data/simulation_data')

#     # # init plot details
#     # fig, ax1 = plt.subplots(figsize=(15,10)) 
#     fig, ax1 = plt.subplots(figsize=(6,4)) 
#     cmap = plt.get_cmap('plasma')
#     cmap_range = len(groups)
#     violin_labs = []
#     ratio_missed = []
    
#     # iterate over each file
#     for g_num, (group_name, run_names) in enumerate(groups):

#         data_group = []        
#         for r_num, name in enumerate(run_names):

#             if val == 'top': filename = 'val_matrix'
#             elif val == 'cen': filename = 'val_matrix_cen'
#             if 'ghost' in name: filename = 'val_matrix_cen_ghostexploiter_perturb' # override for these guys

#             with open(fr'{data_dir}/{name}/{filename}.bin','rb') as f:
#                 data = pickle.load(f)
#             data /= num_agents
            
#             data_group.append(data.flatten())
    
#         data = np.array(data_group).flatten()
#         median = np.median(data)
#         ratio = np.round( np.count_nonzero(data==1000)/np.size(data), 2)
#         # ratio_missed.append(ratio)
#         ax1.text(g_num-.27, 1005, 1-ratio, size=10)

#         if bees:
#             data_bees = data.flatten()
#             # randomly strip
#             strip_count = len(data_bees)*.8
#             data_bees = np.delete(data_bees, np.random.choice(len(data_bees), int(strip_count), replace=False))

#             data_below = np.delete(data_bees, np.argwhere(data_bees == 1000))
#             x = beeswarm(data_below, scaling=2)
#             ax1.scatter(g_num + x, data_below, color=cmap(g_num/cmap_range), alpha=1/255)

#             data_edge = np.delete(data_bees, np.argwhere(data_bees < 1000))
#             from scipy.stats import truncnorm # jitter
#             a_trunc, b_trunc, loc, scale = 0, 1000, 1000, 250*ratio
#             a, b = (a_trunc - loc) / scale, (b_trunc - loc) / scale
#             rv = truncnorm(a,b,loc,scale)
#             data_edge = rv.rvs(len(data_edge))
#             x = beeswarm(data_edge, scaling=2)
#             ax1.scatter(g_num + x, data_edge, color=cmap(g_num/cmap_range), alpha=1/255)

#             print(len(data.flatten()), len(data_bees), len(data_below), len(data_edge))

#         if trunc:
#             data = np.delete(data, np.argwhere(data == 1000))

#             # circle represents proportion missed
#             # r = np.sqrt(ratio*2 / np.pi) # area (2 x KDE) to radius
#             # ell = mpatches.Ellipse((g_num, 1150), width=r, height=r*200, angle=0, color=cmap(g_num/cmap_range), alpha=.3)
#             # ax1.add_patch(ell)

#         # fit area to proportion found by iterating width
#         # from shapely.geometry import Polygon
#         # target_area = 400 * (1-ratio)
#         # width = 1-ratio # init guess
#         # error = 51 # init above
#         # l0 = None
#         # while error > 25:
#         #     # print(width, error)

#         #     if l0 is not None:
#         #         # overwrite by fading out previous
#         #         for part in l0["bodies"]:
#         #             part.set_alpha(0)
#         #         l0["cmedians"].set_alpha(0)

#         #     l0 = ax1.violinplot(data, 
#         #                 positions=[g_num],
#         #                 widths=width, # KDE plot area proportional to navigator ratio 
#         #                 showmedians=True, 
#         #                 showextrema=False,
#         #                 # bw_method='silverman',
#         #                 # bw_method=.25,
#         #                 )

#         #     paths = l0["bodies"][0].get_paths()
#         #     area = Polygon(paths[0].vertices[:-1]).area
#         #     error = target_area - area
#         #     if error > 0: width += .025
#         #     else: width -= .025
#         #     error = abs(error)
#         # print(width, error, int(area), 1-ratio, r)

#         l0 = ax1.violinplot(data, 
#                     positions=[g_num],
#                     widths=1-ratio, # KDE width proportional to navigator ratio 
#                     showmedians=True, 
#                     showextrema=False,
#                     # bw_method='silverman',
#                     # bw_method=.25,
#                     )

#         for part in l0["bodies"]:
#             part.set_edgecolor(cmap(g_num/cmap_range))
#             part.set_facecolor(cmap(g_num/cmap_range))
#         l0["cmedians"].set_edgecolor(cmap(g_num/cmap_range))

#         # shift median line to account for those that did not make it to patch (deleted data)
#         median_segment = l0["cmedians"].get_segments()[0]
#         median_segment[:,0] = g_num - .5/2, g_num + .5/2
#         median_segment[:,-1] = median,median
#         l0["cmedians"].set_segments([median_segment])

#         print(f'{group_name}: {int(np.mean(data))}')

#     labs = [group_name for group_name,_ in groups]
#     ax1.set_xticks(np.linspace(0,len(groups)-1,len(groups)))
#     ax1.set_xticklabels(labs)
#     # ax1.set_yticks([0,200,400,600,800,1000,1150])
#     # ax1.set_yticklabels([0,200,400,600,800,1000,'Prop Found'])
#     ax1.set_yticks([0,200,400,600,800,1000])
#     ax1.set_yticklabels([0,200,400,600,800,1000])
#     if scoring == 'dist':
#         ax1.set_ylabel('Time to Find Patch')
#     elif scoring == 'res':
#         ax1.set_ylabel('Resources Collected per Agent')
    
#     if max is not None:
#         ax1.set_ylim(-20,max)
    
#     if title is not None:
#         ax1.set_title(title)

#     if save_name: 
#         plt.savefig(fr'{data_dir}/{save_name}.png', dpi=100)
#     plt.show()


def plot_mult_EA_trends_groups_endonly_sums(groups, bees=True, save_name=None, archive=False):

    # establish load directory
    save_data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    if archive:
        data_dir = Path(__file__).parent.parent / r'data/simulation_data/archive - ISBDDP/'
    else:
        data_dir = save_data_dir

    # init plot details
    fig, ax1 = plt.subplots(figsize=(6,4))

    cmap = plt.get_cmap('plasma')
    cmap_range = len(groups)
    violin_labs = []

    # iterate over each file
    xs = []
    medians = []
    for g_num, (group_name, run_names) in enumerate(groups):
        x = g_num*2
        xs.append(x)

        data_group = []
        for r_num, name in enumerate(run_names):

            with open(fr'{data_dir}/{name}/val_matrix_cen.bin','rb') as f:
                data = pickle.load(f)
            num_pts = np.prod(data.shape)

            if 'median' in save_name:
                sum_type = 'median'
                data_group.append(np.median(data))
            if 'mean' in save_name:
                sum_type = 'mean'
                data_group.append(np.mean(data))
            if 'numfound' in save_name:
                sum_type = 'numfound'
                data_group.append((data<1000).sum()/num_pts)

        data = np.array(data_group).flatten()
        medians.append(np.median(data))

        l0 = ax1.violinplot(data, 
                    positions=[x],
                    widths=1, 
                    showmedians=True, 
                    showextrema=False,
                    )
        if bees:
            x_og = beeswarm(data)
            ax1.scatter(x+x_og, data, color=cmap(g_num/cmap_range), alpha=.3)
        for part in l0["bodies"]:
            part.set_edgecolor(cmap(g_num/cmap_range))
            part.set_facecolor(cmap(g_num/cmap_range))
        l0["cmedians"].set_edgecolor(cmap(g_num/cmap_range))
        color = l0["bodies"][0].get_facecolor().flatten()
        violin_labs.append((mpatches.Patch(color=color), group_name))

    if 'seed' in save_name:
        ax1.set_xlabel('Seed')
        labs = ['1k','10k','20k','30k','40k']
    elif 'feat' in save_name:
        ax1.set_xlabel('CNN Output Size (# Feature Channels)')
        labs = [2,3,4,5,6,7]
    elif 'fnnsize' in save_name:
        ax1.set_xlabel('FNN Size (# Layers x # Nodes)')
        labs = [1,2,4,16,'2x2','2x4','2x16']
    elif 'vis_' in save_name:
        ax1.set_xlabel(r'Visual Resolution ($\upsilon$, # Rays Cast)')
        labs = [6,8,10,12,14,16,18,20,24,32]
    elif 'fov' in save_name:
        ax1.set_xlabel('Field of Vision (Ratio of Total)')
        labs = [.2,.3,.4,.5,.6,.7,.8,.875]
    elif 'dist' in save_name:
        ax1.set_xlabel(r'Distance Scaling Factor ($\sigma$)')
        # labs = [1,.5,.4,.3,.2,.1,0]
        labs = [0,.1,.2,.3,.4,.5,1]

        with open(fr'{data_dir.parent}/nonNN/perfect.bin','rb') as f:
            data = pickle.load(f)
        ax1.hlines(np.median(data), -1, x+1, 'k', linestyle='dotted', alpha=.7)

    ax1.plot(xs, medians, 'k--', alpha=.3)

    ax1.set_xticks(np.linspace(0,len(labs)*2-2,len(labs)))
    ax1.set_xticklabels(labs)

    if sum_type == 'median' or sum_type == 'mean':
        ax1.set_ylabel('Time to Find Patch')
        ax1.set_ylim(100,1020)
    elif sum_type == 'numfound':
        ax1.set_ylabel('Probability Finding Patch by t=1000')
        ax1.set_ylim(-.05,1.05)

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{save_data_dir}/{save_name}.png', dpi=100)
    plt.show()


def plot_mult_EA_trends_groups_endonly_perfect(groups, val=None, save_name=None):

    # establish load directory
    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    # # init plot details
    # fig, ax1 = plt.subplots(figsize=(15,10)) 
    fig, ax1 = plt.subplots(figsize=(6,4)) 
    cmap = plt.get_cmap('plasma')
    cmap_range = len(groups)+1
    # violin_labs = []

    with open(fr'{data_dir}/nonNN/perfect.bin','rb') as f:
        data = pickle.load(f)
    # print(f'average perfect performance: {np.mean(data.flatten())}')

    l0 = ax1.violinplot(data.flatten(), 
                positions=[0],
                widths=1, 
                showmedians=True, 
                showextrema=False,
                )
    for part in l0["bodies"]:
        part.set_edgecolor('k')
        part.set_facecolor('k')
    l0["cmedians"].set_edgecolor('k')
    color = l0["bodies"][0].get_facecolor().flatten()
    violin_labs = [(mpatches.Patch(color=color), 'perfect')]
    
    # iterate over each file
    for g_num, (group_name, run_names) in enumerate(groups):

        data_group = []        
        for r_num, name in enumerate(run_names):

            if val == 'top': filename = 'val_matrix'
            elif val == 'cen': filename = 'val_matrix_cen'

            with open(fr'{data_dir}/{name}/{filename}.bin','rb') as f:
                data = pickle.load(f)
            
            data_group.append(data.flatten())
    
        data = np.array(data_group)
        l0 = ax1.violinplot(data.flatten(), 
                    positions=[g_num+1],
                    widths=1, 
                    showmedians=True, 
                    showextrema=False,
                    )
        for part in l0["bodies"]:
            part.set_edgecolor(cmap((g_num)/cmap_range))
            part.set_facecolor(cmap((g_num)/cmap_range))
        l0["cmedians"].set_edgecolor(cmap((g_num)/cmap_range))
        color = l0["bodies"][0].get_facecolor().flatten()
        violin_labs.append((mpatches.Patch(color=color), group_name))

        print(f'{group_name}: {int(np.mean(data))}')

    # ax1.legend(*zip(*violin_labs), loc='upper left')
    # labs = [group_name for group_name,_ in groups]

    # ax1.xaxis.set_ticklabels([])
    ax1.set_xticks([])
    # labs = ['','perfect', 'WF * 0.5','WF * 0.4','WF * 0.3','WF * 0.2','WF * 0.1', 'no dist scaling']
    # ax1.set_xlabel('Field of Vision (% of total)')
    # ax1.set_xticklabels(labs)
    ax1.set_ylabel('Time to Find Patch')
    # ax1.set_ylim(-20,1020)

    if save_name: 
        # plt.savefig(fr'{data_dir}/{save_name}.png')
        plt.savefig(fr'{data_dir}/{save_name}_perfect.png', dpi=150)
    plt.show()


def plot_mult_EA_trends_randomwalk(run_names, social=False, bees=False, norm_outside=False, clean_outside=False, save_name=None):

    # establish load directory
    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data/nonNN')

    # init plot details
    fig, ax1 = plt.subplots(figsize=(7,4)) 
    # cmap = plt.get_cmap('hsv')
    # cmap_range = len(run_names)
    # violin_labs = []

    diff_coeffs = [0.0005,0.001,0.005,0.01,0.05,0.1,0.5]
    N_RWs = [1,5,10,15,20]
    N_RWs = [
        '1 Rand',
        '5 Rand',
        '10 Rand',
        '15 Rand',
        '20 Rand',
    ]

    plt.xticks(np.arange(0, len(run_names)+2, 1))
    fig.canvas.draw()
    labels = [item.get_text() for item in ax1.get_xticklabels()]

    # iterate over each file
    for r_num, name in enumerate(run_names):

        with open(fr'{data_dir}/{name}.bin','rb') as f:
            data = pickle.load(f)
        data = data[0,:] # remove copies

        if clean_outside:
            data = np.delete(data, np.argwhere(data == 1000)) # clean array

        if bees:
            data_bees = data.flatten()

            if norm_outside:
                num_outside = len(np.argwhere(data_bees == 1000))
                data_bees = np.delete(data_bees, np.argwhere(data_bees == 1000)) # clean array
                
                # build array of normal distributed noise for num outside
                stdev = 50
                noise = np.random.randn(num_outside)*stdev + 1000
                data_bees = np.append(data_bees, noise)
                # print(data_bees.shape)

            x = beeswarm(data_bees)
            ax1.scatter(r_num + x, data_bees, alpha=.4)

        l0 = ax1.violinplot(data.flatten(), 
                    positions=[r_num],
                    widths=1, 
                    showmeans=True, 
                    showmedians=True, 
                    showextrema=False,
                    )
        l0['cmeans'].set_linestyle('dashed')
        l0['cmedians'].set_edgecolor('black')

        if social:
            labels[r_num] = N_RWs[r_num]
        else:
            labels[r_num] = diff_coeffs[r_num]
    
    if social:

        # also add perfect traj
        with open(fr'{data_dir}/perfect.bin','rb') as f:
            data = pickle.load(f)
        print(f'average direct performance: {np.mean(data.flatten())}')

        if bees:
            data_bees = data.flatten()
            x = beeswarm(data_bees)
            ax1.scatter(r_num+1 + x, data_bees, alpha=.4)

        l0 = ax1.violinplot(data.flatten(), 
                    positions=[r_num+1],
                    widths=1, 
                    showmeans=True, 
                    showmedians=True, 
                    showextrema=False,
                    )
        l0['cmeans'].set_linestyle('dashed')
        l0['cmedians'].set_edgecolor('black')
        labels[r_num+1] = '1 Direct'

        # also add trained agent
        data_dir = Path(root_dir, r'data/simulation_data')

        # # all agents (2.5 inits for 40 agents = 100, round up to 3 each for 120)
        # num_inits = 3
        # data_all = []
        # perfs = []
        # for name in [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(40)]:
        #     with open(fr'{data_dir}/{name}/val_matrix_best.bin','rb') as f:
        #         data = pickle.load(f)
        #     print(name, np.mean(data))
        #     perfs.append(np.mean(data))
        #     data_all.append(data[:3])
        # data = np.array(data_all)
        # print(np.array(perfs))
        # print(np.median(np.array(perfs)))

        # # only best
        # name = 'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep17'
        # with open(fr'{data_dir}/{name}/val_matrix_best.bin','rb') as f:
        #     data = pickle.load(f)
        # data = data[:100]
        # print(f'average trained-best performance: {np.mean(data.flatten())}')

        # only median
        name = 'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep28'
        with open(fr'{data_dir}/{name}/val_matrix_best.bin','rb') as f:
            data = pickle.load(f)
        data = data[:100]
        print(f'average trained-best performance: {np.mean(data.flatten())}')

        if bees:
            data_bees = data.flatten()
            x = beeswarm(data_bees)
            ax1.scatter(r_num+2 + x, data_bees, alpha=.4)

        l0 = ax1.violinplot(data.flatten(), 
                    positions=[r_num+2],
                    widths=1, 
                    showmeans=True, 
                    showmedians=True, 
                    showextrema=False,
                    )
        l0['cmeans'].set_linestyle('dashed')
        l0['cmedians'].set_edgecolor('black')
        labels[r_num+2] = '1 Trained'

    ax1.set_xticklabels(labels)
    ax1.set_ylabel('Time (for the First Agent) to Find Patch')

    if social:
        # ax1.set_xlabel('Number of Random Walkers')
        data_dir = Path(root_dir, r'data/simulation_data/nonNN')
    else:
        ax1.set_xlabel('Rotational Diffusion Coefficient')


    plt.savefig(fr'{data_dir}/random{save_name}.png')
    plt.show()
    plt.close()


# ------------------------------- social specific ---------------------------------------- #


def plot_mult_EA_trends_groups_endonly_means(groups, metric_type=None, cmap='berlin', legend=True, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    if cmap == 'by_run':
        fig, ax1 = plt.subplots(figsize=(12,4))
        # fig, ax1 = plt.subplots(figsize=(3,4)) # solo
    else:
        if 'Nall' in save_name:
            fig, ax1 = plt.subplots(figsize=(10,4))
        elif 'flip' in save_name:
            fig, ax1 = plt.subplots(figsize=(6,3.2))
            # fig, ax1 = plt.subplots(figsize=(2,3.2))
        elif cmap == '':
            fig, ax1 = plt.subplots(figsize=(3,3.2))
        else:
            # fig, ax1 = plt.subplots(figsize=(5,4))
            fig, ax1 = plt.subplots(figsize=(4,3.2))

    dist_all = []
    labs_all = []

    for g_num, (group_name, run_names) in enumerate(groups):

        # if cmap == 'by_run':

        #     norm = mpl.colors.Normalize(vmin=0, vmax=len(run_names)-1)
        #     colors = [plt.get_cmap('viridis')(norm(i)) for i in range(len(run_names))]

        #     for r_num, name in enumerate(run_names):
        #         dist = np.array(name_to_metric(name, metric_type))
        #         x = beeswarm(dist)
        #         im = ax1.scatter(g_num*100 + r_num*2 + x, dist, alpha=.01, c=[colors[r_num]], s=5)
        #         ax1.scatter(g_num*100 + r_num*2, np.mean(dist), color='k', s=10)
        #         ax1.scatter(g_num*100 + r_num*2, np.std(dist), color='r', s=10)

        #         # if np.std(dist) > 150:
        #         #     print(f'{name} | std: {np.std(dist)}')
        #     continue

        labs_all.append(group_name)
        # dists = np.array(names_to_metric(run_names, 'all-'+metric_type))
        with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
            dist_dict = pickle.load(f)
        dists = np.array(names_to_metric(run_names, 'all-'+metric_type, dist_dict))
        dist_all.extend(dists)
        # print(group_name, dists.min(), dists.max())

        x = beeswarm(dists)

        if cmap == 'berlin' and 'norm' not in metric_type:
            norm = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=50)
            im = ax1.scatter(g_num*2+x, dists, c=dists, cmap='berlin_r', norm=norm, alpha=.3)
        elif cmap == 'berlin' and 'norm' in metric_type:
            norm = mpl.colors.TwoSlopeNorm(vmin=-.2, vcenter=0, vmax=.2)
            im = ax1.scatter(g_num*2+x, dists, c=dists, cmap='berlin_r', norm=norm, alpha=.3)
        # elif 'dirent' in metric_type:
        #     ax1.scatter(g_num*2+x, dists, c=dists, cmap='plasma', vmin=.2, vmax=.8, alpha=.3)
        elif cmap == 'fit_og':
            data = np.array(names_to_metric(run_names, 'all-time_og'))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=300, vmax=450, alpha=.3)
        # elif cmap == 'fit_NS':
        #     data = np.array(names_to_metric(run_names, 'all-time_nosoc'))
        #     im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=300, vmax=1000, alpha=.3)
        # elif cmap == 'fit_ET':
        #     data = np.array(names_to_metric(run_names, 'dist_exploiter', None))
        #     im = ax1.scatter(g_num*2+x, dists, c=data, cmap='plasma', vmin=200, vmax=500, alpha=.3)
        elif cmap == 'dist_shift_NSET':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3)
            # im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=700, alpha=.3) # dist_distance
        elif cmap == 'dist_shift_OGNS':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            # im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3)
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=-100, vmax=600, alpha=.3)
            # im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=-200, vmax=800, alpha=.3)
        elif cmap == 'dist_shift_ETER':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3)
        elif cmap == 'dist_JSspatial_NSET':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=.2, alpha=.3)
        elif cmap == 'dist_JSspatial_OGNS':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=.2, alpha=.3)
        elif cmap == 'time-locpert-rand':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=700, alpha=.3)
        elif cmap == 'dist-locpert-rand':
            data = np.array(names_to_metric(run_names, 'all'+cmap))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0, vmax=300, alpha=.3)
        elif cmap == 'near_patch':
            with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
                dist_dict = pickle.load(f)
            data = np.array(names_to_metric(run_names, 'all-tXd_near_patch', dist_dict=dist_dict))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0.05, vmax=0.2, alpha=.3)
        elif cmap == 'in_transit':
            with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
                dist_dict = pickle.load(f)
            data = np.array(names_to_metric(run_names, 'all-tXd_in_transit', dist_dict=dist_dict))
            im = ax1.scatter(g_num*2+x, dists, c=data, cmap='viridis', vmin=0.25, vmax=0.5, alpha=.3)
        elif save_name == 'flip':
            im = ax1.scatter(g_num*2+x, dists, c=[g_num/10]*len(dists1), cmap='tab10', alpha=.3)
        elif cmap == '':
            im = ax1.scatter(g_num*2+x, dists, c='k', alpha=.1)

        l0 = ax1.violinplot(dists, 
                    positions=[g_num*2],
                    widths=0.5, 
                    # showmedians=True, 
                    showmeans=True,
                    showextrema=False,
                    # quantiles=[.25,.75],
                    )
        for part in l0["bodies"]:
            part.set_edgecolor('k')
            part.set_facecolor('k')
            part.set_alpha(.05)
        # l0["cmedians"].set_edgecolor('k')
        l0["cmeans"].set_edgecolor('k')

    dist_all = np.array(dist_all).flatten()
    print('all', dist_all.min(), dist_all.max())
    
    if legend:
        if cmap == 'by_run':
            # ax1.set_ylabel('Remaining Distance from Patch')
            # ax1.set_ylim(-15,815)
            ax1.set_ylabel('Time Taken to Reach Patch')
            ax1.set_ylim(-15,1015)
            plt.tight_layout()
            plt.savefig(fr'{data_dir}/{save_name}_{metric_type}_{cmap}.png', dpi=100)
            plt.close()
            return
        elif cmap == 'berlin':
            cbar = ax1.figure.colorbar(im, label='Berlin', extend='both')
        elif cmap == 'fit_og':
            cbar = ax1.figure.colorbar(im, label='Travel Time (OG)', extend='both')
        elif cmap == 'fit_NS':
            cbar = ax1.figure.colorbar(im, label='Travel Time (NS)', extend='both')
        elif cmap == 'dist_shift_NSET':
            cbar = ax1.figure.colorbar(im, label='Travel Time Difference (NS - BEt)', extend='both')
        elif cmap == 'dist_shift_OGNS':
            # cbar = ax1.figure.colorbar(im, label='Travel Time Difference (NS - OG)', extend='both')
            cbar = ax1.figure.colorbar(im, extend='both')
            cbar.set_label(label='Social Deprivation Sensitivity', color='green')
        elif cmap == 'dist_shift_ETER':
            cbar = ax1.figure.colorbar(im, label='Travel Time Difference (BEr - BEt)', extend='both')
        elif cmap == 'dist_JSspatial_NSET':
            cbar = ax1.figure.colorbar(im, label='Directional Divergence', color='red')
        elif cmap == 'dist_JSspatial_OGNS':
            cbar = ax1.figure.colorbar(im, label='Directional Divergence (NS - OG)')
        elif cmap == 'dist-locpert-rand':
            cbar = ax1.figure.colorbar(im, label='Remaining Dist Diff (PP - OG)')
        elif cmap == 'time-locpert-rand':
            cbar = ax1.figure.colorbar(im)
            cbar.set_label(label='Patch Location Sensitivity', color='red')
        elif cmap == 'near_patch':
            cbar = ax1.figure.colorbar(im, label='Prop. Time Spent Near Patch (OG)')
        elif cmap == 'in_transit':
            cbar = ax1.figure.colorbar(im, label='Prop. Time Spent In Transit (OG)')
        if cmap != '':
            cbar.solids.set(alpha=.7)

    if 'Nall' in save_name:
        ax1.set_xlabel('# Direct x # Random')
        labs = labs_all
        divisions = np.array([5.5,10.5,14.5,17.5,19.5])*2
    
    elif 'ag_' in save_name:
        ax1.set_xlabel('Initialization Diameter from Agent (1 Direct x 0 Random)')
        labs = labs_all
    elif 'agNd5' in save_name:
        ax1.set_xlabel('Initialization Diameter from Agent (5 Direct x 0 Random)')
        labs = labs_all
    elif 'res_' in save_name:
        ax1.set_xlabel('Initialization Diameter from Patch (1 Direct x 0 Random)')
        labs = labs_all
    elif 'resNd2' in save_name:
        ax1.set_xlabel('Initialization Diameter from Patch (2 Direct x 0 Random)')
        labs = labs_all
    elif 'resNd5' in save_name:
        ax1.set_xlabel('Initialization Diameter from Patch (5 Direct x 0 Random)')
        labs = labs_all

    elif 'Nd0' in save_name:
        ax1.set_xlabel('# Random')
        labs = labs_all

    elif 'Nrw0' in save_name:
        ax1.set_xlabel('# Direct')
        labs = labs_all

    elif 'flip' in save_name or save_name == 'groups_sc_Nd5':
        labs = labs_all
        plt.xticks(rotation=45, ha="right")

    else:
        ax1.set_xlabel('# Direct x # Random')
        labs = labs_all

    ax1.set_xticks(np.linspace(0,len(labs)*2-2,len(labs)))
    ax1.set_xticklabels(labs)

    if 'dist_shift' in metric_type:
        if 'NSETs' in metric_type:
            ax1.set_ylabel('Travel Time Difference (NS - BEtx5)')
            ax1.set_ylim(-150,650)
        elif 'NSET' in metric_type:
            ax1.set_ylabel('Travel Time Difference (NS - BEt)')
            # ax1.yaxis.label.set_color('forestgreen')
            ax1.set_ylim(-150,650)
        elif 'OGNS' in metric_type:
            # ax1.set_ylabel('Travel Time Difference (NS - OG)')
            ax1.set_ylabel('Social Deprivation Sensitivity')
            ax1.yaxis.label.set_color('forestgreen')
            ax1.set_ylim(-150,650)
        if 'ETERs' in metric_type:
            ax1.set_ylabel('Travel Time Difference (BEr - BEt)x5')
            ax1.set_ylim(-150,800)
        elif 'ETER' in metric_type:
            ax1.set_ylabel('Travel Time Difference (BEr - BEt)')
            ax1.set_ylim(-150,800)
        dist_all = np.array(dist_all)
    elif 'dist_JS' in metric_type:
        if 'NSET' in metric_type:
            ax1.set_ylabel('Directional Divergence')
            ax1.yaxis.label.set_color('red')
        elif 'OGNS' in metric_type:
            ax1.set_ylabel('Directional Divergence (NS - OG)')
        elif 'ETER' in metric_type:
            ax1.set_ylabel('Directional Divergence (BEr - BEt)')
        ax1.set_ylim(-.01,0.43)
    elif 'dist_dirent' in metric_type:
        ax1.set_ylabel('Directedness (NS)')
        ax1.set_ylim(0,0.875)
    elif 'dist_norm' in metric_type:
        ax1.set_ylabel('Normalized Travel Time Difference')
        dist_all = np.array(dist_all)
        # ax1.set_ylim(-200,800)
    elif 'dist_learning_time' in metric_type:
        # ax1.set_ylabel('Mean Time Taken to Reach Patch')
        ax1.set_ylabel('Learning Time to Reach 500 Travel Time')
        ax1.set_ylim(0,1000)
    elif 'dist_distance' in metric_type:
        ax1.set_ylabel('Remaining Distance from Patch')
        ax1.set_ylim(-10,410)
        # ax1.set_ylabel('Mean Distance from Patch')
        # ax1.set_ylim(0,200) # mean
        # ax1.set_ylabel('Standard Distance from Patch')
        # ax1.set_ylim(0,225) # std
        # # print(f'min distance: {np.min(dist_all)} | max distance: {np.max(dist_all)}')
    elif 'dist_std_OG' in metric_type:
        ax1.set_ylabel('Standard Deviation of Travel Time (OG)')
        ax1.set_ylim(0,400)
    elif 'dist_std_NS' in metric_type:
        ax1.set_ylabel('Standard Deviation of Travel Time (NS)')
        ax1.set_ylim(0,400)
    elif 'tXd' in metric_type:
        # dist_all = np.array(dist_all)
        # ax1.set_ylim(dist_all.min(),dist_all.max())
        if 'near_start' in metric_type:
            ax1.set_ylabel('Time Spent near Start')
            ax1.set_ylim(0.13,0.48)
        elif 'near_patch' in metric_type:
            ax1.set_ylabel('Time Spent near Patch')
            ax1.set_ylim(0.15,0.35)
    elif 'time_og' in metric_type:
        ax1.set_ylabel('Travel Time (OG)')
        ax1.set_ylim(200,925)
    elif 'time_nosoc' in metric_type:
        ax1.set_ylabel('Travel Time (NS)')
        # ax1.set_ylim(200,1025)
    elif 'time_exploiter' in metric_type:
        ax1.set_ylabel('Travel Time (BEt)')
        # ax1.set_ylim(200,1025)
    elif 'time-locpert' in metric_type:
        # ax1.set_ylabel('Travel Time Difference (PP - OG)')
        ax1.set_ylabel('Patch Location Sensitivity')
        ax1.set_ylim(0,675)
        ax1.yaxis.label.set_color('red')
    elif 'dist-locpert' in metric_type:
        ax1.set_ylabel('Remaining Dist Difference (PP - OG)')
        ax1.set_ylim(-20,350)
    elif 'dist' in metric_type:
        # ax1.set_ylabel('Mean Time Taken to Reach Patch')
        ax1.set_ylabel('Travel Time (OG)')
        # ax1.set_ylim(200,900)
        ax1.set_ylim(200,1010) # nosoc
    elif 'near_start' in metric_type:
        ax1.set_ylabel('Prop. Time Spent Near Start (OG)')
        ax1.set_ylim(0.05,0.2)

    if 'all' in save_name:
        ax1.vlines(divisions,np.min(dist_all),np.max(dist_all), linestyles='dashed', alpha=.5)

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}_{metric_type}_{cmap}.png', dpi=100)
    plt.show()




def plot_mult_EA_trends_groups_endonly_indivs(groups, plot_type=None, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = root_dir / r'data/simulation_data/'

    if 'Nall' in save_name:
        fig, ax1 = plt.subplots(figsize=(10,4))
    else:
        fig, ax1 = plt.subplots(figsize=(5,4))

    labs_all = []

    num_runs = len(groups[0][1])
    # x_offset = np.arange(0,num_runs)/num_runs
    scale = num_runs*2.25

    for g_num, (group_name, run_names) in enumerate(groups):
        labs_all.append(group_name)

        if 'norm' in plot_type:
            y = []
            for run_name in run_names:
                y1 = name_to_metric(run_name, 'time_og')
                y2 = name_to_metric(run_name, 'time_nosoc')
                y3 = name_to_metric(run_name, 'time_exploiter')
                y4 = name_to_metric(run_name, 'time_explorer')
                y.append((y1,y2,y3,y4))
            y_struc = np.array(y, dtype=[('og', float), ('NS', float), ('BEt', float), ('BEr', float)])
            if 'byOG' in plot_type:
                y_order = np.sort(y_struc, order=['og', 'NS', 'BEt', 'BEr'])
            elif 'byBEt' in plot_type:
                y_order = np.sort(y_struc, order=['BEt', 'og', 'NS', 'BEr'])
            elif 'byNS' in plot_type:
                y_order = np.sort(y_struc, order=['NS', 'og', 'BEt', 'BEr'])

            # for run_name in run_names:
            #     y1 = name_to_metric(run_name, 'dist_og')
            #     y2 = name_to_metric(run_name, 'dist_nosoc')
            #     y3 = name_to_metric(run_name, 'dist_exploiter')
            #     y.append((y1,y2,y3))
            # y_struc = np.array(y, dtype=[('og', float), ('NS', float), ('BEt', float)])
            # if 'byOG' in plot_type:
            #     y_order = np.sort(y_struc, order=['og', 'NS', 'BEt'])
            # elif 'byBEt' in plot_type:
            #     y_order = np.sort(y_struc, order=['BEt', 'og', 'NS'])
            # elif 'byNS' in plot_type:
            #     y_order = np.sort(y_struc, order=['NS', 'og', 'BEt'])

            for i in range(num_runs):
                ax1.plot(g_num*scale + i + np.zeros(4), list(y_order[i]), c='k', alpha=.05)
                ax1.scatter(g_num*scale + i, y_order[i][0], c='forestgreen',    alpha=.7, s=1) # og
                ax1.scatter(g_num*scale + i, y_order[i][1], c='tomato',         alpha=.7, s=1) # NS
                ax1.scatter(g_num*scale + i, y_order[i][2], c='mediumorchid',   alpha=.7, s=1) # BEt
                ax1.scatter(g_num*scale + i, y_order[i][3], c='turquoise',      alpha=.7, s=1) # BEr
        
        elif 'patch600600' in plot_type:

            y = []
            for run_name in run_names:
                y1 = name_to_metric(run_name, 'dist_og')
                y2 = name_to_metric(run_name, 'dist_nosoc')
                y3 = name_to_metric(run_name, 'dist_exploiter')
                y4 = name_to_metric(run_name, 'dist_og_patch600600')
                y5 = name_to_metric(run_name, 'dist_nosoc_patch600600')
                y6 = name_to_metric(run_name, 'dist_exploiter_patch600600')
                y.append((y1,y2,y3,y4,y5,y6))
            y_struc = np.array(y, dtype=[('og', float), ('NS', float), ('BEt', float), ('ogp', float), ('NSp', float), ('BEtp', float)])

            if 'byOG' in plot_type:
                y_order = np.sort(y_struc, order=['og', 'BEt', 'NS', 'ogp', 'BEtp', 'NSp'])
            elif 'byBEt' in plot_type:
                y_order = np.sort(y_struc, order=['BEt', 'og', 'NS', 'BEtp', 'ogp', 'NSp',])
            elif 'byNS' in plot_type:
                y_order = np.sort(y_struc, order=['NS', 'og', 'BEt', 'NSp', 'ogp', 'BEtp'])

            for i in range(num_runs):
                ax1.plot(g_num*scale + i + np.zeros(3), list(y_order[i])[:3], c='k', alpha=.05)
                ax1.scatter(g_num*scale + i, y_order[i][0], c='forestgreen',    alpha=.7, s=1) # og
                ax1.scatter(g_num*scale + i, y_order[i][1], c='tomato',         alpha=.7, s=1) # NS
                ax1.scatter(g_num*scale + i, y_order[i][2], c='mediumorchid',   alpha=.7, s=1) # BEt
                ax1.plot(g_num*scale + 42 + i + np.zeros(3), list(y_order[i])[3:], c='k', alpha=.05)
                ax1.scatter(g_num*scale + 42 + i, y_order[i][3], c='forestgreen',    alpha=.7, s=1, facecolors=None) # og
                ax1.scatter(g_num*scale + 42 + i, y_order[i][4], c='tomato',         alpha=.7, s=1, facecolors=None) # NS
                ax1.scatter(g_num*scale + 42 + i, y_order[i][5], c='mediumorchid',   alpha=.7, s=1, facecolors=None) # BEt

                print(g_num*scale+i, g_num*scale + 42 + i)

    # if 'Nall' in save_name:
    #     divisions = np.array([5.5,10.5,14.5,17.5,19.5])*scale
    #     ax1.vlines(divisions,0,1000, linestyles='dashed', alpha=.5)

    # ax1.set_xlabel('# Direct x # Random')
    labs = labs_all
    ax1.set_xticks(np.linspace(0,len(labs)*scale-scale,len(labs)) + num_runs/2)
    ax1.set_xticklabels(labs)

    ax1.set_ylabel('Travel Time')
    ax1.set_ylim(200,1010)
    # ax1.set_ylabel('Remaining Distance from Patch')
    # ax1.set_ylim(-10, 420)

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}_indivs-{plot_type}.png', dpi=100)
    plt.show()


def plot_mult_EA_trends_groups_endonly_indivs_stdevTT(runs, order_type=None, dist_type=None, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = root_dir / r'data/simulation_data/'

    fig, ax1 = plt.subplots(figsize=(10,4))

    num_runs = len(runs)
    scale = num_runs*2.25

    data = []
    for g_num, run_name in enumerate(runs):
        order = name_to_metric(run_name, order_type)
        dist = name_to_metric(run_name, dist_type)
        data.append([order,dist])

    data.sort(key=lambda data: data[0]) # sort by avgs
    data_only_dists = np.array([x[1] for x in data]) # discard avgs

    means = np.mean(data_only_dists, axis=1)
    plt.scatter(np.arange(num_runs), means, color='k', s=5, alpha=.7)

    # upper = np.percentile(data_only_dists, 85, axis=1)
    # lower = np.percentile(data_only_dists, 15, axis=1)
    # plt.fill_between(np.arange(num_runs), lower, upper, color='cornflowerblue', alpha=0.6, label='Solid Area')

    stds = np.std(data_only_dists, axis=1)
    plt.fill_between(np.arange(num_runs), means-stds, means+stds, color='cornflowerblue', alpha=0.6, label='Solid Area')

    # num_reps = len(data_only_dists[0])
    # for i,dist in enumerate(data_only_dists):
        # ax1.scatter(np.ones(num_reps)*i, dist, color='k', alpha=0.01)

    # l0 = ax1.violinplot(data_only_dists.T, 
    #             positions=np.arange(num_runs),
    #             widths=1,
    #             showmeans=True,
    #             showextrema=False,
    #             )
    # for part in l0["bodies"]:
    #     part.set_edgecolor('k')
    #     part.set_facecolor('k')
    #     part.set_alpha(.05)
    # l0["cmeans"].set_edgecolor('k')

    ax1.set_ylabel(f'Travel Time ({dist_type[-2:]})')
    ax1.set_ylim(0,1000)
    ax1.set_xticks([])
    ax1.set_xticklabels('')
    if order_type == 'dist_shift_OGNS':
        ax1.set_xlabel('All Runs, Sorted by SDS')
    elif order_type == 'time-locpert-rand':
        ax1.set_xlabel('All Runs, Sorted by PLS')

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}_indivs_stdevTT-{order_type}_{dist_type}.png', dpi=100)
    plt.show()


def plot_mult_EA_trends_groups_endonly_means_varytest(groups, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    fig, ax1 = plt.subplots(figsize=(4,3.2))

    tests = [
        'time_og',
        'time_exploiter',
        'time_exploiters',
    ]
    cmap = plt.cm.viridis(np.linspace(0, 1, 3))

    labs_all = []
    for g_num, (group_name, run_names) in enumerate(groups):
        labs_all.append(group_name)

        for i,test in enumerate(tests):
            dists = np.array(names_to_metric(run_names, 'all-'+test))

            x = beeswarm(dists)
            im = ax1.scatter(g_num*3+x + (i-1)*.75, dists, color=cmap[i], alpha=.1)

            l0 = ax1.violinplot(dists, 
                        positions=[g_num*3 + (i-1)*.75],
                        widths=0.33,
                        showmeans=True,
                        showextrema=False,
                        )
            for part in l0["bodies"]:
                part.set_edgecolor('k')
                part.set_facecolor('k')
                part.set_alpha(.05)
            l0["cmeans"].set_edgecolor('k')

    labs = labs_all
    ax1.set_xticks(np.linspace(0,len(labs)*3-3,len(labs)))
    ax1.set_xticklabels(labs)
    plt.xticks(rotation=45, ha="right")

    ax1.set_ylabel('Travel Time')
    ax1.set_ylim(200,900)

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/{save_name}.png', dpi=100)


def mult_perturb_by_fit(groups, metric_type1, metric_type2, plot_type, save_name):

    root_dir = Path(__file__).parent.parent
    data_dir = root_dir / r'data/simulation_data/'

    fig, ax1 = plt.subplots(figsize=(3,3))

    size = 10
    alpha = 0.3

    cut = []
    nav = []
    hyb = []
    fol = []
    for g_num, (group_name, run_names) in enumerate(groups):

        for name in run_names:
            OG = name_to_metric(name, 'time_og')

            if plot_type == 'OGNS':
                x = OG
                y = name_to_metric(name, 'time_nosoc')
                ax1.set_xlabel('Time to Find Patch (OG)')
                ax1.set_ylabel('Time to Find Patch (NS)')
            # elif plot_type == 'NSET':
            #     x = name_to_metric(name, 'time_nosoc')
            #     y = name_to_metric(name, 'time_exploiter')
            #     ax1.set_xlabel('Time to Find Patch (NS)')
            #     ax1.set_ylabel('Time to Find Patch (ET)')
            elif plot_type == 'ETER':
                x = name_to_metric(name, 'time_exploiter')
                y = name_to_metric(name, 'time_explorer')
                ax1.set_xlabel('Time to Find Patch (ET)')
                ax1.set_ylabel('Time to Find Patch (ER)')
            elif plot_type == 'OGPP':
                x = OG
                y = name_to_metric(name, 'time_locpert-rand')
                ax1.set_xlabel('Time to Find Patch (OG)')
                ax1.set_ylabel('Time to Find Patch (PP)')
            # elif plot_type == 'dist_OGNS':
            #     x = name_to_metric(name, 'dist_nosoc')
            #     y = name_to_metric(name, 'dist_og')
            #     ax1.set_xlabel('Remaining Dist from Patch (NS)')
            #     ax1.set_ylabel('Remaining Dist from Patch (OG)')
            # elif plot_type == 'dist_NSET':
            #     x = name_to_metric(name, 'dist_nosoc')
            #     y = name_to_metric(name, 'dist_exploiter')
            #     ax1.set_xlabel('Remaining Dist from Patch (NS)')
            #     ax1.set_ylabel('Remaining Dist from Patch (ET)')
            # elif plot_type == 'dist_ETER':
            #     x = name_to_metric(name, 'dist_exploiter')
            #     y = name_to_metric(name, 'dist_explorer')
            #     ax1.set_xlabel('Remaining Dist from Patch (ET)')
            #     ax1.set_ylabel('Remaining Dist from Patch (ER)')
            elif plot_type == 'init-ETER':
                with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
                    dist_dict = pickle.load(f)
                x = name_to_metric(name, 'tXd_near_start', dist_dict=dist_dict)
                y = name_to_metric(name, 'dist_shift_ETER')
                ax1.set_xlabel('Proportion Time Spent Near Init')
                ax1.set_ylabel('Travel Time Difference (BEr - BEt)')
            elif plot_type == 'timeOG-learntime':
                x = OG
                y = name_to_metric(name, 'learning_time')
                ax1.set_xlabel('Travel Time (OG)')
                ax1.set_ylabel('Learning Time')

            metric1 = name_to_metric(name, metric_type1)
            metric2 = name_to_metric(name, metric_type2)

            # if OG >= 473:
            #     cut.append((x,y))
            if metric1 < 100 and metric2 > 495:
                nav.append((x,y))
            elif metric1 > 502 and metric2 < 181:
                fol.append((x,y))
            else:
                hyb.append((x,y))

    cut = np.array(cut)
    nav = np.array(nav)
    hyb = np.array(hyb)
    fol = np.array(fol)

    print(cut.shape, nav.shape, hyb.shape, fol.shape)

    all = np.concatenate([cut,nav,hyb,fol])
    min_x = np.min(all[:,0])
    max_x = np.max(all[:,0])
    min_y = np.min(all[:,1])
    max_y = np.max(all[:,1])

    # ax1.plot([min_x,max_x],[min_y,max_y], 'k--', alpha=.5) # no corr line
    ax1.plot([min_x,max_x],[min_x,max_x], 'k--', alpha=.5) # no corr line

    ax1.set_xlim(200,700)
    ax1.set_ylim(200,1020)

    if len(cut) > 0:
        ax1.scatter(cut[:,0], cut[:,1], c='gray', s=size, alpha=alpha)
    if len(nav) > 0:
        ax1.scatter(nav[:,0], nav[:,1], c='cornflowerblue', s=size, alpha=alpha)
    if len(hyb) > 0:
        ax1.scatter(hyb[:,0], hyb[:,1], c='mediumorchid', s=size, alpha=alpha)
    if len(fol) > 0:
        ax1.scatter(fol[:,0], fol[:,1], c='orange', s=size, alpha=alpha)

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/{save_name}_pertfit_{plot_type}.png', dpi=100)
    plt.close()


def plot_ternary(groups, save_name):

    root_dir = Path(__file__).parent.parent
    data_dir = root_dir / r'data/simulation_data/'

    data = []
    for g_num, (group_name, run_names) in enumerate(groups):

        nav = 0
        hyb = 0
        fol = 0
        for name in run_names:
            extra = int(group_name[0]) # num_dir

            OG = name_to_metric(name, 'time_og')
            NS = name_to_metric(name, 'time_nosoc')
            PP = name_to_metric(name, 'time_locpert-rand')
            # if OG >= 473:
            #     continue
            if (NS-OG) < 100 and (PP-OG) > 495:
                nav += 1
            elif (NS-OG) > 502 and (PP-OG) < 181:
                fol += 1
            else:
                hyb += 1
        data.append([nav,hyb,fol,extra])

    data = np.array(data)
    nav_all = data[:,0]
    hyb_all = data[:,1]
    fol_all = data[:,2]
    extra_all = data[:,3]

    print(nav_all.min(),nav_all.max())

    import mpltern
    fig = plt.figure(figsize=(4,4))
    ax = fig.add_subplot(projection="ternary")
    ax.grid()

    ax.scatter(nav_all,hyb_all,fol_all, c=extra_all, zorder=2)

    ax.set_tlabel('Indiv Nav', fontsize=12, fontweight='bold')
    ax.set_llabel('Hybrid', fontsize=12, fontweight='bold')
    ax.set_rlabel('Follower', fontsize=12, fontweight='bold')

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/{save_name}_ternary.png', dpi=100)
    plt.close()



def plot_mult_EA_trends_groups_2D(groups, metric_type1=None, metric_type2=None, color_type=None, cbar=True, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    # fig, ax1 = plt.subplots(figsize=(5,5)) # full fig
    # fig, ax1 = plt.subplots(figsize=(4,4.5)) # full fig w/o cbar
    # fig, ax1 = plt.subplots(figsize=(4,4)) # perturb figs
    fig, ax1 = plt.subplots(figsize=(3.33,4)) # perturb figs w/o cbar

    labs_all = []
    legs_all = []

    dists1_all = []
    dists2_all = []
    fits_all = []
    data_all = []
    xs,ys = [],[]
    for g_num, (group_name, run_names) in enumerate(groups):
        labs_all.append(group_name)

        dist1_group = []
        dist2_group = []
        fits_group = []
        for r_num, name in enumerate(run_names):

            # if name_to_metric(name, 'time_og') >= 473:
            #     dist1_group.append(None)
            #     dist2_group.append(None)
            #     fits_group.append(None)
            #     continue

            dist1 = name_to_metric(name, metric_type1)
            dist2 = name_to_metric(name, metric_type2)
            dist1_group.append(dist1)
            dist2_group.append(dist2)
            fit = name_to_metric(name, 'time_og')
            fits_group.append(fit)

            names = [
                'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep37', # no perf + no spatial
                'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep18', # spatial only
                'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep35', # perf only (BD)
                'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep33', # perf + weak spatial (hybrid)
                'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep31', # perf + strong spatial + all discernment
                # 'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep18', # perf + strong spatial + some discernment
                # nocoll
                # 'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep30', # perf + low spatial
                # 'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep33', # perf + med spatial
                # 'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep25', # perf + strong spatial
                # 'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep0', # perf + strong spatial
                'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep18', # above-center
                'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep39', # center
                'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep33', # below-center
                # collinput
                # 'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep34', # perf + low spatial
                # 'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep16', # perf + med spatial
                # 'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep31', # perf + strong spatial
                'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep14', # above-center
                'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep11', # center
                'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep7', # below-center
                # Sinit
                # 'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep9', # perf + low spatial
                # 'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep4', # perf + med spatial
                # 'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep35', # perf + strong spatial
                'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep34', # above-center
                'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep21', # center
                'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep31', # below-center
                # 6x1
                # 'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep27', # perf + low spatial
                # 'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep25', # perf + med spatial
                # 'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep19', # perf + strong spatial
                # 'sc_N6x1_5-15_NRW0_CNN14_FNN16_vis8_SinitAg100_rep9',
                # 'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep5',
                # 'sc_N6x1_15-5_NRW0_CNN14_FNN16_vis8_SinitAg100_rep32',
                # 'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep24',
                # 'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep22',
                # 'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep15',
            ]
            # if name in names:
            #     print(name, round(dist1,2), round(dist2,2))
            #     # print(name, round(dist1,1), dist2, int(name_to_metric(name, 'time_og')))

            # if dist1 < 250 and dist2 < 250: # near origin
            # if dist1 > 200 and dist2 > 500: # top-right
            # if dist1 > 100 and dist1 < 300 and dist2 < 300: # bottom
            # if dist1 > 50 and dist1 < 200 and dist2 > 425 and dist2 < 475: # above-center
            # if dist1 > 300 and dist1 < 450 and dist2 > 250 and dist2 < 350: # center
            # if dist1 > 450 and dist1 < 600 and dist2 > 200 and dist2 < 300: # below-center
            # if dist2 > 110 and dist2 < 160 and 'N6' in name: # bottom-right
            # if dist1 > 740 and dist2 < 50 and 'N6' in name: # bottom-right
            # if dist1 < 100 and dist2 < 250: # tail
            # if dist1 > 250 and dist1 < 500 and dist2 < 100: # tail
            # if dist1 > 0 and dist1 < 250 and dist2 < 280: # right-tail
            # if dist1 > 150 and dist1 < 250 and dist2 < 200: # right-tail
            # if dist1 < -450:
            #     fit_og = int(name_to_metric(name, 'time_og'))
            #     fit_ns = int(name_to_metric(name, 'time_nosoc'))
            #     fit_pp = int(name_to_metric(name, 'time_locpert-rand'))
            #     print(name, int(dist1), int(dist2), fit_og, fit_ns, fit_pp)

            # fit_og = int(name_to_metric(name, 'time_og'))
            # fit_ns = int(name_to_metric(name, 'time_nosoc'))
            # fit_pp = int(name_to_metric(name, 'time_locpert-rand'))
            # print(name, int(dist1), int(dist2), fit_og, fit_ns, fit_pp)

        # key_pts = [ # OG
        #     ('i',   -60,    575), # sensitivities
        #     ('ii',  -66,    340),
        #     ('iii', 418,    362),
        #     ('iv',  578,    207),
        #     ('v',   597,    81),
        #     # # ('X',   330,    515),
        #     # # ('Y',   256,    283),
        #     # ('i',   -.18,    1.68), # norm
        #     # ('ii',  -.20,    1.03),
        #     # ('iii', 1.02,    0.88),
        #     # ('iv',  1.79,    0.64),
        #     # ('v',   1.52,    0.21),
        #     # ('i',   281,    917), # no OG
        #     # ('ii',  263,    670),
        #     # ('iii', 829,    774),
        #     # ('iv',  901,    531),
        #     # ('v',   991,    475),
        # ]
        # key_pts = [ # nocoll
        #     ('i',   121, 465), # sensitivities
        #     ('ii',  425, 266),
        #     ('iii', 710, 190),
        #     # ('i',   0.50, 1.91), # norm
        #     # ('ii',  1.85, 1.20),
        #     # ('iii', 2.91, 0.78),
        #     # ('i',   364, 709), # no OG
        #     # ('ii',  656, 503),
        #     # ('iii', 953, 434),
        # ]
        # key_pts = [ # collinput
        #     ('i',   159, 462), # sensitivities
        #     ('ii',  403, 331),
        #     ('iii', 480, 202),
        #     # ('i',   0.60, 1.73), # norm
        #     # ('ii',  1.32, 1.08),
        #     # ('iii', 1.65, 0.70),
        #     # ('i',   426, 730), # no OG
        #     # ('ii',  709, 637),
        #     # ('iii', 770, 493),
        # ]
        # key_pts = [ # SinitAg100
        #     ('i',   154, 444), # sensitivities
        #     ('ii',  437, 341),
        #     ('iii', 651, 134),
        #     # ('i',   0.47, 1.35), # norm
        #     # ('ii',  1.35, 1.06),
        #     # ('iii', 1.90, 0.39),
        #     # ('i',   482, 773), # no OG
        #     # ('ii',  760, 664),
        #     # ('iii', 993, 477),
        # ]
        # key_pts = [ # SinitAg100 + N6x1
        #     ('i',   -87, 403),
        #     # ('ii',  -66, 307), #34
        #     # ('ii',  -27, 211), #20
        #     ('ii',  -30, 272), #5
        #     ('iii', 223, 124),
        # ]
        # for n,x,y in key_pts:
        #     ax1.scatter(x,y, alpha=1, s=15, edgecolor='darkslategrey', facecolor='None', marker='D', zorder=100)

            # if n == 'i' or n == 'ii': # coll
            #     ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(-15,-4), textcoords='offset points')
            # else:
            #     ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(5,-4), textcoords='offset points')

            # ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(5,-4), textcoords='offset points')
            # # ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(-15,-4), textcoords='offset points')

            # if n == 'ii':
            #     ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(-10,-5), textcoords='offset points')
            # elif n == 'iii':
            #     ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(-15,-5), textcoords='offset points')
            # else:
            #     ax1.annotate(n,(x,y), color='darkslategrey', fontsize=12, xytext=(5,-5), textcoords='offset points')

        if len(dist1_group) == 0:
            pass
        else:
            dists1 = np.array([x for x in dist1_group if x is not None])
            dists2 = np.array([x for x in dist2_group if x is not None])
            dists1_all.extend(dists1)
            dists2_all.extend(dists2)
            fits = np.array([x for x in fits_group if x is not None])
            fits_all.extend(fits)

            label = ''
            if color_type == '':
                if 'all' in save_name:
                    im = ax1.scatter(dists1, dists2, c='k', alpha=.07, s=10)
                else:
                    im = ax1.scatter(dists1, dists2, c='k', alpha=.1, s=10)
            elif 'heatmap' in color_type:
                if 'fit_OG' in color_type:
                    data = np.array(names_to_metric(run_names, 'all_time_og'))
                else:
                    data = np.array([0])
                pass
            elif color_type == 'COM':
                x = np.mean(dists1)
                y = np.mean(dists2)
                xs.append(x)
                ys.append(y)

                # # min-max/invert fitogs
                # fitog_min = np.min([x for x in fitogs if x is not None])
                # fitog_max = np.max([x for x in fitogs if x is not None])
                # weights = [(fitog - fitog_min)/(fitog_max - fitog_min) for fitog in fitogs if fitog is not None]
                # weights = [1 - w for w in weights]
                # # weighted average 
                # x = np.average([x for x in dists1 if x is not None], weights=weights)
                # y = np.average([x for x in dists2 if x is not None], weights=weights)

                if 'ag' in save_name:
                    if group_name[0] == 'A':
                        im = ax1.scatter(x,y, c=4, cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20)
                    else:
                        im = ax1.scatter(x,y, c=int(group_name[0]), cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20)
                    ax1.annotate(group_name,(x,y), alpha=.3)
                    label = 'Init Diameter from Agent'
                elif 'res' in save_name:
                    if group_name[0] == 'A':
                        im = ax1.scatter(x,y, c=4, cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20)
                    else:
                        im = ax1.scatter(x,y, c=int(group_name[0]), cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20)
                    ax1.annotate(group_name,(x,y), alpha=.3)
                    label = 'Init Diameter from Patch'
                elif 'varycoll' in save_name:
                    im = ax1.scatter(x,y, c=int(group_name[-1]), cmap='viridis', vmin=0, vmax=2, alpha=.7, s=20)
                    ax1.annotate(group_name[:-1],(x,y), alpha=.3)
                    label = ''
                elif 'Nd0' in save_name:
                    im = ax1.scatter(x,y, c=int(group_name), cmap='viridis', vmin=0, vmax=20, alpha=.7, s=20) #rand
                    ax1.annotate(group_name,(x,y), alpha=.3)
                    label = '# Random'
                else:
                    im = ax1.scatter(x,y, c=int(group_name[0]), cmap='viridis', vmin=0, vmax=5, alpha=.7, s=20) #dir
                    ax1.annotate(group_name,(x,y), alpha=.3)
                    label = '# Direct'

            elif color_type == 'num_X_COM':
                x = np.mean(dists1)
                y = np.mean(dists2)

                # total_num = int(group_name[0]) + int(group_name[2:]) # Nd + Nr = 5
                # if total_num == 5: 
                #     xs.append(x)
                #     ys.append(y)
                ran_num = int(group_name[2:]) # Nr = 0
                if ran_num == 0: 
                    xs.append(x)
                    ys.append(y)
                # xs.append(x) # perturb figs
                # ys.append(y)

                if 'ag' in save_name:
                    if group_name[0] == 'A':
                        im0 = ax1.scatter(dists1, dists2, c=[4]*len(dists1), cmap='viridis', vmin=0, vmax=4, alpha=.3, s=10)
                        im = ax1.scatter(x,y, c=4, cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20, edgecolor='darkslategrey')
                    else:
                        im0 = ax1.scatter(dists1, dists2, c=[int(group_name[0])]*len(dists1), cmap='viridis', vmin=0, vmax=4, alpha=.3, s=10)
                        im = ax1.scatter(x,y, c=int(group_name[0]), cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20, edgecolor='darkslategrey')
                    label = 'Init Diameter from Agent'
                elif 'res' in save_name:
                    if group_name[0] == 'A':
                        im0 = ax1.scatter(dists1, dists2, c=[4]*len(dists1), cmap='viridis', vmin=0, vmax=4, alpha=.3, s=10)
                        im = ax1.scatter(x,y, c=4, cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20, edgecolor='darkslategrey')
                    else:
                        im0 = ax1.scatter(dists1, dists2, c=[int(group_name[0])]*len(dists1), cmap='viridis', vmin=0, vmax=4, alpha=.3, s=10)
                        im = ax1.scatter(x,y, c=int(group_name[0]), cmap='viridis', vmin=0, vmax=4, alpha=.7, s=20, edgecolor='darkslategrey')
                    label = 'Init Diameter from Patch'
                elif 'Nd0' in save_name:
                    im0 = ax1.scatter(dists1, dists2, c=[int(group_name)]*len(dists1), cmap='viridis', vmin=1, vmax=20, alpha=.3, s=10)
                    im = ax1.scatter(x,y, c=int(group_name), cmap='viridis', vmin=1, vmax=20, alpha=.7, s=20, edgecolor='darkslategrey')
                    label = '# Random'
                elif 'Nrw0' in save_name:
                    im0 = ax1.scatter(dists1, dists2, c=[int(group_name)]*len(dists1), cmap='viridis', vmin=1, vmax=20, alpha=.3, s=10)
                    im = ax1.scatter(x,y, c=int(group_name), cmap='viridis', vmin=1, vmax=20, alpha=.7, s=20, edgecolor='darkslategrey')
                    label = '# Direct'
                elif 'flip' in save_name:
                    if g_num < 5:
                        im0 = ax1.scatter(dists1, dists2, c=[g_num/10]*len(dists1), cmap='tab10', vmin=0, vmax=1, alpha=.3, s=10)
                        im = ax1.scatter(x,y, c=g_num/10, cmap='tab10', vmin=0, vmax=1, alpha=1, s=20)
                    else:
                        im0 = ax1.scatter(dists1, dists2, c='k', alpha=.3, s=10)
                        im = ax1.scatter(x,y, c='k', alpha=.7, s=20, edgecolor='darkslategrey')
                    label = ''
                    legs_all.append(im0)
                else:
                    im0 = ax1.scatter(dists1, dists2, c=[int(group_name[0])]*len(dists1), cmap='viridis', vmin=0, vmax=5, alpha=.3, s=10)
                    # if total_num == 5:
                    if ran_num == 0:
                        im = ax1.scatter(x,y, c=int(group_name[0]), cmap='viridis', vmin=0, vmax=5, alpha=1, s=20, edgecolor='darkslategrey')
                        # dot_color = im.get_facecolors()
                        # x_std = np.std(dists1_list)
                        # y_std = np.std(dists2_list)
                        # ax1.vlines(x, y-y_std, y+y_std, color=dot_color, linewidth=1, linestyle='dashed', zorder=0)
                        # ax1.hlines(y, x-x_std, x+x_std, color=dot_color, linewidth=1, linestyle='dashed', zorder=0)
                    label = '# Direct'
            # elif color_type == 'num_direct':
            #     im = ax1.scatter(dists1, dists2, c=[int(group_name[0])]*len(run_names), cmap='viridis', vmin=0, vmax=5, alpha=.3, s=10)
            #     label = '# Direct'
            # elif color_type == 'num_rand':
            #     im = ax1.scatter(dists1, dists2, c=[int(group_name[2:])]*len(run_names), cmap='viridis', vmin=0, vmax=5, alpha=.3, s=10)
            #     # im = ax1.scatter(dists1, dists2, c=[int(group_name[2:])]*len(run_names), cmap='viridis', vmin=0, vmax=20, alpha=.3, s=10)
            #     label = '# Random'
            # elif color_type == 'num_total':
            #     im = ax1.scatter(dists1, dists2, c=[int(group_name[0])+int(group_name[2])]*len(run_names), cmap='plasma', vmin=0, vmax=5, alpha=.3, s=10)
            elif color_type == 'learning_time':
                data = np.array(names_to_metric(run_names, 'all_learning_time'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=500, alpha=.3, s=10)
            elif color_type == 'dirent_NS':
                data = np.array(names_to_metric(run_names, 'all_dirent_NS'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=.8, alpha=.3, s=10)
                label = 'Directedness (NS)'
            elif color_type == 'fit_OG':
                data = np.array(names_to_metric(run_names, 'all_time_og'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=225, vmax=450, alpha=.3, s=10) # w.threshold
                # im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=225, vmax=600, alpha=.3, s=10) # all
                label = 'Travel Time (OG)'
            elif color_type == 'fit_NS':
                data = np.array(names_to_metric(run_names, 'all_time_nosoc'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=200, vmax=1000, alpha=.3, s=10)
                label = 'Travel Time (NS)'
            elif color_type == 'fit_PP':
                data1 = np.array(names_to_metric(run_names, 'all_time-locpert-rand'))
                data2 = np.array(names_to_metric(run_names, 'all_time_og'))
                data = data1 + data2
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=250, vmax=1000, alpha=.3, s=10)
                label = 'Travel Time (NS)'
            elif color_type == 'fit_ET':
                data = np.array(names_to_metric(run_names, 'all_time_exploiter'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=200, vmax=500, alpha=.3, s=10)
            elif color_type == 'fit_ER':
                data = np.array(names_to_metric(run_names, 'all_time_explorer'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=200, vmax=500, alpha=.3, s=10)
            elif color_type == 'std_OG':
                data = np.array(names_to_metric(run_names, 'all_std_OG'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=100, vmax=350, alpha=.3, s=10)
                label = 'StDev{ Travel Time (OG) }'
            elif color_type == 'std_NS':
                data = np.array(names_to_metric(run_names, 'all_std_NS'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=100, vmax=350, alpha=.3, s=10)
                label = 'StDev{ Travel Time (NS) }'
            elif color_type == 'std_PP':
                data = np.array(names_to_metric(run_names, 'all_std_PP'))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=100, vmax=350, alpha=.3, s=10)
                label = 'StDev{ Travel Time (PP) }'
            elif color_type == 'Sinit_dist':
                if 'Ag' in group_name:
                    im = ax1.scatter(dists1, dists2, c=[int(group_name[6])]*len(run_names), cmap='viridis', vmin=1, vmax=4, alpha=.3, s=10)
                elif 'Res' in group_name:
                    im = ax1.scatter(dists1, dists2, c=[int(group_name[7])]*len(run_names), cmap='viridis', vmin=1, vmax=4, alpha=.3, s=10)
            elif color_type == 'dist_shift_OGNS':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                norm = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=50)
                im = ax1.scatter(dists1, dists2, c=data, cmap='berlin_r', norm=norm, alpha=.3, s=10)
                label = 'Travel Time Difference (NS - OG)'
            elif color_type == 'dist_shift_NSER':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3, s=10)
                label = 'Travel Time Difference (NS - BEr)'
            elif color_type == 'dist_shift_ETER':
                from matplotlib import colors 
                vir = plt.cm.viridis(np.linspace(0, 1, 256))
                red = plt.cm.Reds(np.linspace(0, 1, 256))[-50]
                fade = colors.LinearSegmentedColormap.from_list('', [vir[0], red], N=256)
                fade_arr = fade(np.linspace(.75,0,256))
                virfade = colors.LinearSegmentedColormap.from_list('', np.vstack((fade_arr, vir)))
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                norm = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=600)
                im = ax1.scatter(dists1, dists2, c=data, cmap=virfade, norm=norm, alpha=.3, s=10)
                label = 'Travel Time Difference (BEr - BEt)'
            elif color_type == 'dist_JSspatial_OGNS':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=0.3, alpha=.3, s=10)
                label = 'Spatial Divergence (NS - OG)'
            elif color_type == 'dist_JSspatial_NSET':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0.05, vmax=0.3, alpha=.3, s=10)
                label = 'Spatial Divergence (NS - BEt)'
            elif color_type == 'dist_JSspatial_ETER':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=0.45, alpha=.3, s=10)
                label = 'Spatial Divergence (BEr - BEt)'
            elif color_type == 'dist_shift_Nd+2':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=150, alpha=.3, s=10)
                label = 'Travel Time Difference (ND+2 - OG)'
            elif color_type == 'dist_shift_Nr+2':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=150, alpha=.3, s=10)
                label = 'Travel Time Difference (NR+2 - OG)'
            elif color_type == 'dist_shift_NSETs':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                # norm = mpl.colors.TwoSlopeNorm(vmin=-100, vcenter=0, vmax=200)
                # im = ax1.scatter(dists1, dists2, c=data, cmap='berlin_r', norm=norm, alpha=.3, s=10)
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=750, alpha=.3, s=10)
                label = 'Travel Time Difference (NS - BEtx5)'
            elif color_type == 'dist_shift_ETERs':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                # norm = mpl.colors.TwoSlopeNorm(vmin=-100, vcenter=0, vmax=200)
                # im = ax1.scatter(dists1, dists2, c=data, cmap='berlin_r', norm=norm, alpha=.3, s=10)
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=750, alpha=.3, s=10)
                label = 'Travel Time Difference (BEr - BEt)x5'
            elif color_type == 'dist_JSspatial_NSETs':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=0.45, alpha=.3, s=10)
                label = 'Directional Divergence (NS - BEtx5)'
            elif color_type == 'dist_JSspatial_ETERs':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=0.45, alpha=.3, s=10)
                label = 'Directional Divergence (BEr - BEt)x5'
            elif color_type == 'dist_JSspatial_Nd+2':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=0.15, alpha=.3, s=10)
                label = 'Directional Divergence (ND+2 - OG)'
            elif color_type == 'dist_nosoc':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                lo = 5
                hi = 350
                im = ax1.scatter(dists1[data<=lo], dists2[data<=lo], c='cornflowerblue', alpha=.5, s=10)
                im = ax1.scatter(dists1[(data>lo) & (data<=hi)], dists2[(data>lo) & (data<=hi)], c='mediumorchid', alpha=.5, s=10)
                im = ax1.scatter(dists1[data>hi], dists2[data>hi], c='orange', alpha=.5, s=10)
                label = 'Remaining Distance from Patch'
            elif color_type == 'dist_nosoc-vir':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3, s=10)
                label = 'Remaining Distance from Patch'
                # im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=150, alpha=.3, s=10)
                # label = 'Standard Distance from Patch'
                # data = data > 1
                # # im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=100, alpha=.3, s=10)
                # im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', norm=mpl.colors.LogNorm(vmin=1, vmax=400), alpha=.3, s=10)
                # label = 'Remaining Distance to Patch'
                # print(f'{group_name}: {np.sum(data<1)} out of {len(data)}')
            elif color_type == 'dist-diff_OGNS':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3, s=10)
                label = 'Remaining Dist Difference (NS - OG)'
            elif color_type == 'dist-diff_NSET':
                data = np.array(names_to_metric(run_names, 'all'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=400, alpha=.3, s=10)
                label = 'Distance Difference (NS - BEt)'
            elif color_type == 'types':
                xlo,xhi = 100,502
                ylo,yhi = 181,495

                all = np.arange(0,len(dists1))
                # print(all, all.shape)

                indivs_inds_x = np.argwhere(dists1 < xlo)
                indivs_inds_y = np.argwhere(dists2 > yhi)
                indivs_inds = np.intersect1d(indivs_inds_x, indivs_inds_y)
                # print(indivs_inds, indivs_inds.shape)

                folls_inds_x = np.argwhere(dists1 > xhi)
                folls_inds_y = np.argwhere(dists2 < ylo)
                folls_inds = np.intersect1d(folls_inds_x, folls_inds_y)
                # print(folls_inds, folls_inds.shape)

                hybs_inds = np.setdiff1d(all, np.concatenate([indivs_inds, folls_inds]))
                # print(hybs_inds, hybs_inds.shape)

                im = ax1.scatter(dists1[indivs_inds], dists2[indivs_inds], c='cornflowerblue', alpha=.5, s=10)
                im = ax1.scatter(dists1[hybs_inds], dists2[hybs_inds], c='mediumorchid', alpha=.5, s=10)
                im = ax1.scatter(dists1[folls_inds], dists2[folls_inds], c='orange', alpha=.5, s=10)

            elif 'tXd' in color_type:
                with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
                    dist_dict = pickle.load(f)
                data = np.array(names_to_metric(run_names, 'all-'+color_type, dist_dict))
                if 'near_start' in color_type:
                    label = 'Time Spent Near Start'
                    im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=.05, vmax=0.35, alpha=.3, s=10)
                elif 'in_transit' in color_type:
                    label = 'Time Spent In Transit'
                    im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=.25, vmax=0.5, alpha=.3, s=10)
                elif 'near_patch' in color_type:
                    label = 'Time Spent Near Patch'
                    im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=.05, vmax=0.2, alpha=.3, s=10)
            elif 'varisoc' in color_type:
                data = np.array(names_to_metric(run_names, color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=250, vmax=800, alpha=.3, s=10)
                label = 'Travel Time (Variable Env)'
            elif color_type == 'dist-locpert-rand':
                data = np.array(names_to_metric(run_names, color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=300, alpha=.3, s=10)
                label = 'Remaining Dist Difference (PP - OG)'
            elif color_type == 'time-locpert-rand':
                data = np.array(names_to_metric(run_names, color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=600, alpha=.3, s=10)
                label = 'Travel Time Difference (PP - OG)'
            elif color_type == 'spatialnoise':
                data = np.array(names_to_metric(run_names, 'all-'+color_type))
                im = ax1.scatter(dists1, dists2, c=data, cmap='viridis', vmin=0, vmax=600, alpha=.3, s=10)
                label = 'Spatial Noise'
            # data_all.extend(data)

    dists1_all = np.array(dists1_all)
    dists2_all = np.array(dists2_all)
    print(dists1_all.shape, dists1_all.min(), dists1_all.max())
    print(dists2_all.shape, dists2_all.min(), dists2_all.max())
    # data_all = np.array(data_all).flatten()
    # print(len(data_all), data_all.min(), data_all.max())

    ax1.set_xlabel('Social Deprivation Sensitivity', color='green')
    ax1.set_ylabel('Patch Location Sensitivity', color='red')
    # ax1.set_xlabel('Travel Time (NS)')
    # ax1.set_ylabel('Travel Time (PP)')

    if 'heatmap' in color_type:
        num_bins = 25
        x_bins = np.linspace(-200, 800, num_bins)
        y_bins = np.linspace(0, 725, num_bins)
        # x_bins = np.linspace(-.5, 3.5, num_bins)
        # y_bins = np.linspace(-.5, 3.5, num_bins)
        # ax1.set_xticks(np.linspace(-.5,3.5,9))
        # ax1.set_xticklabels(np.linspace(-.5,3.5,9))
        # x_bins = np.linspace(200,1020,num_bins)
        # y_bins = x_bins
        H,_,_ = np.histogram2d(dists1_all, dists2_all, bins=[x_bins, y_bins])
        # print(H.min(), H.max())

        X,Y = np.meshgrid(x_bins, y_bins)


        if 'fit_OG' in color_type:
            H_ogcount,_,_ = np.histogram2d(dists1_all, dists2_all, bins=[x_bins, y_bins], weights=data_all)
            H_og = np.divide(H_ogcount, H, out=np.zeros_like(H), where=H!=0)

            from copy import copy
            my_cmap = copy(plt.get_cmap('viridis'))
            my_cmap.set_under('lightgrey')
            im = ax1.pcolormesh(X, Y, H_og.T, cmap=my_cmap, vmin=225, vmax=450)
        else:
            # im = ax1.pcolormesh(X, Y, H.T, cmap='viridis', vmin=0, vmax=50)
            im = ax1.pcolormesh(X, Y, H.T, cmap='viridis', vmin=0, vmax=100)
            # im = ax1.pcolormesh(X, Y, H.T, cmap='viridis', vmin=0, vmax=150)
            # im = ax1.pcolormesh(X, Y, H.T + 1, cmap='viridis', norm=mpl.colors.LogNorm())

    # elif color_type == '':

    #     import statsmodels.api as sm
    #     from scipy.interpolate import interp1d
    #     from sklearn.metrics import r2_score

    #     dists1_all = np.array(dists1_all)
    #     dists2_all = np.array(dists2_all)

    #     # # LOWESS - straight up
    #     # x = dists1_all
    #     # y = dists2_all
    #     # # x = dists1_all[dists1_all > -25]
    #     # # y = dists2_all[dists1_all > -25]
    #     # lo = min(dists1_all)
    #     # hi = max(dists1_all)
    #     # xnew = np.linspace(lo,hi,int((hi-lo)/2))
    #     # # linear
    #     # coeffs = np.polyfit(x, y, 1)
    #     # f = np.poly1d(coeffs)
    #     # r2 = round(r2_score(y, f(x)), 3)
    #     # ax1.plot(xnew, f(xnew), color='k', alpha=.7, label=f'OLS, R²={r2}')
    #     # print(f'{r2}')
    #     # # LOWESS
    #     # lowess = sm.nonparametric.lowess(y, x, frac=.7)
    #     # f = interp1d(list(zip(*lowess))[0], list(zip(*lowess))[1], bounds_error=False)
    #     # r2 = round(r2_score(y, f(x)),3)
    #     # ax1.plot(xnew, f(xnew), color='yellow', alpha=.7, label=f'LOWESS, f=0.7, R²={r2}')
    #     # print(f'{r2}')
    #     # lowess = sm.nonparametric.lowess(y, x, frac=.5)
    #     # f = interp1d(list(zip(*lowess))[0], list(zip(*lowess))[1], bounds_error=False)
    #     # r2 = round(r2_score(y, f(x)),3)
    #     # ax1.plot(xnew, f(xnew), color='orange', alpha=.7, label=f'LOWESS, f=0.5, R²={r2}')
    #     # print(f'{r2}')
    #     # lowess = sm.nonparametric.lowess(y, x, frac=.2)
    #     # f = interp1d(list(zip(*lowess))[0], list(zip(*lowess))[1], bounds_error=False)
    #     # r2 = round(r2_score(y, f(x)),3)
    #     # ax1.plot(xnew, f(xnew), color='red', alpha=.7, label=f'LOWESS, f=0.2, R²={r2}')
    #     # print(f'{r2}')
    #     # ax1.legend(loc='lower left')
        
    #     # LOWESS - flip
    #     y = dists1_all
    #     x = dists2_all
    #     lo = min(dists2_all)
    #     hi = max(dists2_all)
    #     xnew = np.linspace(lo,hi,int((hi-lo)/2))

    #     # linear
    #     coeffs = np.polyfit(x, y, 1)
    #     f = np.poly1d(coeffs)
    #     r2 = round(r2_score(y, f(x)), 3)
    #     ax1.plot(f(xnew), xnew, color='k', alpha=.7, label=f'OLS, R²={r2}')
    #     print(f'{r2}')
    #     # LOWESS
    #     lowess = sm.nonparametric.lowess(y, x, frac=.7)
    #     f = interp1d(list(zip(*lowess))[0], list(zip(*lowess))[1], bounds_error=False)
    #     r2 = round(r2_score(y, f(x)),3)
    #     ax1.plot(f(xnew), xnew, color='yellow', alpha=.7, label=f'LOWESS, f=0.7, R²={r2}')
    #     print(f'{r2}')
    #     lowess = sm.nonparametric.lowess(y, x, frac=.5)
    #     f = interp1d(list(zip(*lowess))[0], list(zip(*lowess))[1], bounds_error=False)
    #     r2 = round(r2_score(y, f(x)),3)
    #     ax1.plot(f(xnew), xnew, color='orange', alpha=.7, label=f'LOWESS, f=0.5, R²={r2}')
    #     print(f'{r2}')
    #     lowess = sm.nonparametric.lowess(y, x, frac=.2)
    #     f = interp1d(list(zip(*lowess))[0], list(zip(*lowess))[1], bounds_error=False)
    #     r2 = round(r2_score(y, f(x)),3)
    #     ax1.plot(f(xnew), xnew, color='red', alpha=.7, label=f'LOWESS, f=0.2, R²={r2}')
    #     print(f'{r2}')
    #     ax1.legend(loc='lower left')

    #     # sample_x_clip = np.array(dists1_all)
    #     # # sample_x = np.array(dists1_all)
    #     # # sample_y = np.array(dists2_all)
    #     # sample_x = np.array(dists2_all)
    #     # sample_y = np.array(dists1_all)
    #     # sample_F = np.array(fits_all)

    #     # # LOWESS
    #     # model = sm.nonparametric.lowess(sample_y, sample_x, frac=.2)
    #     # fit_x = np.asarray(model[:, 0])
    #     # fit_y = np.asarray(model[:, 1])
    #     # f = interp1d(fit_x, fit_y, bounds_error=False)
    #     # r2 = np.round(r2_score(sample_y, f(sample_x)), 3)
    #     # # lo = min(sample_x)
    #     # # hi = max(sample_x)
    #     # lo = min(sample_y)
    #     # hi = max(sample_y)
    #     # x = np.linspace(lo,hi,int((hi-lo)/2))
    #     # # ax1.plot(x, f(x), color='red', alpha=.7, label=f'LOWESS, f=0.2, R²={r2}')
    #     # ax1.plot(f(x), x, color='red', alpha=.7, label=f'LOWESS, f=0.2, R²={r2}')

    #     # from scipy.spatial import cKDTree
    #     # # ----------------------------------------------------------------------
    #     # # Discretize fit curve uniformly by ARC LENGTH
    #     # # ----------------------------------------------------------------------
    #     # N_BINS = 60  # number of discretized indices along the curve
    #     # # cumulative arc length along LOWESS curve
    #     # seg_len = np.hypot(np.diff(fit_x), np.diff(fit_y))
    #     # cum_len = np.concatenate([[0.0], np.cumsum(seg_len)])
    #     # total_len = cum_len[-1]
    #     # # target arc-length positions for each bin centroid
    #     # targets = np.linspace(0, total_len, N_BINS)
    #     # # interpolate curve at those arc-length positions
    #     # disc_x = np.interp(targets, cum_len, fit_x)
    #     # disc_y = np.interp(targets, cum_len, fit_y)
    #     # disc_pts = np.column_stack([disc_x, disc_y])   # (N_BINS, 2) discretized fit
    #     # # ----------------------------------------------------------------------
    #     # # Nearest discretized index for each sampled point
    #     # # ----------------------------------------------------------------------
    #     # tree = cKDTree(disc_pts)
    #     # dist, idx = tree.query(np.column_stack([sample_x, sample_y]), k=1)
    #     # # ----------------------------------------------------------------------
    #     # # Average fitness per discretized index
    #     # # ----------------------------------------------------------------------
    #     # bin_sum = np.zeros(N_BINS)
    #     # bin_cnt = np.zeros(N_BINS, dtype=int)
    #     # np.add.at(bin_sum, idx, sample_F)
    #     # np.add.at(bin_cnt, idx, 1)
    #     # bin_mean_F = np.where(bin_cnt > 0, bin_sum / np.maximum(bin_cnt, 1), np.nan)

    #     # # scatter of discretized indices, colored & sized by avg fitness
    #     # mask = ~np.isnan(bin_mean_F)
    #     # sc = ax1.scatter(
    #     #     # disc_x[mask], disc_y[mask],
    #     #     disc_y[mask], disc_x[mask],
    #     #     # c=bin_mean_F[mask], cmap='viridis', vmin=275, vmax=425, # coll
    #     #     # c=bin_mean_F[mask], cmap='viridis', vmin=225, vmax=300, # nocoll
    #     #     # c=bin_mean_F[mask], cmap='viridis', vmin=275, vmax=325, # collinput
    #     #     c=bin_mean_F[mask], cmap='viridis', vmin=225, vmax=375, # SinitAg100
    #     #     # s=20 + 120 * (bin_mean_F[mask] / np.nanmax(bin_mean_F)),
    #     #     s=20 + 150 * (bin_cnt[mask] / np.nanmax(bin_cnt)),
    #     #     # s=50,
    #     #     edgecolor='white', linewidth=0.5, zorder=5)

    #     # # print(np.nanmin(bin_mean_F), np.nanmax(bin_mean_F))
    #     # # print(np.nanmin(bin_cnt), np.nanmax(bin_cnt))

    else:
        # scatter plots
        ax1.set_xlim(-200,800)
        ax1.set_ylim(0,725)
        # # ax1.set_xlim(-550,800)
        # # ax1.set_ylim(-150,725)
        # ax1.set_xlim(-.5,3.5)
        # ax1.set_ylim(-.5,3.5)
        # ax1.set_xticks(np.linspace(-.5,3.5,9))
        # ax1.set_xticklabels(np.linspace(-.5,3.5,9))
        # ax1.vlines(0,-.5,3.5, linestyle='--', color='k', alpha=.4)
        # ax1.hlines(0,-.5,3.5, linestyle='--', color='k', alpha=.4)
        # ax1.set_xlim(-.35,1.05)
        # ax1.set_ylim(0,1)
        # ax1.set_xlim(200,1020)
        # ax1.set_ylim(200,1020)
        # ax1.set_xlim(0.5,4.5)
        # ax1.set_ylim(1.0,4.12)
        # if cbar:
        #     if label == '':
        #         cbar = ax1.figure.colorbar(im, label=color_type)
        #     else:
        #         cbar = ax1.figure.colorbar(im, label=label)
        #     cbar.solids.set(alpha=.7)

        if xs: # num+COM
            ax1.plot(xs,ys, color='grey', linestyle='--', linewidth=1, zorder=100)
            # ax1.plot(xs,ys, color='grey', linewidth=1, zorder=100)

        if 'flip' in save_name:
            leg = ax1.legend(legs_all, labs_all)
            # for lh in leg.legendHandles: 
            #     lh.set_alpha(1)

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}_2D_{metric_type1}_x_{metric_type2}_{color_type}.png', dpi=100)
    plt.close()


    # # auxiliary plot
    # fig2, ax2 = plt.subplots(figsize=(4,4))
    # ax2.plot(range(N_BINS), bin_mean_F, c='k', alpha=.3)
    # ax2.scatter(range(N_BINS), bin_mean_F, s=50, c=bin_cnt, cmap='viridis', vmin=0, vmax=max(bin_cnt), alpha=.7)
    # ax2.set_xlabel('Discretized Index')
    # ax2.set_ylabel('Average Travel Time (OG)')
    # ax2.set_ylim([200,400])
    # plt.tight_layout()
    # plt.savefig(fr'{data_dir}/{save_name}_LOWESS_x_fitness.png', dpi=100)
    # plt.close()


def plot_groups_2D_regression(groups, metric_type1=None, metric_type2=None, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    with open(fr'{data_dir}/traj_matrices/gamut_social.bin', 'rb') as f:
        data_dict = pickle.load(f)

    dists1_all = []
    dists2_all = []
    for g_num, (group_name, run_names) in enumerate(groups):
        for r_num, name in enumerate(run_names):
            if name in data_dict.keys():
                # fitog = int(name_to_metric(name, 'time_og'))
                # if fitog > 500:
                #     continue
                dist1 = name_to_metric(name, metric_type1)
                dist2 = int(name_to_metric(name, metric_type2))
                if dist1 < -100:
                    continue
                dists1_all.append(dist1)
                dists2_all.append(dist2)
    x_array = np.array(dists1_all).flatten()
    y_array = np.array(dists2_all).flatten()
    print(len(x_array))

    fig, ax1 = plt.subplots(figsize=(4,4))
    im = ax1.scatter(x_array, y_array, c='k', alpha=.1, s=10)

    from scipy.optimize import curve_fit
    init = [200, 300, 2, 350]
    params,covs = curve_fit(tan_func, x_array, y_array, p0=init)
    a,b,c,d = params
    # params,covs = curve_fit(nth_root_func, x_array, y_array)
    # a,b,c,d,n = params
    print(params)

    x_fit = np.linspace(np.min(x_array), np.max(x_array), 1000)
    y_fit = tan_func(x_fit,a,b,c,d)
    # y_fit = nth_root_func(x_fit,a,b,c,d,n)
    plt.plot(x_fit, y_fit, c='red', alpha=.7)

    resid_og = np.sum(np.square( tan_func(x_array,init[0],init[1],init[2],init[3]) - y_array) )
    resid_fit = np.sum(np.square( tan_func(x_array,a,b,c,d) - y_array) )
    print(resid_og, resid_fit)

    ax1.set_xlabel('Social Deprivation Sensitivity', color='green')
    ax1.set_ylabel('Patch Location Sensitivity', color='red')
    ax1.set_xlim(-225,800)
    ax1.set_ylim(0,725)
    ax1.figure.colorbar(im, label='')

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}_2D_{metric_type1}_x_{metric_type2}_regression.png', dpi=100)
    plt.close()

    return params

def tan_func(X,a,b,c,d):
    return -a*np.tan(X/b + c) + d
# def nth_root_func(X,a,b,c,d,n):
#     return a + b*np.power( (X + c)/(X + d) , n )


def plot_fit_hist(params, groups, metric_type1=None, metric_type2=None, save_name=None):
    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    with open(fr'{data_dir}/traj_matrices/gamut_social.bin', 'rb') as f:
        data_dict = pickle.load(f)

    dists1_all = []
    dists2_all = []
    for g_num, (group_name, run_names) in enumerate(groups):
        for r_num, name in enumerate(run_names):
            if name in data_dict.keys():
                # fitog = int(name_to_metric(name, 'time_og'))
                # if fitog > 500:
                #     continue
                dist1 = name_to_metric(name, metric_type1)
                dist2 = name_to_metric(name, metric_type2)
                # if dist1 < -100:
                #     continue
                dists1_all.append(dist1)
                dists2_all.append(dist2)
    x_array = np.array(dists1_all).flatten()
    y_array = np.array(dists2_all).flatten()

    a,b,c,d = params
    def dist(X, x_pt,y_pt,a,b,c,d):
        return np.sqrt( (y_pt - tan_func(X,a,b,c,d))**2 + (x_pt - X)**2 )

    from scipy.optimize import minimize
    xs = []
    for pt in range(len(x_array)):
        res = minimize(dist,x_array[pt],args=(x_array[pt],y_array[pt],a,b,c,d))
        x_closest = res.x
        # dist_closest = dist(x_closest, x_array[pt],y_array[pt],a,b,c,d)
        xs.append(x_closest)
    xs = np.array(xs)

    fig, ax = plt.subplots(figsize=(3,3))
    lo,hi = -100,800
    label = 'Nearest x-value to Fitted Line'

    def moving_average(x, w):
        return np.convolve(x, np.ones(w), 'valid') / w

    y_max = 0
    bin_size_arrays = []
    for n_bins,color in zip([25,50],['cornflowerblue','orange']):
        bins = np.linspace(lo, hi, n_bins)
        y,_,_ = ax.hist(xs, bins=bins, weights=np.ones(len(xs))/len(xs), histtype='step', color=color, label=n_bins, alpha=0.5)

        xs_smooth = moving_average(y, 2)
        x = (bins[:-1] + bins[1:]) / 2
        x = (x[:-1] + x[1:]) / 2
        ax.plot(x, xs_smooth, color=color)

        bin_size_arrays.append((n_bins,xs_smooth,color))

    ax.set_ylabel('Frequency')
    ax.set_xlabel(label)
    ax.set_xlim([lo-5,hi+5])

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/{save_name}_fit-hist.png', dpi=100)
    plt.close()

    # deriv plot
    fig, ax = plt.subplots(figsize=(3,3))
    for n_bins,y,color in bin_size_arrays:
        bins = np.linspace(lo, hi, n_bins-1)

        x = (bins[:-1] + bins[1:]) / 2
        deriv = np.diff(y) / np.diff(x)
        x = (x[:-1] + x[1:]) / 2

        ax.plot(x, deriv, color=color)

        # deriv_x_roll = deriv*np.roll(deriv, -1)
        # changes = np.argwhere(deriv_x_roll < 0)[:,0]
        # for i in x[changes]:
        #     if 'dist_shift' in metric and i > 20:
        #         ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
        #         print(i)
        #         break
        #     elif 'dist_nosoc' in metric and i > 300:
        #         ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
        #         print(i)
        #         break
        #     elif 'dist-locpert-rand' in metric:
        #         if (i > 40 and i < 50) or (i > 260 and i < 274):
        #             ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
        #             print(i)
        #     elif 'time-locpert-rand' in metric:
        #         if (i > 150 and i < 200) or (i > 460 and i < 550):
        #             ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
        #             print(i)

    ax.set_ylabel('dF/dt')
    ax.set_xlabel(label)
    ax.set_xlim([lo-5,hi+5])

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/{save_name}_fit-hist-deriv.png', dpi=100)
    plt.close()




def plot_metric_hist(groups, metric, plot_deriv=False, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    fig, ax = plt.subplots(figsize=(3,3))

    if 'time_og' in metric:
        # lo,hi,thresh,label = 200,1000,None,'Travel Time (OG)'
        lo,hi,thresh,label = 215,700,None,'Travel Time (OG)'
    elif 'time_nosoc' in metric:
        lo,hi,thresh,label = 200,1000,None,'Travel Time (NS)'
    elif 'time_locpert-rand' in metric:
        lo,hi,thresh,label = 200,1000,None,'Travel Time (PP)'
    elif 'shift' in metric:
        lo,hi,thresh,label = -200,800,None,'Travel Time Diff (NS-OG)'
    elif 'time-locpert-rand' in metric:
        lo,hi,thresh,label = 0,710,None,'Travel Time Diff (PP-OG)'
    # elif 'dist_nosoc' in metric:
    #     lo,hi,thresh,label = 0,415,None,'Remaining Distance (NS)'
    # elif 'dist_og' in metric:
    #     lo,hi,thresh,label = 0,190,None,'Remaining Distance (OG)'
    # elif 'diff' in metric:
    #     lo,hi,thresh,label = -35,415,None,'Remaining Dist Diff (NS-OG)'
    # elif 'dist-locpert-rand' in metric:
    #     lo,hi,thresh,label = 0,330,None,'Remaining Dist Diff (PP-OG)'
    # elif 'std_NS' in metric:
    #     lo,hi,thresh,label = 0,400,None,'Std{Time Taken (NS)}'
    # elif 'std_OGNS' in metric:
    #     lo,hi,thresh,label = 0,400,None,'Std{Time Taken (NS-OG)}'
    # elif 'std_OGPP' in metric:
    #     lo,hi,thresh,label = 0,400,None,'Std{Time Taken (NS-PP)}'
    # elif 'spatialnoise' in metric:
    #     lo,hi,thresh,label = -20,760,None,'Spatial Noise'

    dists = []
    for g_num, (group_name, run_names) in enumerate(groups):
        for r_num, name in enumerate(run_names):
            # if 'time_locpert-rand' in metric or 'shift' in metric:
            #     if name_to_metric(name, 'time_og') >= 473:
            #         continue
            dist = name_to_metric(name, metric)
            dists.append(dist)
    dists_all = np.array(dists).flatten()
    print(metric, dists_all.min(),dists_all.max())
    # print(metric, np.array(dists).min(), np.array(dists).max())

    def moving_average(x, w):
        return np.convolve(x, np.ones(w), 'valid') / w

    y_max = 0
    bin_size_arrays = []
    for n_bins,color in zip([25,50],['cornflowerblue','orange']):
        bins = np.linspace(lo, hi, n_bins)
        y,_,_ = ax.hist(dists, bins=bins, weights=np.ones(len(dists))/len(dists), histtype='step', color=color, label=n_bins, alpha=0.5)
        y_max = max(y.max(), y_max)

        dists_smooth = moving_average(y, 2)
        x = (bins[:-1] + bins[1:]) / 2
        x = (x[:-1] + x[1:]) / 2
        ax.plot(x, dists_smooth, color=color)

        bin_size_arrays.append((n_bins,dists_smooth,color))

    # ax.vlines(thresh, 0, y_max, color='black', ls='--')
    # if 'dist-locpert-rand' in metric:
    #     ax.vlines(53, 0, y_max, color='black', ls='--')
    #     ax.vlines(267, 0, y_max, color='black', ls='--')
    if 'time_og' in metric:
        ax.vlines(473, 0, y_max, color='black', ls='--')
    elif 'shift_OGNS' in metric:
        ax.vlines(100, 0, y_max, color='black', ls='--')
        ax.vlines(502, 0, y_max, color='black', ls='--')
    elif 'time-locpert-rand' in metric:
        ax.vlines(181, 0, y_max, color='black', ls='--')
        ax.vlines(495, 0, y_max, color='black', ls='--')

    # if 'dist_nosoc' in metric:
    #     ax.legend(title='# Bins', loc='upper center')
    # elif 'dist_shift' in metric:
    #     ax.legend(title='# Bins', loc='upper right')
    # elif 'dist-diff' in metric:
    #     ax.vlines(350, 0, n_max, color='black', ls='--')

    ax.set_ylabel('Frequency')
    ax.set_xlabel(label)
    if 'dist_shift' in metric:
        ax.xaxis.label.set_color('forestgreen')
    ax.set_xlim([lo-5,hi+5])

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/{save_name}_{metric}_hist.png', dpi=100)
    plt.close()


    if plot_deriv:
        fig, ax = plt.subplots(figsize=(3,3))

        for n_bins,y,color in bin_size_arrays:
            bins = np.linspace(lo, hi, n_bins-1)

            x = (bins[:-1] + bins[1:]) / 2
            deriv = np.diff(y) / np.diff(x)
            x = (x[:-1] + x[1:]) / 2

            ax.plot(x, deriv, color=color)

            deriv_x_roll = deriv*np.roll(deriv, -1)

            # deriv_smooth = moving_average(deriv, 2)
            # deriv_x_roll = deriv_smooth*np.roll(deriv_smooth, -1)

            changes = np.argwhere(deriv_x_roll < 0)[:,0]

            for i in x[changes]:
                # if 'dist_shift' in metric and i > 20:
                #     ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
                #     print(n_bins,i)
                #     break
                # elif 'dist_nosoc' in metric and i > 300:
                #     ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
                #     print(n_bins,i)
                #     break
                # elif 'dist-locpert-rand' in metric:
                #     if (i > 40 and i < 50) or (i > 260 and i < 274):
                #         ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
                #         print(n_bins,i)
                if 'time_og' in metric:
                    if (i > 350 and i < 500):
                        ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
                        print(n_bins,i)
                    ax.vlines(100, deriv.min(), deriv.max(), color=color, ls='--')
                elif 'shift_OGNS' in metric:
                    if (i > 450 and i < 550):
                        ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
                        print(n_bins,i)
                    ax.vlines(100, deriv.min(), deriv.max(), color=color, ls='--')
                elif 'time-locpert-rand' in metric:
                    if (i > 150 and i < 200) or (i > 460 and i < 480) or (i > 490 and i < 495) or (i > 510 and i < 520):
                        ax.vlines(i, deriv.min(), deriv.max(), color=color, ls='--')
                        print(n_bins,i)

        ax.set_ylabel('dF/dt')
        ax.set_xlabel(label)
        if 'dist_shift' in metric:
            ax.xaxis.label.set_color('forestgreen')
        # elif 'dist_nosoc' in metric:
        #     ax.set_ylim([-.01, .001])
        ax.set_xlim([lo-5,hi+5])

        plt.tight_layout()
        plt.savefig(fr'{data_dir}/{save_name}_{metric}_hist-deriv.png', dpi=100)
        plt.close()


def plot_2D_GMM(groups, metric_type1, metric_type2, save_name=None):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    with open(fr'{data_dir}/traj_matrices/gamut_social.bin', 'rb') as f:
        data_dict = pickle.load(f)

    metric_type2_list = [
            'de_mean_OG', 'de_mean_NS', 'de_mean_ET', 'de_mean_ER',
            'JS_mean_OGNS', 'JS_mean_NSET', 'JS_mean_NSER', 'JS_mean_ETER'
            ]
    index = metric_type2_list.index(metric_type2)

    dists1_all = []
    dists2_all = []
    for g_num, (group_name, run_names) in enumerate(groups):
        for r_num, name in enumerate(run_names):
            dist1 = name_to_metric(name, metric_type1)
            dist2 = data_dict[name][index]
            dists1_all.append(dist1)
            dists2_all.append(dist2)
    dists = np.array([dists1_all,dists2_all]).T

    from sklearn.mixture import GaussianMixture
    gmm = GaussianMixture(n_components=3, random_state=0)
    gmm.fit(dists)
    labels = gmm.predict(dists)


    # fig, ax = plt.subplots(figsize=(6,6)) # full fig
    fig, ax = plt.subplots(figsize=(4,4)) # perturb figs
    ax.scatter(dists[:,0], dists[:,1], c=labels, s=10, alpha=.3, zorder=2)    
    ax.scatter(gmm.means_[:,0], gmm.means_[:,1], c='black', s=50, zorder=3, alpha=.7)

    from scipy import linalg
    for i, (mean, cov) in enumerate(zip(gmm.means_, gmm.covariances_)):
        v, w = linalg.eigh(cov)
        v = 2. * np.sqrt(2.) * np.sqrt(v)
        u = w[0] / linalg.norm(w[0])
        angle = np.arctan2(u[1], u[0]) * 180/np.pi + 180
        ell = mpatches.Ellipse(xy=mean, width=v[0], height=v[1], angle=angle, alpha=.3)
        ell.set_clip_box(plt.gca().bbox)
        plt.gca().add_artist(ell)

    if 'NSET' in metric_type1:
        ax.set_xlabel('Travel Time Difference')
        ax.set_ylabel('Directional Divergence')
        ax.xaxis.label.set_color('forestgreen')
        ax.yaxis.label.set_color('red')
    else:
        ax.set_xlabel('Travel Time Difference (NS - OG)')
        ax.set_ylabel('Directional Divergence (NS - OG)')

    # ax.set_xlim(-500,850) # full fig
    ax.set_xlim(-200,850) # perturb figs
    ax.set_ylim(-.01,.43)

    plt.tight_layout()
    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}_2D_GMM.png', dpi=100)
    plt.close()



def plot_mult_EA_trends_multievo(names, val=None, save_name=None):

    # establish load directory
    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    # init plot details
    fig, ax1 = plt.subplots(figsize=(15,10)) 
    cmap = plt.get_cmap('hsv')
    lns = []
    val_avgs = []
    val_diffs = []
    top_vals_overall = np.zeros((3,0))
    group_top = []
    
    # iterate over each file
    for i, name in enumerate(names):
        print(name)

        with open(fr'{data_dir}/{name}/fitness_spread_per_generation.bin','rb') as f:
            data = pickle.load(f)
        num_steps,num_gen,num_eps,num_indivs = data.shape
        data_genxpop = np.mean(data, axis=2)
        top_data = np.min(data_genxpop, axis=1) # min : top
        avg_data = np.mean(data_genxpop, axis=1)
        avg_data_summed_across_indivs = np.sum(avg_data, axis=1) # sum bw each agent
        top_ind = np.argsort(avg_data_summed_across_indivs)[:1] # min : top
        avg_fit = [avg_data[i,:].round(0) for i in top_ind]
        for g,f in zip(top_ind, avg_fit):
            print(f'trn | gen {int(g)}: fit {f}')

        for indiv in range(num_indivs):
            l1 = ax1.plot(avg_data[:,indiv], 
                            label = f'avg {name}, ag{indiv}',
                            color=cmap(indiv/num_indivs), 
                            alpha=0.4
                            )
            lns.append(l1[0])

            # l2 = ax1.plot(top_data[:,indiv], 
            #                 label = f'top {name}, ag{indiv}',
            #                 color=cmap(indiv/cmap_range), 
            #                 linestyle='dashed',
            #                 alpha=0.2
            #                 )
            # lns.append(l2[0])

        # if top_data.shape[0] > 1000:
        #     top_data = top_data[-1000:]

        group_top.append(avg_data)

        # parse val results text file if exists
        if val is not None:
            if val == 'top': filename = 'val_results'
            elif val == 'cen': filename = 'val_results_cen'

            if Path(fr'{data_dir}/{name}/{filename}.txt').is_file():
                with open(fr'{data_dir}/{name}/{filename}.txt') as f:
                    lines = f.readlines()

                    val_data = np.zeros((len(lines)-1, 1 + num_indivs*2))
                    for n, line in enumerate(lines[1:]):
                        data = [item.strip() for item in line.split(' ')]

                        val_data[n,0] = data[1] # generation

                        data_raw = ''.join(data[4 : 4 + num_indivs])[1:-1]
                        val_data[n,1:1+num_indivs] = list(map(float,data_raw.split(','))) # train fitness

                        data_raw = ''.join(data[6 + num_indivs : 6 + num_indivs*2])[1:-1]
                        val_data[n,1+num_indivs:1+2*num_indivs] = list(map(float,data_raw.split(','))) # val fitness

                    top_ind = np.argsort(val_data[:,2])[:3] # min : top
                    top_gen = [val_data[i,0] for i in top_ind]
                    top_valfit = [val_data[i,1+num_indivs:1+2*num_indivs] for i in top_ind]
                    for g,f in zip(top_gen, top_valfit):
                        print(f'val | gen {int(g)}: fit {f}')

                    # print(top_gen)
                    # print(top_valfit)
                    # top_vals_current = np.array(([i], [top_gen[0]], [top_valfit[0]]))
                    # top_vals_overall = np.hstack((top_vals_overall, top_vals_current))

                train_fits = val_data[:,1:1+num_indivs]
                val_fits = val_data[:,1+num_indivs:1+2*num_indivs]

                val_diff = np.mean((val_fits - train_fits)**2)
                print(f'mean sq val diff: {val_diff}')
                val_diffs.append(val_diff)

                for indiv in range(num_indivs):
                    ax1.vlines(val_data[:,0], train_fits[:,indiv], val_fits[:,indiv],
                            color='black',
                            alpha=0.5
                            )
                    ax1.scatter(val_data[:,0], val_fits[:,indiv], color=cmap(indiv/num_indivs), edgecolor='black', alpha=.5)

                    avg_val = np.mean(val_fits[:,indiv])
                    val_avgs.append(avg_val)

                    ax1.hlines(avg_val, i*5, data_genxpop.shape[0] + i*5,
                            color=cmap(indiv/num_indivs),
                            linestyle='dashed',
                            alpha=0.5
                            )
            else:
                print(fr'{data_dir}/{name}/{filename}.txt is not a file')
    
    # group_top = np.array(group_top)
    # est_trend = np.median(group_top, axis=0)
    # lt = ax1.plot(est_trend, 
    #                 label = f'Median of group top',
    #                 color='k', 
    #                 alpha=.5
    #                 )
    # lns.append(lt[0])

    ax1.set_xlabel('Generation')

    labs = [l.get_label() for l in lns]
    ax1.legend(lns, labs, loc='upper right')

    ax1.set_ylabel('Time to Find Patch')
    ax1.set_ylim(175,1475)

    # if val is not None:
    #     top_val_inds = np.argsort(top_vals_overall[2,:])
    #     top_reps = top_vals_overall[0,:][top_val_inds]
    #     top_gens = top_vals_overall[1,:][top_val_inds]
    #     top_vals = top_vals_overall[2,:][top_val_inds]

    #     top_num = 50
    #     for rep, gen, val_fit in zip(top_reps[:top_num], top_gens[:top_num], top_vals[:top_num]):
    #         print(f'overall val | rep {names[int(rep)]} | gen {int(gen)} | fit {int(val_fit)}')

    if save_name: 
        plt.savefig(fr'{data_dir}/{save_name}.png')
    plt.show()

# ------------------------------- social tables ---------------------------------------- #


def plot_social_table_DR(metric_type, extra='', dpi=50):

    fig, ax = plt.subplots()
    # h,w = 4,4.5
    h,w = 3,3.5
    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )
    plt.box(False)

    x_max = 5
    y_max = 5
    x = np.linspace(0, x_max, num=x_max+1)
    y = np.linspace(0, y_max, num=y_max+1)

    metric_all = []
    n = 40

    if 'tXd' in metric_type:
        data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
        with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
            dist_dict = pickle.load(f)
    else:
        dist_dict = None

    if extra == '':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    elif extra == 'nocoll':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict), # same as above
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    elif extra == 'SinitAg100':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict), # same as above
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    elif extra == 'collinput':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type, dist_dict), # same as above
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type, dist_dict),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    Z = np.asarray(metric_all)
    print(np.nanmin(Z),np.nanmax(Z))

    if 'fit' in metric_type:
        min,max = 200,400
        # min,max = 200,900 # nosoc
    elif 'JSspatial' in metric_type:
        min,max = 0.05,0.15
        # min,max = 0.05,0.25 # SinitAg100
    elif 'meanshift' in metric_type:
        if 'OGNS' in metric_type:
            # min,max = -50,180 # median
            min,max = -50,250 # mean
            # min,max = 0,270 # std
        elif 'time-locpert' in metric_type:
            # min,max = 390,660 # median
            min,max = 350,650 # mean
            # min,max = 65,155 # std
        elif 'std' in metric_type:
            min,max = 65,155
        # min,max = 0,100 # OG-ETER
        # min,max = -50,600 # SinitAg100
    elif 'learning_time' in metric_type:
        min,max = 50,350
    elif 'dirent' in metric_type:
        min,max = 0.2,0.8
    elif 'tXd' in metric_type:
        # min,max = np.nanmin(Z),np.nanmax(Z)
        # print(min, max)
        if 'near_start' in metric_type:
            min,max = 0.08,0.24
        elif 'near_patch' in metric_type:
            min,max = 0.07,0.21
    elif 'std_time_og' in metric_type:
        min,max = 0,350
    elif 'std_time_nosoc' in metric_type:
        min,max = 0,350
    elif 'std_time_locpert-rand' in metric_type:
        min,max = 0,350
    elif 'mean_std_OG' in metric_type:
        min,max = 0,350
    elif 'mean_std_NS' in metric_type:
        min,max = 0,350
    elif 'mean_std_PP' in metric_type:
        min,max = 0,350
    elif 'std_time_OG' in metric_type:
        min,max = 0,350
    elif 'std_time_NS' in metric_type:
        min,max = 0,350
    elif 'std_time_PP' in metric_type:
        min,max = 0,350
    else:
        min,max = 0,0.6

    im = ax.pcolormesh(x, y, Z, 
                edgecolors='w', linewidths=0.5, 
                vmin=min, vmax=max,
                )

    if 'meanshift_OGNS' in metric_type: 
        cbar = ax.figure.colorbar(im, ax=ax, extend='both')
        cbar.set_label(label='Social Deprivation Sensitivity', color='forestgreen')
    elif 'meanshift_NSET' in metric_type:
        cbar = ax.figure.colorbar(im, ax=ax, extend='both')
        cbar.set_label(label='Travel Time Difference', color='forestgreen')
    elif 'JSspatial_OGNS' in metric_type: 
        cbar = ax.figure.colorbar(im, ax=ax, label='Directional Divergence (NS - OG)', extend='max')
    elif 'JSspatial_NSET' in metric_type: 
        cbar = ax.figure.colorbar(im, ax=ax, extend='max')
        cbar.set_label(label='Directional Divergence', color='red')
    elif 'dirent_NS' in metric_type: 
        cbar = ax.figure.colorbar(im, ax=ax, label='Directedness (NS)', extend='max')
    elif 'near_start' in metric_type:
        cbar = ax.figure.colorbar(im, ax=ax, label='Time Spent Near Start')
    elif 'near_patch' in metric_type:
        cbar = ax.figure.colorbar(im, ax=ax, label='Time Spent Near Patch')
    elif 'time-locpert-rand' in metric_type: 
        cbar = ax.figure.colorbar(im, ax=ax, extend='both')
        cbar.set_label(label='Patch Location Sensitivity', color='red')
    else:
        cbar = ax.figure.colorbar(im, ax=ax, label=metric_type, extend='both')

    ax.set_xlabel('# Direct')
    ax.set_ylabel('# Random')

    for i,row in enumerate(Z):
        for j,value in enumerate(row):
            if not np.isnan(value):
                if 'fit' in metric_type:
                    plt.text(j, i, int(value), ha='center', va='center', color='white')
                elif 'meanshift' in metric_type:
                    plt.text(j, i, int(value), ha='center', va='center', color='white')
                elif 'std' in metric_type:
                    plt.text(j, i, int(value), ha='center', va='center', color='white')
                else:
                    plt.text(j, i, round(value,2), ha='center', va='center', color='white')

    fig.tight_layout()
    data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    if extra == '':
        plt.savefig(fr'{data_dir}/social_table_DR_{metric_type}.png', dpi=dpi)
    else:
        plt.savefig(fr'{data_dir}/social_table_DR_{extra}_{metric_type}.png', dpi=dpi)
    plt.close()


def plot_social_table_DR_WICTNW(suffix='', extra='', dpi=50):

    fig, ax = plt.subplots()
    # h,w = 4,4.5
    h,w = 3,3
    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )
    plt.box(False)

    x_max = 5
    y_max = 5
    x = np.linspace(0, x_max, num=x_max+1)
    y = np.linspace(0, y_max, num=y_max+1)

    metric_all = []
    n = 40

    if extra == '':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    elif extra == 'nocoll':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    elif extra == 'SinitAg100':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    elif extra == 'collinput':
        metric_row = [
            names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

        metric_row = [
            names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'mean_std_{suffix}')/names_to_metric([f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)], metric_type=f'std_time_{suffix}'),
            np.nan,
            np.nan,
            np.nan,
            np.nan,
            np.nan
        ]
        metric_all.append(metric_row)

    Z = np.asarray(metric_all)
    print(np.nanmin(Z),np.nanmax(Z))

    min,max = 0.5,1

    im = ax.pcolormesh(x, y, Z, 
                edgecolors='w', linewidths=0.5, 
                vmin=min, vmax=max,
                )

    ax.set_xlabel('# Direct')
    ax.set_ylabel('# Random')

    for i,row in enumerate(Z):
        for j,value in enumerate(row):
            if not np.isnan(value):
                plt.text(j, i, round(value,2), ha='center', va='center', color='white')

    fig.tight_layout()
    data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    if extra == '':
        plt.savefig(fr'{data_dir}/social_table_DR_WICTNW_{suffix}.png', dpi=dpi)
    else:
        plt.savefig(fr'{data_dir}/social_table_DR_WICTNW_{extra}_{suffix}.png', dpi=dpi)
    plt.close()


# ------------------------------- relative occurence ---------------------------------------- #


def relative_occurence_stacked_bars(dpi):

    data_dir = Path(__file__).parent.parent / r'data/simulation_data/'

    # increase hatch linewidth
    mpl.rcParams['hatch.linewidth'] = 3

    ### visual resolution ###
        
    category_by_runtype = {
        'BD': (8,7,14,13,9,14,13,20,18,15),
        'BD/IS': (2,7,6,9,10,5,8,5,7,4),
        'IS': (19,19,15,13,14,8,7,3,6,2),
    }
    runtype_by_category = {
        '6': (8,2,19),
        '8': (7,7,19),
        '10': (14,6,15),
        '12': (13,9,13),
        '14': (9,10,14),
        '16': (14,5,8),
        '18': (13,8,7),
        '20': (20,5,3),
        '24': (18,7,6),
        '32': (15,4,2),
    }
    category_colors = [
        ['cornflowerblue'],
        ['tomato','cornflowerblue'],
        ['tomato'],
    ]

    # fig,ax = plt.subplots(figsize=(5,4))
    fig,ax = plt.subplots(figsize=(4,3.25))

    run_types = [x for x,_ in runtype_by_category.items()]
    categories = [x for x,_ in category_by_runtype.items()]
    run_sums = [np.sum(np.array(runtype_count)) for _,runtype_count in runtype_by_category.items()]

    bottom = np.zeros(len(run_types))
    for i, (category, category_count) in enumerate(category_by_runtype.items()):

        category_count = np.array(category_count)
        category_count_normalized = category_count / run_sums

        colors = category_colors[i]

        if len(colors) == 1:
            ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[0])
            bottom += category_count_normalized
        if len(colors) == 2:
            ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[1], hatch=r'\\')
            bottom += category_count_normalized

    ax.set_ylabel('Relative Occurence')
    var = r'$\upsilon$'
    ax.set_xlabel(f'Visual Resolution ({var})')
    ax.set_ylim(0,1.05)
    ax.legend(loc='upper left', reverse=True)
    # ax.legend(loc=(.85,.7))

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/relative_occurence_vis_{dpi}.png', dpi=dpi)
    # plt.show()
    plt.close()


    ### distance scaling, vis8 ###

    category_by_runtype = {
        'BD': (7,6,4,5,3,0,1,0,0),
        'BD/IS': (7,6,3,0,1,1,0,0,0),
        'IS': (19,19,17,24,14,6,2,0,0),
        'IS/DP': (0,0,1,5,9,9,5,0,0),
        'DP/BD': (0,0,0,0,4,7,5,3,2),
        'DP': (0,0,0,0,7,16,27,36,37),
    }
    runtype_by_category = {
        '0': (7,7,19,0,0,0),
        '0.1': (6,6,19,0,0,0),
        '0.2': (4,3,17,1,0,0),
        '0.3': (5,0,24,5,0,0),
        '0.4': (3,1,14,9,4,7),
        '0.5': (0,1,6,9,7,16),
        '0.6': (1,0,2,5,5,27),
        '0.8': (0,0,0,0,3,36),
        '1': (0,0,0,0,2,37),
    }
    category_colors = [
        ['cornflowerblue'],
        ['tomato','cornflowerblue'],
        ['tomato'],
        ['tomato','forestgreen'],
        ['cornflowerblue','forestgreen'],
        ['forestgreen'],
    ]

    # fig,ax = plt.subplots(figsize=(5,4))
    fig,ax = plt.subplots(figsize=(4,3.25))

    run_types = [x for x,_ in runtype_by_category.items()]
    categories = [x for x,_ in category_by_runtype.items()]
    run_sums = [np.sum(np.array(runtype_count)) for _,runtype_count in runtype_by_category.items()]

    bottom = np.zeros(len(run_types))
    for i, (category, category_count) in enumerate(category_by_runtype.items()):

        category_count = np.array(category_count)
        category_count_normalized = category_count / run_sums
        
        colors = category_colors[i]

        if len(colors) == 1:
            ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[0])
            bottom += category_count_normalized
        if len(colors) == 2:
            ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[1], hatch=r'\\')
            bottom += category_count_normalized

    ax.set_ylabel('Relative Occurence')
    var = r'$\sigma$'
    ax.set_xlabel(f'Distance Scaling ({var})')
    ax.set_ylim(0,1.05)
    plt.legend(loc='upper right', reverse=True)
    # ax.legend(loc=(.74,.55))

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/relative_occurence_dist_{dpi}.png', dpi=dpi)
    # plt.show()
    plt.close()


    # ### distance scaling, vis32 ###

    # category_by_runtype = {
    #     'BD': (15,6,9,5,5,0,1,0,0),
    #     'BD/IS': (4,1,1,3,3,0,0,0,0),
    #     'IS': (2,1,2,7,0,0,0,0,0),
    #     'IS/DP': (0,0,0,0,2,5,5,2,3),
    #     'DP/BD': (0,0,0,1,5,4,8,2,0),
    #     'DP': (0,0,0,0,5,11,6,16,17),
    # }
    # runtype_by_category = {
    #     '0': (15,4,2,0,0,0),
    #     '0.1': (6,1,1,0,0,0),
    #     '0.2': (9,1,2,0,0,0),
    #     '0.3': (5,3,7,0,1,0),
    #     '0.4': (5,3,0,2,5,5),
    #     '0.5': (0,0,0,5,4,11),
    #     '0.6': (1,0,0,5,8,6),
    #     '0.8': (0,0,0,2,2,16),
    #     '1': (0,0,0,3,0,17),
    # }
    # category_colors = [
    #     ['cornflowerblue'],
    #     ['tomato','cornflowerblue'],
    #     ['tomato'],
    #     ['tomato','forestgreen'],
    #     ['cornflowerblue','forestgreen'],
    #     ['forestgreen'],
    # ]

    # fig,ax = plt.subplots(figsize=(5,4))

    # run_types = [x for x,_ in runtype_by_category.items()]
    # categories = [x for x,_ in category_by_runtype.items()]
    # run_sums = [np.sum(np.array(runtype_count)) for _,runtype_count in runtype_by_category.items()]

    # bottom = np.zeros(len(run_types))
    # for i, (category, category_count) in enumerate(category_by_runtype.items()):

    #     category_count = np.array(category_count)
    #     category_count_normalized = category_count / run_sums
        
    #     colors = category_colors[i]

    #     if len(colors) == 1:
    #         ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[0])
    #         bottom += category_count_normalized
    #     if len(colors) == 2:
    #         ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[1], hatch=r'\\')
    #         bottom += category_count_normalized

    # ax.set_ylabel('Relative Occurence')
    # var = r'$\sigma$'
    # ax.set_xlabel(f'Distance Scaling ({var})')
    # ax.set_ylim(0,1.05)
    # plt.legend(loc='upper right', reverse=True)
    # # ax.legend(loc=(.74,.55))

    # plt.tight_layout()
    # plt.savefig(fr'{data_dir}/relative_occurence_dist_vis32_{dpi}.png', dpi=dpi)
    # plt.show()
    # # plt.close()


    # ### other ###

    # category_by_runtype = {
    #     'BD': (7,6,8,2,5,6,1,1,9,5),
    #     'BD/IS': (7,5,1,3,1,4,5,4,1,5),
    #     'IS': (19,14,6,10,8,6,13,14,6,5),
    #     # 'IS/DP': (0,0,0,0,0,0,0,0,0,0),
    #     # 'DP/BD': (0,0,0,0,0,0,0,0,0,0),
    #     # 'DP': (0,0,0,0,0,0,0,0,0,0),
    # }
    # runtype_by_category = {
    #     # 'Original': (7,7,19,0,0,0),
    #     # 'act=pi/4': (6,5,14,0,0,0),
    #     # 'CNN13': (8,1,6,0,0,0),
    #     # 'CNN15': (2,3,10,0,0,0),
    #     # 'CNN16': (5,1,8,0,0,0),
    #     # 'CNN17': (6,4,6,0,0,0),
    #     # 'FNN16': (1,5,13,0,0,0),
    #     # 'FNN2x16': (1,4,14,0,0,0),
    #     # 'FOV35': (9,1,6,0,0,0),
    #     # 'FOV45': (5,5,5,0,0,0),
    #     'Original': (7,7,19),
    #     'act=pi/4': (6,5,14),
    #     'CNN13': (8,1,6),
    #     'CNN15': (2,3,10),
    #     'CNN16': (5,1,8),
    #     'CNN17': (6,4,6),
    #     'FNN16': (1,5,13),
    #     'FNN2x16': (1,4,14),
    #     'FOV35': (9,1,6),
    #     'FOV45': (5,5,5),
    # }
    # category_colors = [
    #     ['cornflowerblue'],
    #     ['tomato','cornflowerblue'],
    #     ['tomato'],
    #     # ['tomato','forestgreen'],
    #     # ['cornflowerblue','forestgreen'],
    #     # ['forestgreen'],
    # ]

    # fig,ax = plt.subplots(figsize=(10,8))

    # run_types = [x for x,_ in runtype_by_category.items()]
    # categories = [x for x,_ in category_by_runtype.items()]
    # run_sums = [np.sum(np.array(runtype_count)) for _,runtype_count in runtype_by_category.items()]

    # bottom = np.zeros(len(run_types))
    # for i, (category, category_count) in enumerate(category_by_runtype.items()):

    #     category_count = np.array(category_count)
    #     category_count_normalized = category_count / run_sums
        
    #     colors = category_colors[i]

    #     if len(colors) == 1:
    #         ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[0])
    #         bottom += category_count_normalized
    #     if len(colors) == 2:
    #         ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[1], hatch=r'\\')
    #         bottom += category_count_normalized

    # ax.set_ylabel('Relative Occurence')
    # # ax.set_xlabel('Distance Scaling')
    # ax.set_ylim(0,1.05)
    # plt.legend(loc='upper right', reverse=True)
    # # ax.legend(loc=(.74,.55))

    # plt.tight_layout()
    # plt.savefig(fr'{data_dir}/relative_occurence_other_{dpi}.png', dpi=dpi)
    # plt.show()
    # # plt.close()


def relative_stacked_bars_social(groups, metric_type1, metric_type2, save_name, dpi=100):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    with open(fr'{data_dir}/traj_matrices/gamut_social.bin', 'rb') as f:
    # with open(fr'{data_dir}/traj_matrices/gamut_social_extra.bin', 'rb') as f:
        data_dict = pickle.load(f)

    metric_type2_list = [
            'de_mean_OG', 'de_mean_NS', 'de_mean_ET', 'de_mean_ER',
            'JS_mean_OGNS', 'JS_mean_NSET', 'JS_mean_NSER', 'JS_mean_ETER'
            ]
    index = metric_type2_list.index(metric_type2)


    category_by_runtype = {
        'Navigator': [],
        'Hybrid': [],
        'Follower': [],
    }
    runtype_by_category = {} # add by group_name

    for g_num, (group_name, run_names) in enumerate(groups):

        navs = 0
        hybs = 0
        folls = 0

        for r_num, name in enumerate(run_names):

            if name in data_dict.keys():
                perfdiff = name_to_metric(name, metric_type1)
                dirdiv = data_dict[name][index]
                dist = int(name_to_metric(name, 'dist_nosoc'))

                if perfdiff < 175:
                # if dist == 0:
                    navs += 1
                # # elif perfdiff > 625 and dirdiv > .247:
                # elif perfdiff > 625 and dirdiv > .21:
                # # elif perfdiff > 512.5 and dirdiv > .155:
                elif dist > 350:
                    folls += 1
                else:
                    hybs += 1

            else:
                print(f'{name} not in dict')
        
        runtype_by_category[group_name] = [navs, hybs, folls]
        category_by_runtype['Navigator'].append(navs)
        category_by_runtype['Hybrid'].append(hybs)
        category_by_runtype['Follower'].append(folls)
    
    # print(category_by_runtype)
    # print(runtype_by_category)

    # for cat,sums in runtype_by_category.items():
    #     print(np.array(sums).sum())


    category_colors = [
        ['cornflowerblue'],
        # ['orange','cornflowerblue'],
        ['mediumorchid'],
        ['orange'],
    ]

    fig,ax = plt.subplots(figsize=(5,4))

    run_types = [x for x,_ in runtype_by_category.items()]
    categories = [x for x,_ in category_by_runtype.items()]
    run_sums = [np.sum(np.array(runtype_count)) for _,runtype_count in runtype_by_category.items()]

    bottom = np.zeros(len(run_types))
    for i, (category, category_count) in enumerate(category_by_runtype.items()):

        category_count = np.array(category_count)
        category_count_normalized = category_count / run_sums

        colors = category_colors[i]

        if len(colors) == 1:
            ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[0])
            bottom += category_count_normalized
        if len(colors) == 2:
            ax.bar(run_types, category_count_normalized, label=category, bottom=bottom, facecolor=colors[0], edgecolor=colors[1], hatch=r'\\', hatch_linewidth=5)
            bottom += category_count_normalized

    ax.set_ylabel('Relative Occurence')
    ax.set_xlabel(f'# Direct x # Random')
    ax.set_ylim(0,1.05)
    ax.legend(loc='lower left', reverse=True)
    # ax.legend(loc=(.85,.7))

    plt.tight_layout()
    if 'OGNS' in metric_type1:
        plt.savefig(fr'{data_dir}/relative_occurence_social_bars_OGNS_{save_name}_{dpi}.png', dpi=dpi)
    else:
        plt.savefig(fr'{data_dir}/relative_occurence_social_bars_NSET_{save_name}_{dpi}.png', dpi=dpi)
    plt.show()
    # plt.close()



def plot_social_pies(groups, metric_type1, metric_type2, plot_type, save_name, dpi=100):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    if 'tXd' in plot_type:
        with open(fr'{data_dir}/dists/integrals.bin', 'rb') as f:
            dist_dict = pickle.load(f)

    runtype_by_category = {} # add by group_name
    max_all = 0
    min_all = 1000 # max measure is up to 1000 (learning time)
    for g_num, (group_name, run_names) in enumerate(groups):
        navs = 0
        hybs = 0
        folls = 0
        navs_extra = []
        hybs_extra = []
        folls_extra = []
        for r_num, name in enumerate(run_names):
            
            # if name_to_metric(name, 'time_og') >= 473:
            #     continue

            # perfdiff = name_to_metric(name, metric_type1)
            # # dirdiv = data_dict[name][index]
            # dist = int(name_to_metric(name, 'dist_nosoc'))
            # std = int(name_to_metric(name, 'std'))
            # dist = int(name_to_metric(name, 'dist-locpert-rand'))
            # time = int(name_to_metric(name, 'time-locpert-rand'))
            OGNS = int(name_to_metric(name, 'dist_shift_OGNS'))
            OGPP = int(name_to_metric(name, 'time-locpert-rand'))

            if plot_type == 'fits':
                extra = name_to_metric(name, 'time_og')
            elif plot_type == 'ETER':
                extra = name_to_metric(name, 'shift_ETER')
            elif plot_type == 'ETERs':
                extra = name_to_metric(name, 'shift_ETERs')
            elif plot_type == 'dirent_OG':
                extra = name_to_metric(name, 'dirent_OG')
            elif plot_type == 'dirent_ET':
                extra = name_to_metric(name, 'dirent_ET')
            elif plot_type == 'dirent_NS':
                extra = name_to_metric(name, 'dirent_NS')
            elif plot_type == 'learning_time':
                extra = name_to_metric(name, 'learning_time')
            elif plot_type == 'Nd+2':
                extra = name_to_metric(name, 'shift_Nd+2')
            elif plot_type == 'Nr+2':
                extra = name_to_metric(name, 'shift_Nr+2')
            elif plot_type == 'dist':
                extra = name_to_metric(name, 'dist_nosoc')
            elif 'tXd' in plot_type:
                extra = name_to_metric(name, plot_type, dist_dict)
                # extra = name_to_metric(name, plot_type)
            elif plot_type == 'perf':
                # extra = name_to_metric(name, 'shift_NSET')
                extra = name_to_metric(name, 'shift_OGNS')
            elif plot_type == 'JS':
                # extra = name_to_metric(name, 'shift_JSspatial_NSET')
                extra = name_to_metric(name, 'shift_JSspatial_OGNS')
            elif plot_type == 'std_OG':
                extra = name_to_metric(name, 'std_OG')
            elif plot_type == 'std_NS':
                extra = name_to_metric(name, 'std_NS')
            elif plot_type == 'std_PP':
                extra = name_to_metric(name, 'std_PP')
            elif plot_type == 'dist-locpert-rand':
                extra = name_to_metric(name, 'dist-locpert-rand')
            elif plot_type == 'time-locpert-rand':
                extra = name_to_metric(name, 'time-locpert-rand')
            elif plot_type == 'spatialnoise':
                extra = name_to_metric(name, 'spatialnoise')
            else:
                extra = 0

            # if perfdiff < 175:
            # if dist < 5:
            # if std < 200 and perfdiff < 200:
            # if dist > 267:
            # if time > 507:
            if OGNS < 100 and OGPP > 495:
                navs += 1
                # navs_extra += extra
                navs_extra.append(extra)
            # # elif perfdiff > 625 and dirdiv > .247:
            # elif perfdiff > 625 and dirdiv > .21:
            # # elif perfdiff > 512.5 and dirdiv > .155:
            # elif dist > 350:
            # elif std < 200 and perfdiff >= 200:
            # elif dist < 53:
            # elif time < 182:
            elif OGNS > 502 and OGPP < 181:
                folls += 1
                # folls_extra += extra
                folls_extra.append(extra)
            else:
                hybs += 1
                # hybs_extra += extra
                hybs_extra.append(extra)
            
        print(group_name, navs, hybs, folls)

        # runtype_by_category[group_name] = [navs, hybs, folls], [navs_extra, hybs_extra, folls_extra]
        navs_extra = np.array(navs_extra)
        hybs_extra = np.array(hybs_extra)
        folls_extra = np.array(folls_extra)
        runtype_by_category[group_name] = [navs, hybs, folls], [np.median(navs_extra), np.median(hybs_extra), np.median(folls_extra)]
        max_all = max(max_all, np.median(navs_extra), np.median(hybs_extra), np.median(folls_extra))
        min_all = min(min_all, np.median(navs_extra), np.median(hybs_extra), np.median(folls_extra))

    print(save_name, plot_type, round(min_all,2), round(max_all,2))

    fig, axes = plt.subplots(6,6, figsize=(10,10))

    from matplotlib import colors 
    vir = plt.cm.viridis(np.linspace(0, 1, 256))
    red = plt.cm.Reds(np.linspace(0, 1, 256))[-50]
    fade = colors.LinearSegmentedColormap.from_list('', [vir[0], red], N=256)
    fade_arr = fade(np.linspace(.75,0,256))
    virfade = colors.LinearSegmentedColormap.from_list('', np.vstack((fade_arr, vir)))

    if plot_type == 'types':
        colors = ['cornflowerblue', 'mediumorchid', 'orange']
    elif plot_type == 'fits':
        norm = plt.Normalize(vmin=225, vmax=450)
        colormap = plt.get_cmap('viridis')
    elif plot_type == 'ETER':
        # norm = plt.Normalize(vmin=-100, vmax=600)
        # colormap = plt.get_cmap('viridis')
        norm = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=600)
        colormap = virfade
    elif plot_type == 'dirent_OG':
        norm = plt.Normalize(vmin=0, vmax=.8)
        colormap = plt.get_cmap('viridis')
    elif plot_type == 'dirent_NS':
        norm = plt.Normalize(vmin=0, vmax=.8)
        colormap = plt.get_cmap('viridis')
    elif plot_type == 'learning_time':
        norm = plt.Normalize(vmin=0, vmax=400)
        colormap = plt.get_cmap('viridis')
    elif plot_type == 'Nd+2':
        # norm = plt.Normalize(vmin=-100, vmax=600)
        # colormap = plt.get_cmap('viridis')
        norm = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=400)
        colormap = virfade
    elif plot_type == 'Nr+2':
        # norm = plt.Normalize(vmin=-100, vmax=600)
        # colormap = plt.get_cmap('viridis')
        norm = mpl.colors.TwoSlopeNorm(vmin=-50, vcenter=0, vmax=400)
        colormap = virfade
    elif plot_type == 'dist':
        norm = plt.Normalize(vmin=0, vmax=400)
        colormap = plt.get_cmap('viridis')
    elif 'tXd' in plot_type:
        if 'minmax' in plot_type:
            norm = plt.Normalize(vmin=min_all, vmax=max_all)
        else:
            # norm = plt.Normalize(vmin=0.1, vmax=0.55)
            if 'near_start' in plot_type:
                norm = plt.Normalize(vmin=0.05, vmax=0.35)
            elif 'in_transit' in plot_type:
                norm = plt.Normalize(vmin=0.25, vmax=0.5)
            elif 'near_patch' in plot_type:
                norm = plt.Normalize(vmin=0.05, vmax=0.20)
            elif 'at_patch' in plot_type:
                norm = plt.Normalize(vmin=0.10, vmax=0.55)
        colormap = plt.get_cmap('viridis')
    elif 'perf' in plot_type:
        norm = plt.Normalize(vmin=-100, vmax=800)
        colormap = plt.get_cmap('viridis')
    elif 'JS' in plot_type:
        norm = plt.Normalize(vmin=.04, vmax=.4)
        colormap = plt.get_cmap('viridis')
    elif 'std' in plot_type:
        norm = plt.Normalize(vmin=100, vmax=350)
        colormap = plt.get_cmap('viridis')
    elif 'dist-locpert-rand' in plot_type:
        norm = plt.Normalize(vmin=0, vmax=300)
        colormap = plt.get_cmap('viridis')
    elif 'time-locpert-rand' in plot_type:
        norm = plt.Normalize(vmin=0, vmax=700)
        colormap = plt.get_cmap('viridis')
    elif 'all-locpert-rand' in plot_type:
        norm = plt.Normalize(vmin=0, vmax=1000)
        colormap = plt.get_cmap('viridis')
    elif 'spatialnoise' in plot_type:
        norm = plt.Normalize(vmin=0, vmax=600)
        colormap = plt.get_cmap('viridis')

    for i in range(6):
        for j in range(6):
            ax = axes[5-i, j]

            # string = f'sc_N{i+j+1}_NRW{i}_ND{j}_CNN14_FNN16_vis8'
            string = f'{j}x{i}'
            if string in runtype_by_category:                
                counts, extra = runtype_by_category[string]
                counts = np.array(counts)
                extra = np.array(extra)
                # extra = extra/counts # normalize

                # print(string, counts, extra)
                # ax.set_title(f'({i},{j})', fontsize=10)

                if plot_type == 'types':
                    wedges,_ = ax.pie(counts, colors=colors, startangle=90)
                else:
                    wedges,_ = ax.pie(counts, colors=colormap(norm(extra)), startangle=90)

            else:
                ax.axis('off')
    
    # all_fits = np.array(all_fits)
    # print(np.nanmin(all_fits), np.nanmax(all_fits))

    # axes.set_xlabel('# Direct')
    # axes.set_ylabel('# Random')

    plt.tight_layout()
    if 'OGNS' in metric_type1:
        plt.savefig(fr'{data_dir}/relative_occurence_social_pietable_{plot_type}_OGNS_{save_name}_{dpi}.png', dpi=dpi)
    else:
        plt.savefig(fr'{data_dir}/relative_occurence_social_pietable_{plot_type}_NSET_{save_name}_{dpi}.png', dpi=dpi)
    plt.show()


def plot_foll_gradient(groups, save_name, dpi=100):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    freq_dict = {}
    for g_num, (group_name, run_names) in enumerate(groups):
        navs = 0
        hybs = 0
        folls = 0
        for r_num, name in enumerate(run_names):

            OGNS = int(name_to_metric(name, 'dist_shift_OGNS'))
            OGPP = int(name_to_metric(name, 'time-locpert-rand'))

            if OGNS < 100 and OGPP > 495:
                navs += 1
            elif OGNS > 502 and OGPP < 181:
                folls += 1
            else:
                hybs += 1

        freq_dict[group_name] = [navs, hybs, folls]
        # print(f'"{group_name}": [{navs}, {hybs}, {folls}],')


    fig, ax = plt.subplots(figsize=(2.8,3))

    Nr0_keys = ['0x0','1x0','2x0','3x0','4x0','5x0']
    NrX_keys = ['0x5','1x4','2x3','3x2','4x1','5x0']
    x = np.arange(len(Nr0_keys))

    ax.plot(x, [freq_dict[key][0]/40 for key in Nr0_keys], '-o', color='cornflowerblue', label='Nr0 - Individual')
    ax.plot(x, [freq_dict[key][0]/40 for key in NrX_keys], '--o', color='cornflowerblue', label='NrX - Individual')
    ax.plot(x, [freq_dict[key][1]/40 for key in Nr0_keys], '-o', color='orchid', label='Nr0 - Hybrid')
    ax.plot(x, [freq_dict[key][1]/40 for key in NrX_keys], '--o', color='orchid', label='NrX - Hybrid')
    ax.plot(x, [freq_dict[key][2]/40 for key in Nr0_keys], '-o', color='orange', label='Nr0 - Follower')
    ax.plot(x, [freq_dict[key][2]/40 for key in NrX_keys], '--o', color='orange', label='NrX - Follower')

    ax.set_xlabel('# Direct Conspecifics')
    ax.set_xticks(x)
    ax.set_xticklabels(np.arange(6))
    ax.set_ylabel('Frequency')
    ax.set_ylim([-.05,1.05])

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/foll_gradient_{save_name}_{dpi}.png', dpi=dpi)
    plt.show()


def plot_COM_violins(groups, data_type, save_name, dpi=100):

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    with open(fr'{data_dir}/COMs/integrals.bin', 'rb') as f:
        data_dict = pickle.load(f)

    data_by_group = {}
    for g_num, (group_name, run_names) in enumerate(groups):
        data = []
        for name in run_names:
            if name in data_dict:
                data.append(data_dict[name][data_type])
        if len(data) > 0:
            data_by_group[group_name] = data

    fig, ax1 = plt.subplots(figsize=(6,4)) 
    cmap = plt.get_cmap('viridis')
    num_groups = len(data_by_group)
    width = 1
    labs = []

    # groups = list(data_by_group.keys())

    g_num = -1
    for group_name, run_names in groups:

        if group_name in data_by_group:
            data = data_by_group[group_name]
            g_num += 1
        else:
            continue

        color = cmap(g_num/num_groups)
        # color = 'lightgrey'

        l0 = ax1.violinplot(np.abs(data), 
                    positions=[g_num],
                    widths=width, 
                    showmedians=True, 
                    showextrema=False,
                    )
        for part in l0["bodies"]:
            part.set_edgecolor(color)
            part.set_facecolor(color)
        l0["cmedians"].set_edgecolor(color)
        labs.append(group_name)

        if len(data) > 1:
            x = beeswarm(data)
        else:
            x = 0
        ax1.scatter(g_num + x*width/2, np.abs(data), color=color, s=1, alpha=1, clip_on=False, zorder=10) # by group

    ax1.set_xticks(np.linspace(0,num_groups-1,num_groups), labels=labs, rotation=45)

    if 'ori' in data_type:
        ax1.set_ylabel('Relative Ori')
        ax1.set_ylim(0,1.5)
    elif 'dist' in data_type:
        ax1.set_ylabel('Relative Dist')
        ax1.set_ylim(0,500)

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/violins_{save_name}_{data_type}.png', dpi=dpi)
    plt.show()



def plot_spin_violins(groups, metric_type1, metric_type2, save_name, dpi=100):

    import dotenv as de
    from abm.start_sim import reconstruct_NN
    from abm.monitoring.util import name_to_metric, find_top_val_gen

    root_dir = Path(__file__).parent.parent
    data_dir = Path(root_dir, r'data/simulation_data')

    with open(fr'{data_dir}/traj_matrices/gamut_social.bin', 'rb') as f:
        data_dict = pickle.load(f)

    metric_type2_list = [
            'de_mean_OG', 'de_mean_NS', 'de_mean_ET', 'de_mean_ER',
            'JS_mean_OGNS', 'JS_mean_NSET', 'JS_mean_NSER', 'JS_mean_ETER'
            ]
    index = metric_type2_list.index(metric_type2)


    vis_input_list = []

    vis_input = np.zeros((6,8))
    vis_input[0,:2] = 1
    vis_input[2,2:6] = 1
    vis_input[1,6:] = 1
    vis_input_list.append(vis_input)

    vis_input = np.zeros((6,8))
    vis_input[3,:2] = 1
    vis_input[0,2:6] = 1
    vis_input[2,6:] = 1
    vis_input_list.append(vis_input)

    vis_input = np.zeros((6,8))
    vis_input[1,:2] = 1
    vis_input[3,2:6] = 1
    vis_input[0,6:] = 1
    vis_input_list.append(vis_input)

    vis_input = np.zeros((6,8))
    vis_input[2,:2] = 1
    vis_input[1,2:6] = 1
    vis_input[3,6:] = 1
    vis_input_list.append(vis_input)


    fig, ax1 = plt.subplots(figsize=(3,3)) 

    spins_by_groups = {}
    for g_num, (group_name, run_names) in enumerate(groups):

        spins = []
        fits = []
        for r_num, name in enumerate(run_names):
            if name in data_dict.keys():

                dist1 = name_to_metric(name, metric_type1)
                dist2 = data_dict[name][index]

                if dist1 > 625 and dist2 > .21:
                    # of the followers for each group:
                    # retrieve model
                    gen_ext, valfit = find_top_val_gen(name, 'cen')
                    with open(fr'{data_dir}/{name}/{gen_ext}_NNcen_pickle.bin','rb') as f:
                        pv = pickle.load(f)
                    env_path = fr'{data_dir}/{name}/.env'
                    envconf = de.dotenv_values(env_path)
                    NN,_ = reconstruct_NN(envconf,pv)
                    # vis obs --> action
                    angles = []
                    for vis_input in vis_input_list:
                        action,_,_,_ = NN.forward(vis_input, np.array([0]), None)
                        angle = np.abs(action * 90)
                        angles.append(angle)
                    angles = np.array(angles)

                    # if group_name == '5x0':
                    #     print(name, gen_ext, np.mean(angles))

                    # if np.std(angles) > 1:
                    #     print(name, angles, np.std(angles))
    
                    if np.mean(angles) > 45:
                        print(name, angles) # outlier!!
                    else:
                        spins.append(np.mean(angles))
                        fits.append(int(name_to_metric(name, 'dist')))

            else:
                print(f'{name} not in dict')

        if spins:
            spins_by_groups[group_name] = spins, fits

    cmap = plt.get_cmap('viridis')
    num_groups = len(spins_by_groups)
    width = 1
    labs = []
    for i,(group_name,(spins,fits)) in enumerate(spins_by_groups.items()):

        color = cmap(i/num_groups)
        # color = 'lightgrey'

        l0 = ax1.violinplot(spins, 
                    positions=[i],
                    widths=width, 
                    showmedians=True, 
                    showextrema=False,
                    )
        for part in l0["bodies"]:
            part.set_edgecolor(color)
            part.set_facecolor(color)
        l0["cmedians"].set_edgecolor(color)
        labs.append((mpl.patches.Patch(color=color), group_name))
        # labs.append(group_name)

        if len(spins) > 1:
            x = beeswarm(spins)
        else:
            x = 0
        ax1.scatter(i + x*width/2, spins, color=color, s=1, alpha=1, clip_on=False, zorder=10) # by group
        # sc = ax1.scatter(i + x*width/2, spins, c=fits, cmap='viridis', s=1, alpha=.7, clip_on=False, zorder=10) # by fitog, local norm
        # sc = ax1.scatter(i + x*width/2, spins, c=fits, cmap='viridis', norm=plt.Normalize(vmin=200, vmax=400), s=1, alpha=1, clip_on=False, zorder=10) # by fitog, global norm

    ax1.set_xticks(np.linspace(0,num_groups-1,num_groups), labels=labs, rotation=45)
    ax1.set_ylabel('Spin Angle')
    ax1.set_ylim(0,30)

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/spins/violins_{save_name}.png', dpi=dpi)
    plt.show()


def plot_init_socdist(groups):

    # establish load directory
    data_dir = Path(__file__).parent.parent / r'data/simulation_data/'

    # init plot details
    fig, ax1 = plt.subplots(figsize=(3,3)) 
    # cmap = plt.get_cmap('plasma')
    # cmap_range = len(groups)
    
    # iterate over each file
    for g_num, (group_name, run_names) in enumerate(groups):

        data_group = []        
        for r_num, name in enumerate(run_names):

            with open(fr'{data_dir}/{name}/val_matrix_initdist_from_other.bin','rb') as f:
                data = pickle.load(f)
            # data /= num_agents
            data_group.append(data.flatten())

        data = np.array(data_group).flatten()
        l0 = ax1.violinplot(data, 
                    positions=[g_num],
                    widths=1, # KDE plot area proportional to navigator ratio 
                    showmedians=True, 
                    showextrema=False,
                    )
        # for part in l0["bodies"]:
        #     part.set_edgecolor(cmap(g_num/cmap_range))
        #     part.set_facecolor(cmap(g_num/cmap_range))
        # l0["cmedians"].set_edgecolor(cmap(g_num/cmap_range))
        print(f'{group_name}: {int(np.mean(data))}')

    ax1.set_xticks(np.linspace(0,len(groups)-1,len(groups)))
    ax1.set_xticklabels(['All Map', 'Within 100 Units'])
    # ax1.set_xticks([])
    ax1.set_ylabel('Initial Distance Between Agents')
    # ax1.set_ylim(-20,max)

    plt.tight_layout()
    plt.savefig(fr'{data_dir}/spins/initdist.png', dpi=100)
    plt.show()


# ------------------------------- auxiliary illustration ---------------------------------------- #

def plot_hsv_dir(w=8, h=8, dpi=50):

    fig, axes = plt.subplots() 
    axes.set_xlim(-1.5, 1.5)
    axes.set_ylim(-1.5, 1.5)

    # rescale plotting area to square
    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

    num_angs = 8
    angs = np.linspace(0, 2*np.pi, num_angs+1)

    pts = np.zeros([num_angs,3])
    x,y = 0,0
    for i,a in enumerate(angs[:-1]):
        pts[i,0] = x + np.cos(a)
        pts[i,1] = y + np.sin(a)
        pts[i,2] = a

    pos_x = pts[:,0]
    pos_y = pts[:,1]
    ori = pts[:,2]

    norm = mpl.colors.Normalize(vmin=0, vmax=2*np.pi)
    axes.scatter(pos_x, pos_y, c=ori, cmap='hsv', norm=norm, s=5000, alpha=0.5)
    axes.quiver(pos_x, pos_y, np.cos(ori), np.sin(ori), pivot='mid')

    plt.savefig(fr'hsv_dir_{dpi}.png', dpi=dpi)
    # plt.show()


def plot_LM_percep(lm_radius, vis_res, FOV, x_max=1000, y_max=1000, w=8, h=8, save_name=None):

    fig, axes = plt.subplots() 
    axes.set_xlim(0, x_max)
    axes.set_ylim(0, y_max)

    # rescale plotting area to square
    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

    # resource patch via circle
    pos_x = 400
    pos_y = 600
    radius = 50
    axes.add_patch( plt.Circle((pos_x, pos_y), radius, edgecolor='k', fill=False, zorder=1) )
    
    # landmarks via circles
    pts = [
        (0,0),
        (0,y_max),
        (x_max,0),
        (x_max,y_max),
    ]
    for pos in pts:
        axes.add_patch( plt.Circle(pos, lm_radius, edgecolor='k', fill=True, color='gray', zorder=1) )

    deg_bw_rays = 360 * FOV / vis_res
    rays = np.arange(1, vis_res+1)
    dists = lm_radius / np.tan(deg_bw_rays/2 * np.pi/180 * rays)

    cm = plt.get_cmap('plasma_r')
    cm_disc = cm(np.linspace(.1, .8, len(rays), endpoint=False))

    for i,d in enumerate(dists):
        for pos in pts:
            axes.add_patch( plt.Circle(pos, lm_radius + d, edgecolor=cm_disc[i], fill=False, zorder=1) )

    if save_name:
        plt.savefig(fr'{save_name}.png')
        plt.show()
        plt.close()
    else:
        plt.show()


def plot_near_patch(w=8, h=8):

    fig, axes = plt.subplots() 
    axes.set_xlim(0, 1000)
    axes.set_ylim(0, 1000)

    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

    res_pt = (400, 600)
    axes.add_patch( plt.Circle(res_pt, radius=50, edgecolor='k', facecolor='grey', fill=True, linewidth=1) )

    axes.add_patch( plt.Circle(res_pt, radius=100, edgecolor='cornflowerblue', fill=False, linewidth=3) )

    axes.set_xticks([])
    axes.set_yticks([])

    plt.tight_layout()
    plt.savefig(fr'near_patch.png')
    plt.close()


def plot_inits(w=8, h=8, gen_stop=1000):

    data_dir = Path(__file__).parent.parent / r'data/simulation_data/'
    with open(fr'{data_dir}/all_inits.bin','rb') as f:
        data = pickle.load(f)

    fig, axes = plt.subplots() 
    axes.set_xlim(0, 1000)
    axes.set_ylim(0, 1000)

    l,r,t,b = fig.subplotpars.left, fig.subplotpars.right, fig.subplotpars.top, fig.subplotpars.bottom
    fig.set_size_inches( float(w)/(r-l) , float(h)/(t-b) )

    num_gens = 1000
    num_pops = 50
    num_eps = 20

    locs = []

    for gen in range(num_gens):
        for pop in range(num_pops):
            for ep in range(num_eps):

                locs.append(data[gen,pop,ep,:])

        if gen == gen_stop:
            continue

    locs = np.array(locs)
    print(locs.shape)

    axes.scatter(locs[:,0], 1000-locs[:,1], color='k', s=1, alpha=.01)

    res_pt = (400, 600)
    axes.add_patch( plt.Circle(res_pt, radius=50, edgecolor='k', facecolor='grey', fill=True, linewidth=1) )

    axes.set_xticks([])
    axes.set_yticks([])

    plt.tight_layout()
    plt.savefig(fr'all_inits_genstop{gen_stop}.png')
    plt.close()



if __name__ == '__main__':

    # plot_hsv_dir(dpi=100)
    # plot_colorbar(label='Simulation Time', T = 100, scheme='light')
    # plot_LM_percep(lm_radius=100, vis_res=8, FOV=.4, save_name='landmarks_vis8_lm100')
    # plot_near_patch(save_name='near_patch')
    # relative_occurence_stacked_bars(dpi=100)
    # plot_inits(gen_stop=100)


### ----------social triangle----------- ###

    extra = ''
    # extra = 'nocoll'
    # extra = 'collinput'
    # extra = 'SinitAg100'
    # # plot_social_table_DR(metric_type='fit_og', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='fit_nosoc', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='fit_exploiter', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='fit_explorer', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='meanshift_NSET', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='meanshift_NSER', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='meanshift_ETER', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='JSspatial_OGNS', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='JSspatial_NSET', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='JSspatial_NSER', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='JSspatial_ETER', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='learning_time', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='dirent_OG', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='dirent_NS', extra=extra, dpi=100)
    # # # plot_social_table_DR(metric_type='dirent_ET', extra=extra, dpi=100)
    # # # plot_social_table_DR(metric_type='dirent_ER', extra=extra, dpi=100)
    # # # plot_social_table_DR(metric_type='meanshift_Nd+2', extra=extra, dpi=100)
    # # # plot_social_table_DR(metric_type='meanshift_Nr+2', extra=extra, dpi=100)
    # # plot_social_table_DR(metric_type='tXd_near_start', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='mean-tXd-near_patch', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='std_time_og', extra=extra, dpi=100) # std of mean(time)
    # plot_social_table_DR(metric_type='std_time_nosoc', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='std_time_locpert-rand', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='mean_std_OG', extra=extra, dpi=100) # mean of std(time) aka WIC
    # plot_social_table_DR(metric_type='mean_std_NS', extra=extra, dpi=100) # mean of std(time) aka WIC
    # plot_social_table_DR(metric_type='mean_std_PP', extra=extra, dpi=100) # mean of std(time) aka WIC
    # plot_social_table_DR(metric_type='std_time_OG', extra=extra, dpi=100) # std of all(time) aka TNW --> need to switch in util per context
    # plot_social_table_DR(metric_type='std_time_NS', extra=extra, dpi=100) # std of all(time) aka TNW --> need to switch in util per context
    # plot_social_table_DR(metric_type='std_time_PP', extra=extra, dpi=100) # std of all(time) aka TNW --> need to switch in util per context
    # plot_social_table_DR_WICTNW(suffix='OG', extra=extra, dpi=100) # WIC/TNW --> need to switch in util per context
    # plot_social_table_DR_WICTNW(suffix='NS', extra=extra, dpi=100) # WIC/TNW --> need to switch in util per context
    # plot_social_table_DR_WICTNW(suffix='PP', extra=extra, dpi=100) # WIC/TNW --> need to switch in util per context

    # plot_social_table_DR(metric_type='meanshift_OGNS', extra=extra, dpi=100)
    # plot_social_table_DR(metric_type='meanshift_time-locpert-rand', extra=extra, dpi=100)


### ----------social beeswarms----------- ###

    groups = []
    names = []
    n = 40
    # save_name='groups_all'
    save_name='groups_sc_Nall_CNN14_FNN16_vis8'
    # save_name='groups_sc_ratio_CNN14_FNN16_vis8'
    # save_name='groups_sc_ag_CNN14_FNN16_vis8'
    # save_name='groups_sc_agNd5_CNN14_FNN16_vis8'
    # save_name='groups_sc_res_CNN14_FNN16_vis8'
    # save_name='groups_sc_resNd2_CNN14_FNN16_vis8'
    # save_name='groups_sc_resNd5_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nd0_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nrw0_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nall_nocoll_CNN14_FNN16_vis8'
    # save_name='groups_sc_ratio_nocoll_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nd0_nocoll_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nall_collinput_CNN14_FNN16_vis8'
    # save_name='groups_sc_ratio_collinput_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nall_SinitAg100_CNN14_FNN16_vis8'
    # save_name='groups_sc_ratio_SinitAg100_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nd5_varycoll_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nd5_varycog_CNN14_FNN16_vis8'
    # save_name='groups_sc_Nd5' # for varytest
    # save_name='groups_sc_solo_only'
    # save_name='groups_sc_ghost_CNN14_FNN16_vis8'
    # save_name='groups_sc_varisoc_CNN14_FNN16_vis8'
    # save_name='groups_SinitAg100_flip'

    if 'Nall_C' in save_name:
        groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
    elif 'ratio_C' in save_name:
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
    elif 'ag_' in save_name:
        groups.append(('All-Map', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('300', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg300_rep{x}' for x in range(n)]))
        groups.append(('200', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg200_rep{x}' for x in range(n)]))
        groups.append(('100', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
    elif 'agNd5' in save_name:
        groups.append(('All-Map', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('300', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg300_rep{x}' for x in range(n)]))
        groups.append(('200', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg200_rep{x}' for x in range(n)]))
        groups.append(('100', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
    elif 'res_' in save_name:
        groups.append(('All-Map', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('300', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitRes300_rep{x}' for x in range(n)]))
        groups.append(('200', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitRes200_rep{x}' for x in range(n)]))
        groups.append(('100', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitRes100_rep{x}' for x in range(n)]))
        # groups.append(('1x0xRes0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_ghost_rep{x}' for x in range(20)]))
    elif 'resNd2' in save_name:
        groups.append(('All-Map', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('300', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitRes300_rep{x}' for x in range(n)]))
        groups.append(('200', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitRes200_rep{x}' for x in range(n)]))
        groups.append(('100', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitRes100_rep{x}' for x in range(n)]))
    elif 'resNd5' in save_name:
        groups.append(('All-Map', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('300', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitRes300_rep{x}' for x in range(n)]))
        groups.append(('200', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitRes200_rep{x}' for x in range(n)]))
        groups.append(('100', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitRes100_rep{x}' for x in range(n)]))
    elif 'Nd0_C' in save_name:
        # groups.append(('0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # # groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # # groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # # groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        # groups.append(('0x10', [f'sc_N11_NRW10_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x15', [f'sc_N16_NRW15_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x20', [f'sc_N21_NRW20_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # # groups.append(('5x5', [f'sc_N11_NRW5_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('10', [f'sc_N11_NRW10_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('15', [f'sc_N16_NRW15_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('20', [f'sc_N21_NRW20_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('5x5', [f'sc_N11_NRW5_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
    elif 'Nrw0_C' in save_name:
        groups.append(('0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('2', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('3', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('4', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('5', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('10', [f'sc_N11_NRW0_ND10_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('15', [f'sc_N16_NRW0_ND15_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('20', [f'sc_N21_NRW0_ND20_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
    elif 'Nall_nocoll' in save_name:
        groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        # groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        # groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        # groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        # groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        # groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        # groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        # groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
    elif 'ratio_nocoll' in save_name:
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
    elif 'Nd0_nocoll' in save_name:
        groups.append(('0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('10', [f'sc_N11_NRW10_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('15', [f'sc_N16_NRW15_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('20', [f'sc_N21_NRW20_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
    elif 'Nall_collinput' in save_name:
        groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        # groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        # groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        # groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        # groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        # groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        # groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        # groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
    elif 'ratio_collinput' in save_name:
        groups.append(('0x5',[f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x4',[f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x3',[f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x2',[f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('4x1',[f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('5x0',[f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
    elif 'Nall_SinitAg' in save_name:
        groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        # groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        # groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        # groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        # groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        # groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        # groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
    elif 'ratio_SinitAg' in save_name:
        groups.append(('0x5',[f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x4',[f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x3',[f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x2',[f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('4x1',[f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('5x0',[f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
    elif 'Nd5_varycoll' in save_name:
        groups.append(('coll', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('nocollpatch', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocollpatch_rep{x}' for x in range(n)]))
        groups.append(('nocoll', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
    elif 'Nd5_varycog' in save_name:
        groups.append(('',[f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('CNN18',[f'sc_N6_NRW0_ND5_CNN18_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('FNN64',[f'sc_N6_NRW0_ND5_CNN14_FNN64_vis8_rep{x}' for x in range(n)]))
        groups.append(('FNN16x2',[f'sc_N6_NRW0_ND5_CNN14_FNN16x2_vis8_rep{x}' for x in range(n)]))
        groups.append(('vis12',[f'sc_N6_NRW0_ND5_CNN14_FNN16_vis12_rep{x}' for x in range(n)]))
        # groups.append(('CNN18/FNN16x2',[f'sc_N6_NRW0_ND5_CNN18_FNN16x2_vis8_rep{x}' for x in range(n)]))
        # groups.append(('CNN18/FNN64x2',[f'sc_N6_NRW0_ND5_CNN18_FNN64x2_vis8_rep{x}' for x in range(n)]))
    elif 'Nd5' in save_name:
        groups.append(('Collisions', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('No Collisions', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('Collision Input', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('Initialize Near', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('N = 0/5 at 75/25', [f'sc_N6x1_5-15_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('N = 0/5 at 50/50', [f'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # groups.append(('N = 0/5 at 25/75', [f'sc_N6x1_15-5_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
    elif 'solo' in save_name:
        groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
    elif 'ghost' in save_name:
        groups.append(('D0 x Ghost', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_ghost_rep{x}' for x in range(20)]))
        groups.append(('D1', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('D1 x 100', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitRes100_rep{x}' for x in range(n)]))
        groups.append(('D1 x Ghost', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_ghost_rep{x}' for x in range(20)]))
        groups.append(('D5', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('D5 x 100', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitRes100_rep{x}' for x in range(n)]))
        groups.append(('D5 x Ghost', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_ghost_rep{x}' for x in range(20)]))
    elif 'varisoc' in save_name:
        groups.append(('', [f'sc_NX_NRWY_NDX-Y_CNN14_FNN16_vis8_rep{x}' for x in range(20)]))
        groups.append(('nocoll', [f'sc_NX_NRWY_NDX-Y_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(20)]))
        groups.append(('collinput', [f'sc_NX_NRWY_NDX-Y_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(20)]))
        groups.append(('SinitAg100', [f'sc_NX_NRWY_NDX-Y_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(20)]))
    elif 'flip' in save_name:
        groups.append(('N = 0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        # groups.append(('Nr=5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(40)]))
        # groups.append(('Nd=5,A', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(40)]))
        # groups.append(('Nd=5,B', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(40)]))
        # groups.append(('Nd=5,C', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(40)]))
        groups.append(('N = 0/5 at 75/25', [f'sc_N6x1_5-15_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('N = 0/5 at 50/50', [f'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('N = 0/5 at 25/75', [f'sc_N6x1_15-5_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('N = 5', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        # 
        # groups.append(('N = 0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(40)]))
        # groups.append(('N = 0/5 at 75/25', [f'sc_N6x1_5-15_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(40)]))
        # groups.append(('N = 0/5 at 50/50', [f'sc_N6x1_10-10_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(40)]))
        # groups.append(('N = 0/5 at 25/75', [f'sc_N6x1_15-5_NRW0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(40)]))
        # groups.append(('N = 5', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(40)]))
    elif 'groups_all' in save_name:
        groups.append(('0x0', [f'sc_N1_NRW0_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_rep{x}' for x in range(n)])) #
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(n)])) #
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(n)])) #
        groups.append(('1x0', [f'sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x0', [f'sc_N3_NRW0_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x0', [f'sc_N4_NRW0_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('4x0', [f'sc_N5_NRW0_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('5x0', [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x1', [f'sc_N2_NRW1_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x1', [f'sc_N3_NRW1_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x1', [f'sc_N4_NRW1_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x1', [f'sc_N5_NRW1_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('4x1', [f'sc_N6_NRW1_ND4_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x2', [f'sc_N3_NRW2_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x2', [f'sc_N4_NRW2_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x2', [f'sc_N5_NRW2_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('3x2', [f'sc_N6_NRW2_ND3_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x3', [f'sc_N4_NRW3_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x3', [f'sc_N5_NRW3_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('2x3', [f'sc_N6_NRW3_ND2_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x4', [f'sc_N5_NRW4_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)]))
        groups.append(('1x4', [f'sc_N6_NRW4_ND1_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #
        groups.append(('0x5', [f'sc_N6_NRW5_ND0_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)])) #


    # test = 'dist_shift_OGNS'
    # cmap = 'berlin'
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name, legend=False)

    # test = 'time-locpert-rand'
    # cmap = 'dist_shift_OGNS'
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)

    # test = 'time_og'
    # cmap = ''
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)

    # test = 'dist_shift_ETER'
    # cmap = 'fit_og'
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)

    # test = 'dist_dirent_NS'
    # # cmap = 'dist_shift_OGNS'
    # # cmap = 'near_patch'
    # cmap = 'in_transit'
    # # cmap = 'fit_og'
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)

    # test = 'tXd_near_patch'
    # cmap = ''
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)

    # test = 'dist_shift_OGNS'
    # test = 'dist_shift_NSET'
    # test = 'dist_shift_NSER'
    # test = 'dist_shift_ETER'
    # test = 'dist_shift_NSETs'
    # test = 'dist_shift_ETERs'
    # test = 'time-locpert-rand'
    # test = 'dist-locpert-rand'
    # test = 'dist-locpert-600600'
    # test = 'dist-locpert-600400'
    # test = 'dist-locpert-400600'
    # test = 'dist-locpert-800800'
    # test = 'time_og'
    # test = 'time_nosoc'
    # test = 'time_exploiter'
    test = 'time_vary'
    # test = 'dist_JSspatial_OGNS'
    # test = 'dist_std_NS'
    # test = 'dist_dirent_NS'
    # test = 'dist_distance'
    # # test = 'dist_time'
    cmap = ''
    # cmap = 'berlin'
    # cmap = 'fit_NS'
    # cmap = 'dist_shift_OGNS'
    # cmap = 'dist_shift_NSET'
    # cmap = 'dist_shift_ETER'
    # cmap = 'dist_JSspatial_OGNS'
    # cmap = 'dist_JSspatial_NSET'
    # cmap = 'dist-locpert-rand'
    # cmap = 'fit_og'
    # # cmap = 'fit_ET'
    # # cmap = 'by_run'

    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)
    # plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name, legend=False)

    # plot_mult_EA_trends_groups_endonly_means_varytest(groups,save_name=save_name)

    # plot_mult_EA_trends_groups_endonly_indivs(groups,plot_type='norm_byOG',save_name=save_name)
    # plot_mult_EA_trends_groups_endonly_indivs(groups,plot_type='norm_byBEt',save_name=save_name)
    # plot_mult_EA_trends_groups_endonly_indivs(groups,plot_type='norm_byNS',save_name=save_name)
    # plot_mult_EA_trends_groups_endonly_indivs(groups,plot_type='patch600600_byOG',save_name=save_name)
    # plot_mult_EA_trends_groups_endonly_indivs(groups,plot_type='patch600600_byBEt',save_name=save_name)
    # plot_mult_EA_trends_groups_endonly_indivs(groups,plot_type='patch600600_byNS',save_name=save_name)

    # flat = []
    # for run in groups:
    #     flat.extend(run[1]) # skip group names
    # for order in ['dist_shift_OGNS','time-locpert-rand']:
    #     for dist in ['time_OG','time_NS','time_PP']:
    #         plot_mult_EA_trends_groups_endonly_indivs_stdevTT(flat,order_type=order,dist_type=dist,save_name=save_name)


    # tests = [
    #     'dist_shift_OGNS',
    #     'dist_shift_NSET',
    #     # 'dist_shift_NSER',
    #     'dist_shift_ETER',
    #     # 'time_nosoc',
    #     # 'time_ET',
    #     # 'dist_JSspatial_OGNS',
    #     # 'dist_JSspatial_NSET',
    #     # 'dist_JSspatial_NSETs',
    #     # 'dist_JSspatial_ETERs',
    #     # 'dist_JSspatial_Nd+2',
    #     # 'dist_dirent_NS',
    #     # 'dist_dirent_ET',
    #     # 'dist_shift_Nd+2',
    #     # 'dist_shift_SinitAg100-1',
    #     # 'dist_shift_NSETs',
    #     # 'dist_shift_ETERs',
    #     # 'dist_learning_time',
    #     # 'dist_distance',
    #     # 'dist_time',
    #     # 'dist_tXd_near_start',
    #     # 'dist_tXd_near_patch',
    #     ]
    # for test in tests:
    #     for cmap in ['berlin']:
    #     # for cmap in ['dist_shift_NSET']:
    #     # for cmap in ['dist_shift_OGNS']:
    #     # for cmap in ['dist_shift_ETER']:
    #     # for cmap in ['dist_JSspatial_NSET']:
    #     # for cmap in ['fit_og']:
    #     # for cmap in ['fit_ET']:
    #     # for cmap in ['by_run']:
    #         plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)


    # tests = [
    #     # 'dist_shift_OGNS',
    #     # 'dist_shift_NSET',
    #     # 'dist_shift_NSER',
    #     # 'dist_shift_ETER',
    #     # 'time_nosoc',
    #     # 'time_ET',
    #     'dist_JSspatial_OGNS',
    #     # 'dist_JSspatial_NSET',
    #     # 'dist_JSspatial_NSETs',
    #     # 'dist_JSspatial_ETERs',
    #     # 'dist_JSspatial_Nd+2',
    #     # 'dist_dirent_NS',
    #     # 'dist_dirent_ET',
    #     # 'dist_shift_Nd+2',
    #     # 'dist_shift_SinitAg100-1',
    #     # 'dist_shift_NSETs',
    #     # 'dist_shift_ETERs',
    #     # 'dist_learning_time',
    #     # 'dist_distance',
    #     # 'dist_time',
    #     # 'dist_tXd_near_start',
    #     # 'dist_tXd_near_patch',
    #     ]
    # for test in tests:
    #     # for cmap in ['berlin']:
    #     # for cmap in ['dist_shift_NSET']:
    #     for cmap in ['dist_shift_OGNS']:
    #     # for cmap in ['dist_shift_ETER']:
    #     # for cmap in ['dist_JSspatial_NSET']:
    #     # for cmap in ['fit_og']:
    #     # for cmap in ['fit_ET']:
    #     # for cmap in ['by_run']:
    #         plot_mult_EA_trends_groups_endonly_means(groups,metric_type=test,cmap=cmap,save_name=save_name)



    # if 'SinitAg' in save_name:
    #     metric_type1, metric_type2 = ('dist_shift_OGNS', 'JS_mean_OGNS')
    # else:
    #     metric_type1, metric_type2 = ('dist_shift_NSET', 'JS_mean_NSET')

    metric_type1, metric_type2 = ('dist_shift_OGNS', 'time-locpert-rand')
    # metric_type1, metric_type2 = ('time_nosoc', 'time_locpert-rand')
    # metric_type1, metric_type2 = ('dist_shift_NSER', 'JS_mean_NSER'),
    # metric_type1, metric_type2 = ('dist_shift_ETER', 'JS_mean_ETER'),
    # metric_type1, metric_type2 = ('time_nosoc', 'JS_mean_NSET'),
    # metric_type1, metric_type2 = ('dist_shift_NSETs', 'JS_mean_NSETs'),
    # metric_type1, metric_type2 = ('dist_shift_ETERs', 'JS_mean_ETERs'),
    color_types = [
        # '',
        # # 'COM',
        'num_X_COM',
        # # 'num_direct',
        # # 'num_rand',
        # # 'num_total',
        # # 'num_direct_split',
        # 'heatmap',
        # 'heatmap_fit_OG',
        # # 'learning_time',
        # # 'dirent_OG',
        # 'dirent_NS',
        # # 'dirent_ET',
        # # 'dirent_ER',
        # 'fit_OG',
        # # 'fit_NS',
        # # 'fit_PP',
        # # 'fit_ET',
        # # 'fit_ER',
        # 'std_OG',
        # 'std_NS',
        # 'std_PP',
        # # 'Sinit_dist',
        # # 'dist_shift_OGNS',
        # # 'dist_shift_NSET',
        # # 'dist_shift_NSER',
        # 'dist_shift_ETER',
        # # 'dist_shift_NSETs',
        # # 'dist_shift_ETERs',
        # 'dist_JSspatial_OGNS',
        # # 'dist_JSspatial_NSET',
        # # 'dist_JSspatial_ETER',
        # # 'dist_JSspatial_NSETs',
        # # 'dist_JSspatial_ETERs',
        # # 'dist_JSspatial_Nd+2',
        # # 'dist_shift_Nd+2',
        # # 'dist_shift_Nr+2',
        # # 'dist_nosoc',
        # # 'dist_nosoc-vir',
        # 'types',
        # 'tXd_near_start',
        # 'tXd_in_transit',
        # 'tXd_near_patch',
        # # 'dist-diff_OGNS',
        # # 'dist-locpert-rand',
        # # 'time-locpert-rand',
        # # 'spatialnoise',
        # # 'dist_varisoc',
    ]
    for color in color_types:
        plot_mult_EA_trends_groups_2D(groups, metric_type1=metric_type1, metric_type2=metric_type2, color_type=color, save_name=save_name)

    #     for i in range(1000):
    #         group = groups[i]
    #         # plot_mult_EA_trends_groups_2D([group], metric_type1=metric_type1, metric_type2=metric_type2, color_type='', save_name=f'groups_sc_Nall_CNN14_FNN16_vis8_2D_{group[0]}')
    #         # plot_mult_EA_trends_groups_2D([group], metric_type1=metric_type1, metric_type2=metric_type2, color_type='fit_OG', cbar=False, save_name=f'groups_sc_Nall_CNN14_FNN16_vis8_2D_{group[0]}')

    # plot_metric_hist(groups, 'time_og', True, save_name)
    # plot_metric_hist(groups, 'time_nosoc', True, save_name)
    # plot_metric_hist(groups, 'time_locpert-rand', True, save_name)
    # plot_metric_hist(groups, 'shift_OGNS', True, save_name)
    # plot_metric_hist(groups, 'time-locpert-rand', True, save_name)
    # # plot_metric_hist(groups, 'std_NS', False, save_name)
    # # plot_metric_hist(groups, 'dist_og', False, save_name)
    # # plot_metric_hist(groups, 'dist_nosoc', False, save_name)
    # # plot_metric_hist(groups, 'dist-diff_OGNS', False, save_name)
    # # plot_metric_hist(groups, 'dist-locpert-rand', False, save_name)
    # # plot_metric_hist(groups, 'spatialnoise', False, save_name)

    # params = plot_groups_2D_regression(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name)
    # plot_fit_hist(params, groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name)

    # plot_2D_GMM(groups, metric_type1, metric_type2, save_name)

    # relative_stacked_bars_social(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, dpi=100)

    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='types', dpi=100)
    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='fits', dpi=100)
    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='ETER', dpi=100)
    # # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='dirent_OG', dpi=100)
    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='dirent_NS', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='learning_time', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='Nd+2', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='Nr+2', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='dist', dpi=100)
    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='tXd-near_start', dpi=100)
    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='tXd-in_transit', dpi=100)
    # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='tXd-near_patch', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='tXd-at_patch', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='perf', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='JS', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='std_OG', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='std_NS', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='std_PP', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='dist-locpert-rand', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='time-locpert-rand', dpi=100)
    # # plot_social_pies(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name, plot_type='spatialnoise', dpi=100)

    # plot_foll_gradient(groups, save_name=save_name, dpi=100)

    # mult_perturb_by_fit(groups,metric_type1,metric_type2,plot_type='OGNS',save_name=save_name)
    # mult_perturb_by_fit(groups,metric_type1,metric_type2,plot_type='OGPP',save_name=save_name)
    # mult_perturb_by_fit(groups,metric_type1,metric_type2,plot_type='NSET',save_name=save_name)
    # mult_perturb_by_fit(groups,metric_type1,metric_type2,plot_type='ETER',save_name=save_name)
    # mult_perturb_by_fit(groups,metric_type1,metric_type2,plot_type='init-ETER',save_name=save_name)
    # mult_perturb_by_fit(groups,metric_type1,metric_type2,plot_type='timeOG-learntime',save_name=save_name)
    # plot_ternary(groups,save_name=save_name)

    # groups = []
    # groups.append(('all', ['sc_N2_NRW0_ND1_CNN14_FNN16_vis8_rep0']))
    # groups.append(('100', ['sc_N2_NRW0_ND1_CNN14_FNN16_vis8_SinitAg100_rep0']))
    # plot_init_socdist(groups)

    # plot_spin_violins(groups, metric_type1=metric_type1, metric_type2=metric_type2, save_name=save_name)

    list_data_types = [
        'dist_COM_near_start',
        'dist_COM_in_transit',
        'dist_COM_near_patch',
        'ori_COM_near_start',
        'ori_COM_in_transit',
        'ori_COM_near_patch',
        'dist_COM_direct_near_start',
        'dist_COM_direct_in_transit',
        'dist_COM_direct_near_patch',
        'ori_COM_direct_near_start',
        'ori_COM_direct_in_transit',
        'ori_COM_direct_near_patch',
        'dist_nearest_near_start',
        'dist_nearest_in_transit',
        'dist_nearest_near_patch',
        'ori_nearest_near_start',
        'ori_nearest_in_transit',
        'ori_nearest_near_patch',
    ]

    # for dt in list_data_types:
    #     plot_COM_violins(groups, data_type=dt, save_name=save_name)


### ----------multievo----------- ###

    # for n in range(20):
    #     plot_mult_EA_trends_multievo(names=[f'sc_N2_multi_CNN14_FNN16_vis8_rep{x}' for x in range(n,n+1)], val='cen', save_name=f'sc_N2_multi_ag{n}')
    # for n in range(20):
    #     plot_mult_EA_trends_multievo(names=[f'sc_N2_multi_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n,n+1)], val='cen', save_name=f'sc_N2_SinitAg100_multi_ag{n}')
    # for n in range(20):
    #     plot_mult_EA_trends_multievo(names=[f'sc_N3_multi_CNN14_FNN16_vis8_rep{x}' for x in range(n,n+1)], val='cen', save_name=f'sc_N3_multi_ag{n}')
    # for n in range(20):
    #     plot_mult_EA_trends_multievo(names=[f'sc_N4_multi_CNN14_FNN16_vis8_rep{x}' for x in range(n,n+1)], val='cen', save_name=f'sc_N4_multi_ag{n}')
    # for n in range(20):
    #     plot_mult_EA_trends_multievo(names=[f'sc_N6_multi_CNN14_FNN16_vis8_rep{x}' for x in range(n,n+1)], val='cen', save_name=f'sc_N6_multi_ag{n}')
    # n = 20
    # plot_mult_EA_trends_multievo(names=[f'sc_N2_multi_CNN14_FNN16_vis8_rep{x}' for x in range(n)], val='cen', save_name=f'sc_N2_multi')
    # plot_mult_EA_trends_multievo(names=[f'sc_N2_multi_CNN14_FNN16_vis8_SinitAg100_rep{x}' for x in range(n)], val='cen', save_name=f'sc_N2_SinitAg100_multi')
    # plot_mult_EA_trends_multievo(names=[f'sc_N6_multi_CNN14_FNN16_vis8_rep{x}' for x in range(n)], val='cen', save_name=f'sc_N6_multi')


### ----------pop runs----------- ###

    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed10k_rep{x}')
    # plot_mult_EA_trends(names, val='cen', archive=True, save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')

    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis6_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis6_PGPE_ss20_mom8_p50e20_valcen') 
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis10_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis10_PGPE_ss20_mom8_p50e20_valcen') 
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis12_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis12_PGPE_ss20_mom8_p50e20_valcen') 
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis14_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis14_PGPE_ss20_mom8_p50e20_valcen') 
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis16_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis16_PGPE_ss20_mom8_p50e20_valcen') 
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis24_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis24_PGPE_ss20_mom8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis32_PGPE_ss20_mom8_p50e20_valcen')

    # plot_mult_EA_trends([f'sc_CNN12_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN12_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN13_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN13_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN15_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN15_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN16_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN16_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN17_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN17_FNN2_vis8_PGPE_ss20_mom8_p50e20_valcen')
    
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov2_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov2_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov3_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov3_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov35_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov35_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov45_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov45_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov5_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov5_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov6_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov6_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov7_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov7_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov8_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov8_p50e20_valcen')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov875_rep{x}' for x in range(20)], val='cen', 
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_fov875_p50e20_valcen')

    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_p50e20_dist_maxWF')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_p9WF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_p50e20_dist_p9WF')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_p8WF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_p50e20_dist_p8WF')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_PGPE_ss20_mom8_p50e20_dist_mlF')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mWF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_dist_mWF_n0_PGPE_ss20_mom8_p50e20')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_msWF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_dist_msWF_n0_PGPE_ss20_mom8_p50e20')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_sWF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_dist_sWF_n0_PGPE_ss20_mom8_p50e20')
    # plot_mult_EA_trends([f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_ssWF_n0_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_CNN14_FNN2_vis8_dist_ssWF_n0_PGPE_ss20_mom8_p50e20')

    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis8_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis8_lm100')
    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis10_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis10_lm100')
    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis12_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis12_lm100')
    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis16_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis16_lm100')
    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis24_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis24_lm100')
    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis32_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis32_lm100')
    # plot_mult_EA_trends([f'sc_lm_CNN14_FNN2_p50e20_vis64_lm100_rep{x}' for x in range(20)], val='cen',
    #                     save_name='sc_lm_CNN14_FNN2_p50e20_vis64_lm100')

    # names = [f'sc_N6_NRW0_ND5_CNN14_FNN16_vis8_collinput_rep{x}' for x in range(40)]
    # plot_mult_EA_trends(names, val='cen', save_name='5x0-collinput')

    # names = [f'sc_N21_NRW20_ND0_CNN14_FNN16_vis8_nocoll_rep{x}' for x in range(40)]
    # plot_mult_EA_trends(names, val='cen', save_name='0x20')


### ----------group pop runs----------- ###

    # ### SEED ###
    # groups = []
    # groups.append(('seed 1k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('seed 10k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed10k_rep{x}' for x in range(20)]))
    # groups.append(('seed 20k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed20k_rep{x}' for x in range(20)]))
    # groups.append(('seed 30k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed30k_rep{x}' for x in range(20)]))
    # groups.append(('seed 40k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed40k_rep{x}' for x in range(20)]))
    # # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_seed')
    # # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_seed')
    # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_seed_CNN14_FNN16_vis8_endonly_mean')


    # ### FEAT ###
    # groups = []
    # # groups.append(('CNN 1122', [f'sc_CNN1122_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(15)]))
    # # groups.append(('CNN 1124', [f'sc_CNN1124_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(53)]))
    # groups.append(('CNN 2', [f'sc_CNN12_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('CNN 3', [f'sc_CNN13_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('CNN 4', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('CNN 5', [f'sc_CNN15_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('CNN 6', [f'sc_CNN16_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('CNN 7', [f'sc_CNN17_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups,val='cen',archive=True,save_name='groups_singlecorner_CNN')
    # # # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_CNN')
    # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_feat_CNN14_FNN16_vis8_endonly_mean')


    # ## VIS ###
    # groups = []
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis6_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis6_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 6$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 8$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis10_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis10_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 10$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis12_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis12_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 12$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis14_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis14_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 14$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis16_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis16_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 18$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis18_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis18_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 18$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis20_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis20_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 20$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis24_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis24_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 24$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\upsilon = 32$', names))
    # # # # groups.append(('vis 64', [f'sc_CNN14_FNN2_p50e20_vis64_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # # groups.append(('vis 128', [f'sc_CNN14_FNN2_p50e20_vis128_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups,val='cen',archive=True,group_est='median', save_name='groups_singlecorner_vis')
    # # # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_vis')
    # # # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_vis_CNN14_FNN16_vis8_endonly_numfound')
    # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_vis_CNN14_FNN16_vis8_endonly_mean')


    # ### FNN SIZE ###
    # groups = []
    # groups.append(('FNN 1', [f'sc_CNN14_FNN1_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('FNN 2', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # groups.append(('FNN 3', [f'sc_CNN14_FNN3_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('FNN 4', [f'sc_CNN14_FNN4_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # groups.append(('FNN 8', [f'sc_CNN14_FNN8_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('FNN 16', [f'sc_CNN14_FNN16_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('FNN 2x2', [f'sc_CNN14_FNN2x2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # groups.append(('FNN 2x3', [f'sc_CNN14_FNN2x3_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('FNN 2x4', [f'sc_CNN14_FNN2x4_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # groups.append(('FNN 2x8', [f'sc_CNN14_FNN2x8_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('FNN 2x16', [f'sc_CNN14_FNN2x16_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups,val='cen',archive=True,save_name='groups_singlecorner_integrator_size')
    # # # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_integrator_size')
    # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_fnnsize_CNN14_FNN16_vis8_endonly_mean')


    # ### FOV ###
    # groups = []
    # groups.append(('FOV 2', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov2_rep{x}' for x in range(20)]))
    # groups.append(('FOV 3', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov3_rep{x}' for x in range(20)]))
    # # groups.append(('FOV35', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov35_rep{x}' for x in range(20)]))
    # groups.append(('FOV 4', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # groups.append(('FOV45', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov45_rep{x}' for x in range(20)]))
    # groups.append(('FOV 5', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov5_rep{x}' for x in range(20)]))
    # groups.append(('FOV 6', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov6_rep{x}' for x in range(20)]))
    # groups.append(('FOV 7', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov7_rep{x}' for x in range(20)]))
    # groups.append(('FOV 8', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov8_rep{x}' for x in range(20)]))
    # groups.append(('FOV 875', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_fov875_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups,val='cen',archive=True,save_name='groups_singlecorner_FOV')
    # # # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_FOV')
    # # # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_fov_CNN14_FNN16_vis8_endonly_numfound')
    # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_fov_CNN14_FNN16_vis8_endonly_mean')

    # # +ext
    # groups.append(('fov94, vis16', [f'sc_CNN14_FNN2_p50e20_vis16_PGPE_ss20_mom8_fov94_rep{x}' for x in range(20)]))
    # groups.append(('fov97, vis32', [f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_fov97_rep{x}' for x in range(20)]))
    # groups.append(('fov94, vis16, FNN16', [f'sc_CNN14_FNN16_p50e20_vis16_PGPE_ss20_mom8_fov94_rep{x}' for x in range(20)]))
    # groups.append(('fov97, vis32, FNN16', [f'sc_CNN14_FNN16_p50e20_vis32_PGPE_ss20_mom8_fov97_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_FOV_ext')
    # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_FOV_ext')


    # ## DIST ###
    # groups = []
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed10k_rep{x}')
    # groups.append((r'$\sigma = 0$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_ssWF_n0_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_ssWF_n0_seed10k_rep{x}')
    # groups.append((r'$\sigma = 0.1$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_sWF_n0_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_sWF_n0_seed10k_rep{x}')
    # groups.append((r'$\sigma = 0.2$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_msWF_n0_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_msWF_n0_seed10k_rep{x}')
    # groups.append((r'$\sigma = 0.3$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mWF_n0_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mWF_n0_seed10k_rep{x}')
    # groups.append((r'$\sigma = 0.4$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_seed10k_rep{x}')
    # groups.append((r'$\sigma = 0.5$', names))
    # names = []
    # for x in range(20):
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_rep{x}')
    #     names.append(f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_seed10k_rep{x}')
    # groups.append((r'$\sigma = 1$', names))
    # plot_mult_EA_trends_groups(groups,val='cen',archive=True,group_est='median', save_name='groups_singlecorner_WF_scaling_s10')
    # # # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_WF_scaling_s10')
    # # # plot_mult_EA_trends_groups_endonly_perfect(groups, val='cen', save_name='groups_endonly_singlecorner_WF_scaling_s10')
    # # # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_dist_CNN14_FNN16_vis8_endonly_numfound')
    # plot_mult_EA_trends_groups_endonly_sums(groups,archive=True,save_name='groups_sc_N1_dist_CNN14_FNN16_vis8_endonly_mean')

    # groups = []
    # groups.append(('full WF, no noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_rep{x}' for x in range(20)]))
    # groups.append(('full WF, 0.1 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n1_rep{x}' for x in range(20)]))
    # groups.append(('full WF, 0.2 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n2_rep{x}' for x in range(20)]))
    # groups.append(('full WF, 0.3 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n3_rep{x}' for x in range(20)]))
    # groups.append(('full WF, 0.4 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n4_rep{x}' for x in range(20)]))
    # # groups.append(('sWF_n0', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_sWF_n0_rep{x}' for x in range(20)]))
    # # groups.append(('sWF_n1', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_sWF_n1_rep{x}' for x in range(20)]))
    # groups.append(('no dist scaling', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_WF_noise')
    # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_singlecorner_WF_noise')

    ### RES POS ###
    # groups = []
    # groups.append(('res55', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res55_rep{x}' for x in range(20)]))
    # groups.append(('res54', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res54_rep{x}' for x in range(20)]))
    # groups.append(('res53', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res53_rep{x}' for x in range(20)]))
    # groups.append(('res52', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res52_rep{x}' for x in range(20)]))
    # groups.append(('res51', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res51_rep{x}' for x in range(20)]))
    # # groups.append(('res50', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res50_rep{x}' for x in range(20)]))
    # groups.append(('res44', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('res43', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res43_rep{x}' for x in range(20)]))
    # groups.append(('res42', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res42_rep{x}' for x in range(20)]))
    # groups.append(('res41', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res41_rep{x}' for x in range(20)]))
    # # groups.append(('res40', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res40_rep{x}' for x in range(20)]))
    # groups.append(('res33', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res33_rep{x}' for x in range(20)]))
    # groups.append(('res32', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res32_rep{x}' for x in range(20)]))
    # groups.append(('res31', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res31_rep{x}' for x in range(20)]))
    # # groups.append(('res30', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res30_rep{x}' for x in range(20)]))
    # groups.append(('res22', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res22_rep{x}' for x in range(20)]))
    # groups.append(('res21', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res21_rep{x}' for x in range(20)]))
    # # groups.append(('res20', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res20_rep{x}' for x in range(20)]))
    # groups.append(('res11', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res11_rep{x}' for x in range(20)]))
    # # groups.append(('res10', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res10_rep{x}' for x in range(20)]))
    # groups.append(('res00', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res0_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_res_pos')

    # groups = []
    # groups.append(('res55', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res55_rep{x}' for x in range(20)]))
    # groups.append(('res44', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('res33', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res33_rep{x}' for x in range(20)]))
    # groups.append(('res22', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res22_rep{x}' for x in range(20)]))
    # groups.append(('res11', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res11_rep{x}' for x in range(20)]))
    # groups.append(('res00', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res0_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_res_pos_diag')

    # groups = []
    # groups.append(('res55', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res55_rep{x}' for x in range(20)]))
    # groups.append(('res54', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res54_rep{x}' for x in range(20)]))
    # groups.append(('res53', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res53_rep{x}' for x in range(20)]))
    # groups.append(('res52', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res52_rep{x}' for x in range(20)]))
    # groups.append(('res51', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res51_rep{x}' for x in range(20)]))
    # # groups.append(('res50', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res50_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_res_pos_5s')
    # groups = []
    # groups.append(('res44', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('res43', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res43_rep{x}' for x in range(20)]))
    # groups.append(('res42', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res42_rep{x}' for x in range(20)]))
    # groups.append(('res41', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res41_rep{x}' for x in range(20)]))
    # # groups.append(('res40', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res40_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_res_pos_4s')
    # groups = []
    # groups.append(('res33', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res33_rep{x}' for x in range(20)]))
    # groups.append(('res32', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res32_rep{x}' for x in range(20)]))
    # groups.append(('res31', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res31_rep{x}' for x in range(20)]))
    # # groups.append(('res30', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res30_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_res_pos_3s')
    # groups = []
    # groups.append(('res22', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res22_rep{x}' for x in range(20)]))
    # groups.append(('res21', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res21_rep{x}' for x in range(20)]))
    # # groups.append(('res20', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res20_rep{x}' for x in range(20)]))
    # groups.append(('res11', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res11_rep{x}' for x in range(20)]))
    # # groups.append(('res10', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res10_rep{x}' for x in range(20)]))
    # groups.append(('res00', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_res0_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_res_pos_210s')


    ### NOISE ###
    # groups = []
    # groups.append(('no noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('angl n05', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_angl_n05_rep{x}' for x in range(20)]))
    # groups.append(('angl n10', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_angl_n10_rep{x}' for x in range(20)]))
    # groups.append(('angl n15', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_angl_n15_rep{x}' for x in range(20)]))
    # groups.append(('angl n20', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_angl_n20_rep{x}' for x in range(20)]))
    # # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_angl_noise')
    # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_singlecorner_angl_noise')

    # groups = []
    # groups.append(('no noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('act n05', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_act_n05_rep{x}' for x in range(20)]))
    # groups.append(('act n15', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_act_n15_rep{x}' for x in range(20)]))
    # groups.append(('act n20', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_act_n20_rep{x}' for x in range(20)]))
    # # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_angl_noise')
    # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_singlecorner_angl_noise')

    ## BOUNDARY_SCALE
    # groups = []
    # groups.append(('BS 0', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('BS 500', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_bound500_rep{x}' for x in range(20)]))
    # groups.append(('BS 1000', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_bound1000_rep{x}' for x in range(20)]))
    # groups.append(('maxWF, BS 0', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_rep{x}' for x in range(20)]))
    # groups.append(('maxWF, BS 500', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_bound500_rep{x}' for x in range(20)]))
    # groups.append(('maxWF, BS 1000', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_bound1000_rep{x}' for x in range(20)]))
    # groups.append(('mlWF, BS 0', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_rep{x}' for x in range(20)]))
    # groups.append(('mlWF, BS 500', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_bound500_rep{x}' for x in range(20)]))
    # groups.append(('mlWF, BS 1000', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_bound1000_rep{x}' for x in range(20)]))
    # groups.append(('VIS 32', [f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # groups.append(('VIS 32, BS 500', [f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_bound500_rep{x}' for x in range(20)]))
    # groups.append(('VIS 32, BS 1000', [f'sc_CNN14_FNN2_p50e20_vis32_PGPE_ss20_mom8_bound1000_rep{x}' for x in range(20)]))
    # # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_boundary_scale')
    # plot_mult_EA_trends_groups_endonly(groups, val='cen', archive=True, save_name='groups_endonly_singlecorner_boundary_scale')



    ### LANDMARKS ###
    # groups = []
    # groups.append(('resolution = 8', [f'sc_lm_CNN14_FNN2_p50e20_vis8_lm100_rep{x}' for x in range(20)]))
    # groups.append(('resolution = 10', [f'sc_lm_CNN14_FNN2_p50e20_vis10_lm100_rep{x}' for x in range(20)]))
    # groups.append(('resolution = 12', [f'sc_lm_CNN14_FNN2_p50e20_vis12_lm100_rep{x}' for x in range(20)]))
    # groups.append(('resolution = 16', [f'sc_lm_CNN14_FNN2_p50e20_vis16_lm100_rep{x}' for x in range(20)]))
    # groups.append(('resolution = 24', [f'sc_lm_CNN14_FNN2_p50e20_vis24_lm100_rep{x}' for x in range(20)]))
    # groups.append(('resolution = 32', [f'sc_lm_CNN14_FNN2_p50e20_vis32_lm100_rep{x}' for x in range(20)]))
    # groups.append(('resolution = 64', [f'sc_lm_CNN14_FNN2_p50e20_vis64_lm100_rep{x}' for x in range(20)]))
    # # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_landmarks')
    # plot_mult_EA_trends_groups_endonly(groups, val='cen', save_name='groups_endonly_landmarks')

    # groups = []
    # groups.append(('vis8', [f'sc_lm_CNN14_FNN2_p50e20_vis8_lm100_rep{x}' for x in range(20)]))
    # groups.append(('vis16', [f'sc_lm_CNN14_FNN2_p50e20_vis16_lm100_rep{x}' for x in range(20)]))
    # groups.append(('vis8 + LM s300', [f'sc_lm_CNN14_FNN2_p50e20_vis8_lm300_rep{x}' for x in range(20)]))
    # plot_mult_EA_trends_groups(groups, val='cen', save_name='groups_singlecorner_landmarks_size')


### ----------val noise----------- ###

    groups = []
    # noise = ('self_dist', ['no_noise', 'dist_n025', 'dist_n05'])
    # # noise = ('self_dist', ['no_noise', 'dist_n05', 'dist_n10'])

    noise = ('self_angle', ['no_noise', 'angle_n05', 'angle_n10'])
    # # noise = ('dist', ['no_noise', 'dist_n50', 'dist_n100'])
    # # # noise = ('self_angle', ['no_noise', 'angle_n05', 'angle_n10', 'angle_n20'])
    # # # noise = ('dist', ['no_noise', 'dist_n50', 'dist_n100', 'dist_n200'])
    # # # # noise = ('LM_angle', ['no_noise', 'lmangle_n05', 'lmangle_n10'])
    # # # # noise = ('ang_plus_dist', ['no_noise', 'angle_n05_dist_n50', 'angle_n10_dist_n100'])

    # # # # groups.append(('vis8', [f'sc_lm_CNN14_FNN2_p50e20_vis8_lm100_rep{x}' for x in range(20)]))
    # # # # groups.append(('vis10', [f'sc_lm_CNN14_FNN2_p50e20_vis10_lm100_rep{x}' for x in range(20)]))
    # # # # groups.append(('vis12', [f'sc_lm_CNN14_FNN2_p50e20_vis12_lm100_rep{x}' for x in range(20)]))
    # # # # groups.append(('vis16', [f'sc_lm_CNN14_FNN2_p50e20_vis16_lm100_rep{x}' for x in range(20)]))
    # # # # groups.append(('vis24', [f'sc_lm_CNN14_FNN2_p50e20_vis24_lm100_rep{x}' for x in range(20)]))
    # # # # groups.append(('vis32', [f'sc_lm_CNN14_FNN2_p50e20_vis32_lm100_rep{x}' for x in range(20)]))

    # # # for tag, names in groups:
    # # #     plot_mult_EA_trends_valnoise(names, noise, val='cen', save_name=f'valnoise_lm_{tag}')

    # # # groups.append(('vis6', [f'sc_CNN14_FNN2_p50e20_vis6_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # groups.append(('vis8', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # groups.append(('vis10', [f'sc_CNN14_FNN2_p50e20_vis10_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # groups.append(('vis12', [f'sc_CNN14_FNN2_p50e20_vis12_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # groups.append(('vis14', [f'sc_CNN14_FNN2_p50e20_vis14_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # groups.append(('vis16', [f'sc_CNN14_FNN2_p50e20_vis16_PGPE_ss20_mom8_rep{x}' for x in range(20)]))
    # # # groups.append(('vis24', [f'sc_CNN14_FNN2_p50e20_vis24_PGPE_ss20_mom8_rep{x}' for x in range(20)]))

    # # groups.append(('seed10k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed10k_rep{x}' for x in range(20)]))
    # # groups.append(('seed20k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed20k_rep{x}' for x in range(20)]))
    # # groups.append(('seed30k', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_seed30k_rep{x}' for x in range(20)]))

    # groups.append(('min-max', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_minmax_rep{x}' for x in range(20)]))
    # groups.append(('WF {0.00, 0.00}', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_maxWF_n0_rep{x}' for x in range(20)]))
    # groups.append(('WF {0.20, 0.90}', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_rep{x}' for x in range(20)]))
    # groups.append(('WF {0.25, 0.75}', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mlWF_n0_rep{x}' for x in range(20)]))
    # groups.append(('WF {0.30, 0.70}', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_mWF_n0_rep{x}' for x in range(20)]))
    # groups.append(('WF {0.35, 0.65}', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_msWF_n0_rep{x}' for x in range(20)]))
    # groups.append(('WF {0.40, 0.60}', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_sWF_n0_rep{x}' for x in range(20)]))

    # # groups.append(('full WF, 0.1 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n1_rep{x}' for x in range(20)]))
    # # groups.append(('full WF, 0.2 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n2_rep{x}' for x in range(20)]))
    # # groups.append(('full WF, 0.3 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n3_rep{x}' for x in range(20)]))
    # # groups.append(('full WF, 0.4 std noise', [f'sc_CNN14_FNN2_p50e20_vis8_PGPE_ss20_mom8_dist_WF_n4_rep{x}' for x in range(20)]))

    # for tag, names in groups:
    #     plot_mult_EA_trends_valnoise(names, noise, val='cen', save_name=f'valnoise_{tag}')


### ----------nonNNs----------- ###

    # names = [
    #     # 'rotdiff_0p0001_randbouncy',
    #     'rotdiff_0p0005_randbouncy',
    #     'rotdiff_0p001_randbouncy',
    #     'rotdiff_0p005_randbouncy',
    #     'rotdiff_0p01_randbouncy',
    #     'rotdiff_0p05_randbouncy',
    #     'rotdiff_0p10_randbouncy',
    #     'rotdiff_0p50_randbouncy',
    # ]
    # # plot_mult_EA_trends_randomwalk(names,save_name='_randbouncy')
    # # plot_mult_EA_trends_randomwalk(names,clean_outside=True,save_name='_randbouncy_clean')
    # plot_mult_EA_trends_randomwalk(names,bees=True,save_name='_randbouncy_bees')
    # # plot_mult_EA_trends_randomwalk(names,bees=True,norm_outside=True,save_name='_randbouncy_beesnorm')
    # # # plot_mult_EA_trends_randomwalk(names,clean_outside=True,bees=True,save_name='_randbouncy_beesclean')
    # names = [
    #     'rotdiff_0p01_randbouncy',
    #     # 'rotdiff_0p01_randbouncy_N2',
    #     'rotdiff_0p01_randbouncy_N5',
    #     'rotdiff_0p01_randbouncy_N10',
    #     'rotdiff_0p01_randbouncy_N15',
    #     'rotdiff_0p01_randbouncy_N20',
    # ]
    # # plot_mult_EA_trends_randomwalk(names,social=True,save_name='_randbouncy_social')
    # # plot_mult_EA_trends_randomwalk(names,social=True,clean_outside=True,save_name='_randbouncy_social_clean')
    # plot_mult_EA_trends_randomwalk(names,social=True,bees=True,save_name='_randbouncy_social_bees')
    # # plot_mult_EA_trends_randomwalk(names,social=True,bees=True,norm_outside=True,save_name='_randbouncy_social_beesnorm')
    # # plot_mult_EA_trends_randomwalk(names,social=True,clean_outside=True,bees=True,save_name='_randbouncy_social_beesclean')
