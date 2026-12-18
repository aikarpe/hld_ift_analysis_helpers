import networkx as nx
import os
import json
from itertools import combinations
import matplotlib.pyplot as plt
import pandas as pd

from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
from scipy.spatial.distance import squareform
import subprocess

#----

# make csv_images:
    #       package as a function!!!

#import networkx as nx
#from itertools import combinations
import functools
#import os
#import json
#import pandas as pd

from hld_ift_analysis_helpers.montage_bits import collect_images_to_dataframe, find_needle_pos, translate_OIW, make_montage_of_experiment_df

# =============================================================================
#|| image collection into csv file                                          ||#
#||     OIW experiments are converted into virtual experiments              ||#
#||  top level functions called with settings dictionary that provide       ||#
#||     input params for processing                                         ||#
# =============================================================================

def collect_images_to_data_frame_2(root):
    """
        collect hld_ift exeriment images from a single root (experiment)
    """
    data = collect_images_to_dataframe(root)
    
    unique_experiments = list(set(data['experiment']))
    
    data['roi_x_center'] = -1
    
    for an_exp in unique_experiments:
        imgs_to_try = data[(data['experiment'] == an_exp) & (data['image_name'] == "00000.jpg")]['path'].tolist()
    
        print(imgs_to_try)
        k = input("....enter....")
    
        out = -1
        while out < 0 and imgs_to_try:
            img = imgs_to_try.pop(0)
            print(f'looking for needle position in ... `{img}`')
            response = find_needle_pos(img)
            out = response['center']
    
        print(f'experiment: `{an_exp}` done looking for needle ...')
        
        data.loc[data['experiment'] == an_exp, "roi_x_center"] = out
    
    return data

def collect_images_to_data_frame_multiple(roots, translate_dict = None):
    """
        collect multiple hld_ift experimens AND
            translate OIW experiments, if any
    """
    dfs = [collect_images_to_data_frame_2(x) for x in roots]
    data = pd.concat(dfs, ignore_index=True)
    if translate_dict:
        print(f'will translate some experiments: dictionary = `{translate_dict}`')
        translate_OIW(data, translate_dict)        

    return data

def collect_images_to_csv(roots, path_csv, translate_dict = None):
    """
        collect multiple hld_ift experimens AND
            translate OIW experiments, if any
        and output to a specified csv file
    """
    data = collect_images_to_data_frame_multiple(roots,translate_dict)
    data.to_csv(path_csv, index = False)
    return data

def analysis_path(sttgs, name):
    return os.path.join(sttgs['locations']['analysis_root'], sttgs['locations'][name])

def montage_locations(sttgs):
    if 'montage' not in sttgs['locations']:
        sttgs['locations']['montage'] = dict()
    return sttgs['locations']['montage']

def experimental_montage_location(sttgs):
    mloc = montage_locations(sttgs)
    if 'experiment' not in mloc:
        mloc['experiment'] = dict()
    return mloc['experiment']

    #locations\montage\experiment\exp_name
    

def fancy_collect_images(sttgs):
    """
        collect images using experiment settings as input
    """
    experiments = [x['path'] for x in sttgs['experiments']]
    csv_path = analysis_path(sttgs, 'csv_images')
    collect_images_to_csv(experiments, csv_path, translate_dict = sttgs['translation'])

def fancy_make_exp_montages(sttgs, experiments = [""]):
    csv_path = analysis_path(sttgs, 'csv_images')
    data = pd.read_csv(csv_path)
    experiments_use = list(set(data['experiment'].tolist())) if experiments is None or len(experiments) == 0 or experiments[0] == "" else experiments
    sttgs_mont = sttgs['montage']['experiment']        
    data['roi_x_start'] = data['roi_x_center'] - sttgs_mont['roi_width'] // 2

    output_dir = analysis_path(sttgs, 'montage_folder')
    if not os.path.isdir(output_dir):
        os.mkdir(output_dir)

    for an_exp in experiments_use:    
        out = make_montage_of_experiment_df(
            data[data['experiment'] == an_exp], 
            i_start = sttgs_mont['i_start'],
            n_images = sttgs_mont['n_images'],
            roi_width = sttgs_mont['roi_width'],
            output_path = output_dir,
            reverse_measurement_order = sttgs_mont['reverse_measurement_order'], 
            reverse_scan_order = sttgs_mont['reverse_scan_order'],
            transpose_scan_measurement = sttgs_mont['transpose_scan_measurement']
            )
        for akey in out.keys():
            d = experimental_montage_location(sttgs)
            d[akey] = out[akey]

    #def make_montage_of_experiment_df(im_data, i_start = 1, n_images = 5, roi_width = 200, test = 5, output_path = "", reverse_measurement_order = False, reverse_scan_order = False, transpose_scan_measurement = False, roi_start = -1):


def split_in_two_sets__v2(a_dict):
    """
    fn to split all component labels into two sets for consistent naming

    reorder distance matrix by element proximit
    from copilot: To reorder a distance matrix so that similar elements are placed next to each other, I recommend hierarchical clustering with optimal leaf ordering.
    """
    temp_lbls2 = functools.reduce(lambda x,y: x + y, [[a_dict[x]['solution_inner'],a_dict[x]['solution_outer']] for x in a_dict])
    N = len(temp_lbls2) 

    exp_index = functools.reduce(lambda x,y: x + y, [[zz,zz] for zz in range(N // 2)])
    sol_type = functools.reduce(lambda x,y: x + y, [[0,1] for zz in range(N // 2)])


    Mdist = np.zeros((N,N))
    for x in range(N):
        for y in range(N):
            Mdist[x,y] = set_distance(temp_lbls2[x], temp_lbls2[y])

    dist = squareform(Mdist)

    # Hierarchical clustering
    Z = linkage(dist, method="average")
    
    # Optimize ordering of elements
    Z = optimal_leaf_ordering(Z, dist)
    
    # Get new ordering
    order = leaves_list(Z)
    
    # Reorder both rows and columns
    M_sorted = Mdist[np.ix_(order, order)]
    
    print("Order:", order)
    print(Mdist)
    print(M_sorted)
    
    print([temp_lbls2[i] for i in order.tolist()])
    print([exp_index[i] for i in order.tolist()])
    print([sol_type[i] for i in order.tolist()])

    def temp_split_list(lst):
        lst_ord = [lst[i] for i in order.tolist()]
        return [lst_ord[0:N // 2], lst_ord[N // 2:N]]

    
    exp_index_sets = temp_split_list(exp_index)
    lbl_sets = temp_split_list(temp_lbls2) 

    lbl_sets_combined = [functools.reduce(lambda x,y: x.union(y), item) for item in lbl_sets]

    print(exp_index_sets)
    print(lbl_sets_combined)
    
    if set_distance(set(exp_index_sets[0]), set(exp_index_sets[1])) == 0:
        #no overlap in solution_inner and solution_outer taken from same experiment for one of clusters
        return lbl_sets_combined
    else: 
        print("assignment failed!!! Sets contain inner and outer solution from a single experiment :(((")
        return None

def split_in_two_sets(graph):
    """
    fn to split all component labels into two sets for consistent naming

    looks for two disjointed subgraphs in a graph that captures components seen together in a solution
    """

    # # of disconnected components!!!
    n = nx.number_connected_components(output['graph'])
    print(f"Number of connected components: {n}")
    
    # get subgraphs
    # Get connected components as sets of nodes
    components = list(nx.connected_components(output['graph']))
    print(components)

    if n == 2:
        return components
    else:
        return None

#>split_in_two_sets(output['graph'])

def all_list1_elements_in_list2(lst1, lst2):
    """
        fn checks if all elements of list1 are also in list2
    """ 
    return functools.reduce(lambda x, y: x and y in lst2, lst1, True)


def fancy_extract_conditions(sttgs, extract_lbls_in_1, extract_lbls_in_2, available_lbs):
    """
    fn extracts solution conditions for each measurement withing experimental set

    sttgs: a settings dictionary for analysis
    extract_lbls_in_1: a list of all component labels found in phase 1
    extract_lbls_in_2: a list of all component labels found in phase 2
    available_lbs: a dictionary of component labels found per experiment and solution type
                        {
                          "exp_name_1": {
                            "solution_inner": ["lblA1", "lblA2", ..., "lblAN"],
                            "solution_inner": ["lblB1", "lblB2", ..., "lblBM"]
                          },
                          "exp_name_2": { ...
                          },
                          ...
                        }


    """
    # output label postfix
    s1 = set(extract_lbls_in_1)
    s2 = set(extract_lbls_in_2)

    # find postfixes
    if len(s1.intersection(s2)) == 0:
        print("no overlap")
        postfix_1 = ""
        postfix_2 = ""
    else:
        postfix_1 = "1"
        postfix_2 = "2"

    print("=========================================")
    print(extract_lbls_in_1)
    print(extract_lbls_in_2)
    print(s1)
    print(s2)
    print(s1.intersection(s2))
    print(len(s1.intersection(s2)))
    print("=========================================")
    k = input("...enter...")


    
    lst_exp_labels = [x['experiment'] for x in sttgs['experiments']]
    lst_exp_path = [os.path.join(x['path'], "data.json") for x in sttgs['experiments']]

    output_lst = []

    for lbl, apath in zip(lst_exp_labels, lst_exp_path):
        with open(apath, "r") as f:
            raw_data = json.load(f)
        
        solution_objs = find_objects(raw_data, "solution_inner")

        lbls_sol_inn = available_lbs[lbl]['solution_inner']
        lbls_sol_out = available_lbs[lbl]['solution_outer']

        print("=========================================")
        print(lbl)
        print("-----------------------------------------")
        print(lbls_sol_inn)
        print("-----------------------------------------")
        print(lbls_sol_out)
        print("-----------------------------------------")

        dict_extr_fns = dict()

        # find extraction functions
        if all_list1_elements_in_list2(lbls_sol_inn, extract_lbls_in_1) and \
                all_list1_elements_in_list2(lbls_sol_out, extract_lbls_in_2):
            fn_factory("solution_inner", extract_lbls_in_1, postfix_1, dict_extr_fns)
            fn_factory("solution_outer", extract_lbls_in_2, postfix_2, dict_extr_fns)
        elif all_list1_elements_in_list2(lbls_sol_inn, extract_lbls_in_2) and \
                all_list1_elements_in_list2(lbls_sol_out, extract_lbls_in_1):
            fn_factory("solution_outer", extract_lbls_in_1, postfix_1, dict_extr_fns)
            fn_factory("solution_inner", extract_lbls_in_2, postfix_2, dict_extr_fns)
        else:
            print("no good match between extraction labels and available labels")
            exit()

        dict_extr_fns['relative_path'] = lambda obj: default_value_on_error(extract_rel_path, obj, "")

        print(dict_extr_fns)
        #...> k = input("...enter...")

        def extract_from_obj(obj):
            output = dict()
            print("'''''''''''''''''''''''''''''''''''''''''''''''''''''''")
            print(obj)

            for akey in dict_extr_fns.keys():
                output[akey] = dict_extr_fns[akey](obj)
                print(akey)
                print(dict_extr_fns[akey](obj))
                print(".......................................................")
                print(extract_rel_path(obj))            
                print(measurement_folder(obj))
                print(solution_inner(obj))
                print(solution_outer(obj))
                print(extract_solution_component_labels(obj, "solution_inner"))
                for albl in extract_solution_component_labels(obj, "solution_inner"):
                    print(f'{albl}: {extract_solution_component_weight(obj, "solution_inner", albl)}')
                print(extract_solution_component_labels(obj, "solution_outer"))
                for albl in extract_solution_component_labels(obj, "solution_outer"):
                    print(f'{albl}: {extract_solution_component_weight(obj, "solution_outer", albl)}')
            print("'''''''''''''''''''''''''''''''''''''''''''''''''''''''")
            return output

        #.....> print(extract_from_obj(obj_temp_xyxd, dict_extr_fns))
        print(extract_from_obj(obj_temp_xyxd))
        #...> k = input("conversion of test object... enter...")

        for obj in solution_objs:
            output_lst.append(extract_from_obj(obj))
            print(len(output_lst))
            print(output_lst[len(output_lst)-1])

        print("*****************************************")
        for lbl in dict_extr_fns:
            print(lbl)
        print("*****************************************")

    return  output_lst

def default_value_on_error(fn, x, default_value):
    """
        fn evaluates single prameter function and returns its value OR returns default value, if any error encountered
    """
    try:
        return fn(x)
    except:
        return default_value

def extract_rel_path(obj):
    """
        fn extracts a tail of a path from 1st image; relevant to data.json, from measurement object
    """
	return tail_of_N(obj['ift_images'][0]['path'], 4)

def extract_solution_component_weight(obj, sol_lbl, comp_lbl, default_value = 0):
    """
        fn extracts weight fraction of a component; relevant to data.json, from measurement object
    """
    return obj[sol_lbl]['components'][comp_lbl]['w'] #add  error handling to def value

def fn_factory(sol_lbl, comp_lbls, postfix, target_dict):
    """
        fn generates extraction fn for components based on their label and solution type

        postfix: str to modify component name in target object
        target_dict: a dictionary where extraction fn-s are stored
            {
              "target_name_1": <extraction fn 1>,
              "target_name_2": <extraction fn 2>,
              ...
            }
    """
	for lbl_in in comp_lbls:
        fn_temp = lambda x, sol_lbl = sol_lbl, lbl_in = lbl_in: extract_solution_component_weight(x, sol_lbl, lbl_in)
        fn = lambda anobj, fn = fn_temp: default_value_on_error(fn, anobj, 0)
        target_dict[lbl_in+postfix] = fn
        print(f'key: {lbl_in+postfix}; solution: {sol_lbl}; label: {lbl_in}') 
        print(fn(obj_temp_xyxd))
        print(target_dict[lbl_in+postfix](obj_temp_xyxd))
	return target_dict

#=======================================================================
def plot_graph(G):
    """
        fn visulizes relations between components; edge between two components mean that these components are found together in a solution; edge weight gives number of such occurances
        relevant for component label splitting into two sets
        see split_in_two_sets()
        G: graph, created by workflow_set_experiments__evaluate_solution_component_labels() and evaluate_experiment_for_solution_component_labels()
    """
    plt.figure(figsize=(12, 8))

    # Calculate node positions
    pos = nx.spring_layout(G, seed=42, weight='weight')

    # Edge weights
    weights = nx.get_edge_attributes(G, 'weight')

    # Draw nodes
    nx.draw_networkx_nodes(
        G, pos,
        node_size=800,
        node_color='lightblue',
        edgecolors='black'
    )

    # Draw node labels
    nx.draw_networkx_labels(
        G, pos,
        font_size=12
    )

    # Draw edges with thickness proportional to weight
    nx.draw_networkx_edges(
        G, pos,
        width=[w * 1.5 for w in weights.values()],
        edge_color='gray',
        alpha=0.7
    )

    # Draw edge weight labels
    nx.draw_networkx_edge_labels(
        G, pos,
        edge_labels=weights,
        font_size=10,
        font_color='red'
    )

    plt.axis('off')
    plt.tight_layout()
    plt.show()

#========================================================
def tail_of_N(path, N):
    """
        fn extracts N terms long tail of a path
        tail_of_N("a/b/c/d/e/f/g/h/i", 3) ==> "g/h/i"
    """
    def temp_tail_helper(apath, atail, N):
        if N <=0:
            return atail
        else:
            x = os.path.split(apath)
            new_tail = x[1] if atail == "" else os.path.join(x[1], atail) 
            return temp_tail_helper(x[0], new_tail, N-1)
    return temp_tail_helper(path, "", N)

#>tail_of_N("a/b/c/d/e/f/g/h/i", 2)
 
def workflow_set_experiments__evaluate_solution_component_labels(sttgs):
    """
        analysis of component labels before data extraction
    """
	graph =  nx.Graph()
	labels_available = dict()
    lst_exp_labels = [x['experiment'] for x in sttgs['experiments']]
    lst_exp_path = [os.path.join(x['path'], "data.json") for x in sttgs['experiments']]

	for exp_lbl,exp_path in zip(lst_exp_labels, lst_exp_path):
		evaluate_experiment_for_solution_component_labels(
								labels_available,
								exp_lbl,
								exp_path,
								graph)
    return dict(graph = graph, labels = labels_available)

def find_objects(data, key):
    """
        fn finds all objects with a key `key` in a given dictionary
    """
    results = []

    if isinstance(data, dict):
        if key in data:
            results.append(data)

        for v in data.values():
            results.extend(find_objects(v, key))

    elif isinstance(data, list):
        for item in data:
            results.extend(find_objects(item, key))

    return results


def add_solution_component_labels_to_set(a_set, labels):
    return a_set.update(labels)
    
def add_solution_component_labels_to_graph(graph, labels):
    s = set(labels)
    graph.add_nodes_from(s)

    # Generate all pairs within each set
    for u, v in combinations(s, 2):
        if graph.has_edge(u, v):
            graph[u][v]['weight'] += 1
        else:
            graph.add_edge(u, v, weight=1)

    return graph 



def evaluate_experiment_for_solution_component_labels(adict, exp_lbl, exp_path, graph):

    with open(exp_path, "r") as f:
        raw_data = json.load(f)

    solution_objs = find_objects(raw_data, "solution_inner")
	
	set_inner = set()
	set_outer = set()
	
	for obj in solution_objs:
		lbls_inner = extract_solution_component_labels(obj, "solution_inner")
		add_solution_component_labels_to_graph(graph, lbls_inner)
		add_solution_component_labels_to_set(set_inner, lbls_inner)
	
		lbls_outer = extract_solution_component_labels(obj, "solution_outer")
		add_solution_component_labels_to_graph(graph, lbls_outer)
		add_solution_component_labels_to_set(set_outer, lbls_outer)

	adict[exp_lbl] = dict(
				solution_inner = set_inner,
				solution_outer = set_outer,
				path = exp_path
				)
	
# helper functions for data extraction

measurement_folder = lambda x: x['measurement_folder']
solution_inner = lambda x: x['solution_inner']
solution_outer = lambda x: x['solution_outer']
components = lambda x: x['components']

	
def extract_solution_component_labels(obj, name_to_extract):
    if name_to_extract == "solution_inner":
        return [x for x in components(solution_inner(obj))]
    else: #"solution_outer"
        return [x for x in components(solution_outer(obj))]


#extract_solution_component_labels(obj[0], "solution_inner")
#extract_solution_component_labels(obj[0], "solution_outer")

def fancy_extract_conditions_real(sttgs):
    """
        utility fn to analyze component labels and extract data to component csv file
    """
    output = workflow_set_experiments__evaluate_solution_component_labels(sttgs)

    cmp = None
    counter = 0
    while cmp is None:
        if counter == 0:
            cmp = split_in_two_sets(output['graph'])
        elif counter == 1:
            cmp = split_in_two_sets__v2(output['labels'])
        else:
            cmp = counter
        counter += 1

    output2 = fancy_extract_conditions(sttgs, cmp[0], cmp[1], output['labels'])

    df = pd.DataFrame(output2)
    print(df)
    csv_data_path = analysis_path(sttgs, 'csv_composition')
    #csv_data_path = "//huckdfs-srv.science.ru.nl/huckdfs/RobotLab/Storage-Miscellaneous/aigars/temp/HLD_scan/TergitolS_15-S-5n15_C7C16_NaCl_v2/analysis_v2/components.csv"
    df.to_csv(csv_data_path)
    return df

def fancy_classify(sttgs, experiments = [""]):
    """

    """
    csv_path = analysis_path(sttgs, 'csv_images')
    data = pd.read_csv(csv_path)
    experiments_use = list(set(data['experiment'].tolist())) if experiments is None or len(experiments) == 0 or experiments[0] == "" else experiments
    print(experiments_use)
    k = input("...enter...")

    count = 0
    to_process = []
    for exp in experiments_use:
        to_use = data[data['experiment'] == exp]
        folders = set(list(map(lambda x: os.path.split(x)[0], to_use['path'].tolist())))

        for x in folders:
            print(x)
            count += 1
            to_process.append(x)
            
    print(count)

    
    script_path = "\\\\huckdfs-srv.science.ru.nl\\huckdfs\\RobotLab\\WOOW\\WOOW_HLD\\yolo-drip-main\\model_26-10-08\\predict.py"
    conda_path = "C:\\Users\\agaiosa\\miniconda3\\Scripts\\conda"
    output_main_path = analysis_path(sttgs, 'csv_predictions')

    output_lst = []

    to_process_use = to_process #[0:2]
    for p in to_process_use:
        print("classifying ....")
        print(p)
        output = os.path.join(p,"predictions.json")
        cmd = f'{conda_path} run -n hld_ift0 python {script_path} --input {p} --output {output}'
        subprocess.run(cmd)
        output_lst.extend(convert_prediction_file(output))            
        
    print("will save summary file ...")
    print(output_main_path)
    df = pd.DataFrame(output_lst)
    df.to_csv(output_main_path)

        
def convert_prediction_file(apath): -> [dict]
    """
    fn converts standard output of classification model `yolo-drip-main\model_26-10-08` into csv
    apath: path to predictions (in json format)

    """
    with open(apath, "r") as f:
        data = json.load(f)

    def process_record(obj):
        d = dict()
        d['image'] = obj['image']

        pred = obj['top_predictions']

        d['class1'] = pred[0]['class']
        d['confidence1'] = pred[0]['confidence']

        d['class2'] = pred[1]['class']
        d['confidence2'] = pred[1]['confidence']

        d['class3'] = pred[2]['class']
        d['confidence3'] = pred[2]['confidence']

        return d

    lst_out = []
    for obj in data:
        lst_out.append(process_record(obj))

    return lst_out

#C:\Users\agaiosa\miniconda3\Scripts\conda run -n hld_ift0 python <path_to_script> \\huckdfs-srv.science.ru.nl\huckdfs\RobotLab\Storage-Miscellaneous\aigars\temp\HLD_scan\TergitolS_15-S-5n15_C7C16_NaCl_3i1D_v1\exp_2026-10-15_cSurf-10_5n15_inC7C16_3i1D2_run\data.json

# >>C:\Users\agaiosa\delme\hld_analysis\processing_logs\TergitolS_15-S-5n15_C7C16_NaCl_3i1D_v1_processing_log_2026-10-16.log C:\Users\agaiosa\miniconda3\Scripts\conda run -n hld_ift1 python C:\Users\agaiosa\code\hld_ift_analysis_helpers\src\hld_ift_analysis_helpers\utils\visualize\find_roi_x_needle.py \\huckdfs-srv.science.ru.nl\huckdfs\RobotLab\Storage-Miscellaneous\aigars\temp\HLD_scan\TergitolS_15-S-5n15_C7C16_NaCl_3i1D_v1\exp_2026-10-15_cSurf-10_5n15_inC7C16_3i1D2_run\data.json


from pathlib import Path

def list_experiments(common_path):
    """
    List experiment directories containing 'exp_' in their names.
    """
    common_path = Path(common_path)

    experiments = [
        p.name
        for p in common_path.iterdir()
        if p.is_dir() and "exp_" in str(p)
    ]

    return sorted(experiments)


def add_experiments_to_settings(sttgs):
    """
    Add available experiments to a JSON settings file.
    """
    experiments_raw = list_experiments(sttgs["common_source"])

    experiments = [
        {
            "experiment": exp_nm,
            "path": os.path.join(sttgs["common_source"], exp_nm),
            "scans_to_exclude": []
        }
        for exp_nm in experiments_raw
    ]

    sttgs["experiments"] = experiments

    return sttgs

def save_settings(sttgs, path_to_use):
    print(f'saving settings at:\n   {path_to_use}')
    with open(path_to_use, "w") as f:
        json.dump(sttgs, f, indent=2)

def load_settings(path_to_use, save_bak_file = True):
    print(f'loading settings from:\n   {path_to_use}')
    with open(sttgs_path, "r") as f:
        sttgs = json.load(f)
    if save_bak_file:
        print("backup file:")
        save_settings(sttgs, path_to_use + ".bak")
    return sttgs

def settings_pretty(sttgs):
    print(json.dumps(sttgs, indent = 2))

def add_OIW_translation(sttgs, exp_nm_trg, exp_nms_src = None):
    if exp_nms_src is None or len(exp_nms_src) != 3:
        exp_nms_src = [f'{exp_nm_trg}{x + 1}' for x in range(3)]

    if sttgs['translation'] is None:
        sttgs['translation'] = dict()
        sttgs['translation']['measurement'] = {
                                                  "scan_001": "conc_0.00000",
                                                  "scan_002": "conc_0.12500",
                                                  "scan_003": "conc_0.25000",
                                                  "scan_004": "conc_0.37500",
                                                  "scan_005": "conc_0.50000",
                                                  "scan_006": "conc_0.62500",
                                                  "scan_007": "conc_0.75000",
                                                  "scan_008": "conc_0.87500",
                                                  "scan_009": "conc_1.00000"
                                                }
    sttgs['translation'][exp_nms_src[0]] = {
                                           "scan": {
                                             "conc_0.00000": "scan_001",
                                             "conc_1.00000": "scan_002"
                                           },
                                           "experiment": exp_nm
                                         }

    sttgs['translation'][exp_nms_src[1]] = {
                                           "scan": {
                                             "conc_0.00000": "scan_003",
                                             "conc_1.00000": "scan_004"
                                           },
                                           "experiment": exp_nm
                                         }

    sttgs['translation'][exp_nms_src[2]] = {
                                           "scan": {
                                             "conc_0.00000": "scan_005",
                                             "conc_1.00000": "scan_006"
                                           },
                                           "experiment": exp_nm
                                         }
 
def list_experiments_raw(sttgs):
    return [x['experiment'] for x in sttgs['experiments']]

def init_analysis(template_path, new_location_path, common_source):
    sttgs = load_settings(template_path)
    sttgs['common_source'] = common_source

    
    add_experiments_to_settings(sttgs)
    sttgs['translation'] = None
    save_settings(sttgs, new_location_path)

from tkinter import Tk, filedialog

def init_analysis_pretty():

    root = Tk()
    root.withdraw()  # Hide main Tkinter window
    
    source_filename = filedialog.askopenfilename(
        title="Select an analysis settings file",
        filetypes=[
            ("json files", "*.json")
        ]
    )
    
    if source_filename:
        target_filename = filedialog.asksaveasfilename(
            title="Select a new analysis settings file",
            defaultextension=".json",
            initialfile="analysis_settings.json",
            filetypes=[
                ("json files", "*.json")
            ]
        )

    if source_filename and target_filename:
        folder = filedialog.askdirectory(
            title="Select common source folder",
            initialdir="."
        )
    root.destroy()
    
    if source_filename and target_filename and folder:
        init_analysis(source_filename, target_filename, folder)
        print("new analysis created:")
        print(target_filename)
    else:
        print("aborted by user...")


#### tests ===========================================================================================
#### examples of workflow ===========================================================================================
sttgs_path = "//huckdfs-srv.science.ru.nl/huckdfs/RobotLab/Storage-Miscellaneous/aigars/temp/HLD_scan/TergitolS_15-S-5n15_C7C16_NaCl_v2/analysis_v2/analysis_settings.json"


sttgs = load_settings(sttgs_path)
save_settings(sttgs, sttgs_path)

add_experiments_to_settings(sttgs)

list_experiments_raw(sttgs)
add_OIW_translation(sttgs, "exp_2026-11-25_10-7-3_tergitols_15-S-5n15_run")
add_OIW_translation(sttgs, "exp_2026-12-09_10-7-3_tergitols_15-S-5n15_run")

fancy_collect_images(sttgs)
fancy_make_exp_montages(sttgs, experiments = [""])
fancy_extract_conditions_real(sttgs)
fancy_classify(sttgs)

#....| with open(sttgs_path, "r") as f:
#....|     sttgs = json.load(f)
#....| 
#....| print(json.dumps(sttgs['experiments'], indent = 2))
#....| 
#....\ output = workflow_set_experiments__evaluate_solution_component_labels(sttgs)
#....\ 
#....\ cmp = split_in_two_sets(output['graph'])
#....\ cmp2 = split_in_two_sets__v2(output['labels'])
#....\ 
#....\ output2 = fancy_extract_conditions(sttgs, cmp[0], cmp[1], output['labels'])
#....\ 
#....\ df = pd.DataFrame(output2)
#....\ print(df)
#....\ csv_data_path = "//huckdfs-srv.science.ru.nl/huckdfs/RobotLab/Storage-Miscellaneous/aigars/temp/HLD_scan/TergitolS_15-S-5n15_C7C16_NaCl_v2/analysis_v2/components.csv"
#....\ df.to_csv(csv_data_path)

#....| obj_data_path = "//huckdfs-srv.science.ru.nl/huckdfs/RobotLab/Storage-Miscellaneous/aigars/temp/HLD_scan/TergitolS_15-S-5n15_C7C16_NaCl_v2/analysis_v2/temp2"
#....| with open(obj_data_path, "r") as f:
#....|     obj_temp_xyxd = json.load(f)
#....| 
