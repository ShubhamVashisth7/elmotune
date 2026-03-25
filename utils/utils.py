import os
import json
import getpass
import csv
from datetime import datetime
from collections import defaultdict
from deepdiff import DeepDiff
from utils.constants import OUTPUT_PATH, DEVICE, DB_PATH

# LOG UTILS
def log_update(update_string):
    '''
    Update the log file with the given string

    Parameters:
    - update_string (str): The string to be updated in the log file

    Returns:
    - None
    '''
    current_datetime = datetime.now()
    date_time_string = current_datetime.strftime("%Y-%m-%d %H:%M:%S")
    update_string = f"[{date_time_string}] {update_string}"
    
    with open("log.txt" if OUTPUT_PATH is None else 
              f"{OUTPUT_PATH}/log.txt", "a+") as f:
        f.write(update_string + "\n")

# LOG GPT REQUEST AND RESPONSE
def log_gpt_response(prompt, response):
    output_path=f"{OUTPUT_PATH}/gpt_response"

    os.makedirs(output_path, exist_ok=True)
    
    file_index = 1
    while os.path.exists(f"{output_path}/response_{file_index}.txt"):
        file_index += 1
    
    file_path = f"{output_path}/response_{file_index}.txt"
    
    with open(file_path, "w") as f:
        f.write("Prompt:\n")
        f.write(json.dumps(prompt, indent=4) + "\n\n")
        f.write("Response:\n")
        f.write(response + "\n")
    
    # Print prompt to console
    print("\n" + "="*80)
    print("[GPT] PROMPT SENT TO LLM:")
    print("="*80)
    if isinstance(prompt, list):
        for i, msg in enumerate(prompt):
            if isinstance(msg, dict):
                print(f"\n[{i}] Role: {msg.get('role', 'N/A')}")
                print(f"    Content: {msg.get('content', 'N/A')[:200]}..." if len(str(msg.get('content', ''))) > 200 else f"    Content: {msg.get('content', 'N/A')}")
            else:
                print(f"\n[{i}] {str(msg)[:200]}..." if len(str(msg)) > 200 else f"[{i}] {str(msg)}")
    else:
        print(json.dumps(prompt, indent=2)[:1000])
    
    # Print raw response to console
    print("\n" + "="*80)
    print("[GPT] RAW RESPONSE FROM LLM:")
    print("="*80)
    print(response)
    print("="*80 + "\n")


# RECOMMENDATION TABLE PRINTER
def print_recommendations_table(changed_value_dict, iteration_num=None):
    '''
    Print LSM configuration recommendations as a formatted table
    
    Parameters:
    - changed_value_dict (dict): Dictionary containing recommended parameter changes
    - iteration_num (int, optional): Iteration number for context
    
    Returns:
    - None
    '''
    if not changed_value_dict:
        print("[REC] No recommendations generated")
        return
    
    # Create header
    header = "="*80
    if iteration_num is not None:
        title = f"LSM Configuration Recommendations - Iteration {iteration_num}"
    else:
        title = "LSM Configuration Recommendations"
    
    print("\n" + header)
    print(f"[REC] {title}")
    print(header)
    
    # Create column headers
    col_width = 40
    print(f"{'Parameter':<{col_width}} | {'Recommended Value':<{col_width-2}}")
    print("-" * 80)
    
    # Print each recommendation
    for param, value in sorted(changed_value_dict.items()):
        print(f"{param:<{col_width}} | {str(value):<{col_width-2}}")
    
    print(header + "\n")
    
    # Also log to file
    log_update(f"[REC] Generated {len(changed_value_dict)} recommendations")



# CSV LOGGING FOR PERFORMANCE TRACKING  
def log_run_to_csv(output_folder, iteration=None, fine_tune_iter=None, throughput=None, 
                   avg_cpu=None, avg_memory=None, config_dict=None, reasoning=""):
    '''
    Log benchmark run results to CSV for performance tracking and analysis
    
    Parameters:
    - output_folder (str): Output directory path
    - iteration (int): Main iteration number
    - fine_tune_iter (int): Fine-tuning iteration number (None if not fine-tuning)
    - throughput (float): Throughput in ops/sec
    - avg_cpu (float): Average CPU usage percentage
    - avg_memory (float): Average memory usage percentage
    - config_dict (dict): Dictionary of configuration parameters
    - reasoning (str): Reasoning for this configuration
    
    Returns:
    - None
    '''
    csv_path = f"{output_folder}/performance_log.csv"
    
    # Create config string from dict
    if isinstance(config_dict, dict):
        # Convert options dict to command-line format: --key=value --key=value
        config_str = " ".join([f"--{k}={v}" for k, v in sorted(config_dict.items())])
    elif isinstance(config_dict, str):
        config_str = config_dict
    else:
        config_str = ""
    
    # Prepare run ID
    if fine_tune_iter is not None:
        run_id = f"iter_{iteration}_finetune_{fine_tune_iter}"
    elif iteration is not None:
        run_id = f"iter_{iteration}"
    else:
        run_id = "baseline"
    
    # Create or append to CSV
    file_exists = os.path.exists(csv_path)
    
    try:
        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            
            # Write header if file doesn't exist
            if not file_exists:
                writer.writerow([
                    'timestamp',
                    'run_id',
                    'iteration',
                    'fine_tune_iter',
                    'throughput_ops_per_sec',
                    'avg_cpu_percent',
                    'avg_memory_percent',
                    'config_string',
                    'reasoning'
                ])
            
            # Write data row
            writer.writerow([
                datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                run_id,
                iteration if iteration is not None else "",
                fine_tune_iter if fine_tune_iter is not None else "",
                throughput if throughput is not None else "",
                avg_cpu if avg_cpu is not None else "",
                avg_memory if avg_memory is not None else "",
                config_str,
                reasoning[:100] if reasoning else ""  # Truncate reasoning to 100 chars
            ])
        
        log_update(f"[LOG] Recorded run to CSV: {run_id} - throughput={throughput} ops/sec")
        
    except Exception as e:
        log_update(f"[LOG] Error writing to CSV: {e}")
        print(f"[LOG] Error writing to CSV: {e}")



def store_db_bench_output(output_folder_name, output_file_name,
                          benchmark_results, options_file, reasoning, changed_value_dict):
    '''
    Store the output of db_bench in a file

    Parameters:
    - output_folder_name (str): Name of the folder to store the output file
    - output_file_name (str): Name of the output file
    - benchmark_results (dict): Dictionary containing the benchmark results
    - options_file (str): The options file used to generate the benchmark results
    - reasoning (str): The reasoning behind the options file

    Returns:
    - None
    '''
    with open(f"{output_folder_name}/{output_file_name}", "a+") as f:
        # Write benchmark results
        f.write("# " + json.dumps(benchmark_results) + "\n\n")
        
        # Write the options_file it self
        f.write(options_file + "\n")

        # Write the reasoning
        for line in reasoning.splitlines():
            f.write(f"# {line}\n")
        
        # Write the changed value
        if changed_value_dict is not None:
            f.write("\n# The changed values were:\n\n")
            for key, value in changed_value_dict.items():
                f.write(f"# {key}={value}\n")

def store_best_option_file(options_files, output_folder_dir):
    '''
    Save the best option file

    Parameters:
    - options_files (list): List of options files
    - output_folder_dir (str): The output directory
    '''
    best_result = max(options_files, key=lambda x: x[1]["ops_per_sec"])
    best_options = best_result[0]
    best_reasoning = best_result[2]
    with open(f"{output_folder_dir}/best_options.ini", "w") as f:
        f.write(best_options)
        for line in best_reasoning.splitlines():
            f.write("# " + line + "\n")

def store_diff_options_list(options_list, output_folder_dir):
    # Calculate differences between options_list
    differences = calculate_differences(options_list)
    changed_fields_frequency = defaultdict(lambda: 0)

    with open(f"{output_folder_dir}/diffOptions.txt", 'w') as f:
        for i, diff in enumerate(differences, start=1):
            f.write(f"[MFN] Differences between iteration {i} and iteration {i + 1}: \n")
            f.write(json.dumps(diff, indent=4))
            f.write("\n")
            f.write("=" * 50)
            f.write("\n\n")

            if "values_changed" in diff:
                for key in diff["values_changed"]:
                    changed_fields_frequency[key] += 1

        f.write("\n\n[MFN] Changed Fields Frequency:\n")
        f.write(json.dumps(changed_fields_frequency, indent=4))

# PATH UTILS
def path_of_db():
    '''
    Choose the database path

    Parameters:
    - None

    Returns:
    - db_path (str): The path of the database
    '''
    user_name = getpass.getuser()
    db_path_name = DB_PATH + user_name[0].lower()
    db_path = os.getenv("DB_PATH", db_path_name)
    # log_update(f"[UTL] Using database path: {db_path}")
    print(f"[UTL] Using database path: {db_path}")

    # Create folder
    directory = os.path.dirname(db_path)
    if not os.path.exists(directory):
        os.makedirs(directory)

    return db_path

def path_of_output_folder():
    '''
    Set the output folder directory

    Parameters:
    - None

    Returns:
    - output_folder_dir (str): The output folder directory
    '''
    current_datetime = datetime.now()
    date_time_string = current_datetime.strftime("%Y-%m-%d_%H-%M-%S")
    if OUTPUT_PATH is None:
        output_folder_dir = f"output/output_{DEVICE}/output_{date_time_string}"
    else:
        output_folder_dir = OUTPUT_PATH

    os.makedirs(output_folder_dir, exist_ok=True)
    log_update(f"[UTL] Using output folder: {output_folder_dir}")
    print(f"[UTL] Using output folder: {output_folder_dir}")

    return output_folder_dir

# OTHER UTILS
def calculate_differences(iterations):
    '''
    Function to calculate the differences between the iterations

    Parameters:
    - iterations (list): A list of the iterations

    Returns:
    - differences (list): A list of the differences between the iterations
    '''
    differences = []
    for i in range(1, len(iterations)):
        diff = DeepDiff(iterations[i-1], iterations[i])
        differences.append(diff)
    return differences
