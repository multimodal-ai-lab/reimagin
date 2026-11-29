import json
import os
import time
import argparse, shutil

from agent import SketchpadUserAgent
from multimodal_conversable_agent import MultimodalConversableAgent
from prompt import ReACTPrompt, MathPrompt, GeoPrompt, python_codes_for_images_reading, MULTIMODAL_ASSISTANT_MESSAGE, MULTIMODAL_ASSISTANT_MESSAGE_NO_CODE 
from parse import Parser
from execution import CodeExecutor
from utils import custom_encoder
from config import MAX_REPLY, llm_config, MODEL_NAME, IMAGE_MODEL


def checks_terminate_message(msg):
    if isinstance(msg, str):
        return msg.find("TERMINATE") > -1
    elif isinstance(msg, dict) and 'content' in msg:
        return msg['content'].find("TERMINATE") > -1
    else:
        print(type(msg), msg)
        raise NotImplementedError


def run_agent(task_input, output_dir, task_type="vision", task_name=None, previous_run_dir=None, prompt_type="visual-sketchpad", prompt_override=None, run_idx=None, halt_on_api_failure=True):
    """Run the Visual Sketchpad agent on one task instance.

    Args:
        task_input (str): a path to the task input directory
        output_dir (str): a path to the directory where the output will be saved
        task_type (str): Task type. Should be vision, math, or geo. Defaults to "vision".
        task_name (str, optional): Only needed for math tasks. Defaults to None.
        previous_run_dir (str, optional): Directory from a previous run containing generated images to reuse. Defaults to None.
        run_idx (int, optional): Run index for organizing outputs. Defaults to None.
        halt_on_api_failure (bool): If True (default), halt the task when an API tool fails.
            Set to False to allow the agent to continue after API failures.
    """

    # task type should be one of "vision", "math", "geo"
    assert task_type in ["vision", "math", "geo"]
    
    # create a directory for the task
    task_input = task_input.rstrip('/')
    task_directory = os.path.join(output_dir, os.path.basename(task_input))
    task_instance_name = os.path.basename(task_input)
    
    # copy the task input to the output directory
    os.makedirs(output_dir, exist_ok=True)
    shutil.copytree(task_input, task_directory, dirs_exist_ok=True)
    
    # Determine the previous run directory for this task instance if provided
    # previous_run_dir is expected to be at the task level (e.g., ".../blink_multiview")
    # We just need to append the task instance name to it
    previous_run_task_instance_dir = None
    if previous_run_dir:
        previous_run_task_instance_dir = os.path.join(previous_run_dir, task_instance_name)
    
    if task_type == "vision":
        # Vision tools (segmentation, detection, depth) are lazily loaded when first used
        # in tools.py, so no need to import clients here
        
        task_metadata = json.load(open(os.path.join(task_input, "request.json")))
        query = task_metadata['query']
        images = task_metadata['images']
    
        prompt_generator = ReACTPrompt(prompt_type=prompt_type, prompt_override=prompt_override)
        parser = Parser()
        executor = CodeExecutor(working_dir=task_directory, use_vision_tools=True, previous_run_dir=previous_run_task_instance_dir, image_model=IMAGE_MODEL)
        
        # read all images, save them in image_1, image_2, ... as PIL images
        image_reading_codes = python_codes_for_images_reading(images)
        image_loading_result = executor.execute(image_reading_codes)
        if image_loading_result[0] != 0:
            raise Exception(f"Error loading images: {image_loading_result[1]}")
        
    elif task_type == "math":
        query = json.load(open(os.path.join(task_input, "example.json")))
        images = []
        prompt_generator = MathPrompt(task_name)
        parser = Parser()
        executor = CodeExecutor(working_dir=task_directory, previous_run_dir=previous_run_task_instance_dir)
        
    elif task_type == "geo":
        query = json.load(open(os.path.join(task_input, "ex.json")))
        images = []
        prompt_generator = GeoPrompt()
        parser = Parser()
        executor = CodeExecutor(working_dir=task_directory, previous_run_dir=previous_run_task_instance_dir)
    
    user = SketchpadUserAgent(
        name="multimodal_user_agent",
        human_input_mode='NEVER',
        max_consecutive_auto_reply=MAX_REPLY,
        is_termination_msg=checks_terminate_message,
        prompt_generator = prompt_generator,
        parser = parser,
        executor = executor,
        halt_on_api_failure = halt_on_api_failure,
    )
    
    # running the planning experiment
    all_messages = {}
    
    # Select system message based on prompt_type
    system_message = MULTIMODAL_ASSISTANT_MESSAGE_NO_CODE if prompt_type == "answer-directly" else MULTIMODAL_ASSISTANT_MESSAGE
    
    planner = MultimodalConversableAgent(
        name="planner",
        human_input_mode='NEVER',
        max_consecutive_auto_reply=MAX_REPLY,
        is_termination_msg = lambda x: False,
        system_message=system_message,
        llm_config=llm_config
    )
    
    # run the agent
    t_start = time.time()
    try:
        user.initiate_chat(
            planner,
            n_image=len(images),
            task_id = "testing_case",
            message = query,
            log_prompt_only = False,
        )
        all_messages = planner.chat_messages[user]

    except Exception as e:
        print(e)
        all_messages = {'error': e.message if hasattr(e, 'message') else f"{e}"}
    t_end = time.time()
        
    
    # save the results
    with open(os.path.join(task_directory, "output.json"), "w") as f:
        json.dump(all_messages, f, indent=4, default=custom_encoder)

    usage_summary = {
        'total': planner.client.total_usage_summary,
        'actual': planner.client.actual_usage_summary,
        'model_name': MODEL_NAME,
        'image_model': IMAGE_MODEL,
        'start_time': time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_start)),
        'end_time': time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(t_end)),
        'elapsed_seconds': round(t_end - t_start, 3),
    }
    with open(os.path.join(task_directory, "usage_summary.json"), "w") as f:
        json.dump(usage_summary, f, indent=4)
        
    # turn off server
    user.executor.cleanup()
        
    user.reset()
    planner.reset()
    
    