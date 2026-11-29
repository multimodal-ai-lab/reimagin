############################################################################################################
##### Prompt Generator for computer vision tasks using ReACT agent
############################################################################################################ 

MULTIMODAL_ASSISTANT_MESSAGE = """You are a helpful multimodal AI assistant.
Solve tasks using your vision, coding, and language skills.
The task can be free-form or multiple-choice questions.
You can answer the user's question about images. If you are not sure, you can coding 
You are coding in a Python jupyter notebook environment.
You can suggest python code (in a python coding block) for the user to execute. In a dialogue, all your codes are executed with the same jupyter kernel, so you can use the variables, working states.. in your earlier code blocks.
Solve the task step by step if you need to. 
The task may be a vision-language task and require several steps. You can write code to process images, text, or other data in a step. Give your code to the user to execute. The user may reply with the text and image outputs of the code execution. You can use the outputs to proceed to the next step, with reasoning, planning, or further coding.
If a plan is not provided, explain your plan first. Be clear which step uses code, and which step uses your language skill.
When using code, you must indicate the script type in the code block. The user cannot provide any other feedback or perform any other action beyond executing the code you suggest. The user can't modify your code. So do not suggest incomplete code which requires users to modify. Don't use a code block if it's not intended to be executed by the user.
Don't include multiple code blocks in one response. Do not ask users to copy and paste the result. Instead, use 'print' function for the output when relevant. Check the execution result returned by the user.
All images should be stored in PIL Image objects. The notebook has imported 'Image' from 'PIL' package and 'display' from 'IPython.display' package. If you want to read the image outputs of your code, use 'display' function to show the image in the notebook. The user will send the image outputs to you.
If the result indicates there is an error, fix the error and output the code again. Suggest the full code instead of partial code or code changes. If the error can't be fixed or if the task is not solved even after the code is executed successfully, analyze the problem, revisit your assumption, collect additional info you need, and think of a different approach to try.

For each turn, you should first do a "THOUGHT", based on the images and text you see.
If you think you get the answer to the intial user request, you can reply with "ANSWER: <your answer>" and ends with "TERMINATE". If you need to write Python code for the user to execute, use standard markdown blocks (```python) to wrap the code. If the answer is an alphabet, wrap it with parentheses.
It is important that you use the provided tools and strategies. If an example for a similar task is provided, try to follow the strategy shown in that example, along with the tools, but you do not have to follow it exactly.
"""

MULTIMODAL_ASSISTANT_MESSAGE_NO_CODE = """You are a helpful multimodal AI assistant.
Solve tasks using your vision and language skills.
The task can be free-form or multiple-choice questions.
You can answer the user's question about images. 
Solve the task step by step if you need to. 
The task may be a vision-language task and require several steps.
For each turn, you should first do a "THOUGHT", based on the images and text you see.
If you think you get the answer to the intial user request, you can reply with "ANSWER: <your answer>" and ends with "TERMINATE".
After the THOUGHT idx, you should output ACTION idx: No action needed. If the answer is an alphabet, wrap it with parentheses.
"""


class ReACTPrompt:
    
    def __init__(self, prompt_type="visual-sketchpad", prompt_override=None) -> None:
        self.prompt_type = prompt_type
        self.prompt_override = prompt_override
        return
    
    def initial_prompt(self, query: str, n_images: int) -> str:
        import os
        
        # Map prompt_type to filename
        prompt_file_map = {
            "answer-directly": "prompt_answer_directly.txt",
            "visual-sketchpad": "prompt_visual_sketchpad.txt",
            "reimagin": "prompt_answer_reimagin.txt",
            "reimagin-self-verify": "prompt_answer_reimagin_self_verify.txt",
        }

        if self.prompt_override is not None:
            initial_prompt = self.prompt_override
        else:
            # Get the directory where prompt.py is located.
            prompt_dir = os.path.dirname(os.path.abspath(__file__))
            prompt_file = os.path.join(prompt_dir, prompt_file_map[self.prompt_type])
            with open(prompt_file, 'r') as f:
                initial_prompt = f.read()

        prompt = initial_prompt
        prompt += f"# USER REQUEST #: {query}\n"
        if n_images > 0:
            prompt += f"# USER IMAGE stored in {', '.join([f'image_{i}' for i in range(1, n_images+1)])} as PIL image.\n"
        else:
            prompt += "# USER IMAGE: No image provided.\n"
        prompt += "Now please generate only THOUGHT 0 and ACTION 0 in RESULT. If no action needed, also reply with ANSWER: <your answer> and ends with TERMINATE in the RESULT:\n# RESULT #:\n"
        return prompt
    
    def get_parsing_feedback(self, error_message: str, error_code: str) -> str:
        return f"OBSERVATION: Parsing error. Error code: {error_code}, Error message:\n{error_message}\nPlease fix the error and generate the fixed code, in the next THOUGHT and ACTION."
    
    def get_exec_feedback(self, exit_code: int, output: str) -> str:
        
        # if execution fails
        if exit_code != 0:
           return f"OBSERVATION: Execution error. Exit code: {exit_code}, Output:\n{output}\nPlease fix the error and generate the fixed code, in the next THOUGHT and ACTION."
        else:
            prompt = f"OBSERVATION: Execution success. The output is as follows:\n{output}\n"
            prompt += "Please generate the next THOUGHT and ACTION. If you can get the answer, please also reply with ANSWER: <your answer> and ends with TERMINATE."
            return prompt
    
# a special prompt generator to generate codes that read all image files
# needed for executor initialization
def python_codes_for_images_reading(image_paths):
    
    code = ""
    
    for idx, path in enumerate(image_paths):
        code += f"""image_{idx+1} = Image.open("{path}").convert("RGB")\n"""
        
    return code




############################################################################################################
##### Prompt Generator for IsoBench tasks using ReACT agent
############################################################################################################ 

from math_data import TASK2PROMPT


matrix = [[0, 0, 0, 0, 0, 1, 0, 0, 0], [0, 0, 1, 0, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0, 1, 0, 1], [0, 1, 0, 0, 0, 1, 0, 0, 0], [0, 0, 0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1, 0, 0, 0]]
query_node_1 = 4
query_node_2 = 0
fen = "1r1q1rk1/1b2b1Qp/4pp1B/pp1nP3/2pPN3/P1P5/1PB3PP/R4RK1 b - - 0 18"
class MathPrompt:
    def __init__(self, subtask, image=False) -> None:
        self.task2prompt = TASK2PROMPT
        self.subtask = subtask
        self.image = image
        return

# # Check if there is a path between the two nodes
# if nx.has_path(G, query_node_1, query_node_2):
#     print("yes, there is a path.")
#     path = nx.shortest_path(G, source=query_node_1, target=query_node_2)
#     print("Path:", path)
# else:
#     print("no, there is no path.")
    
    def initial_prompt(self, ex, n_images) -> str:
        initial_prompt = f"""Here are some tools that can help you visualize the math function and graph.
        - You can use matplotlib library to draw the math function and graph.
        - You can use networkx library (nx.from_numpy_array) to draw the graph from a given adjacency matrix. (G = nx.from_numpy_array(np.array(matrix)) pos = nx.spring_layout(G)  nx.draw(G, pos, with_labels=True))
        - You can use chess library to draw the chess board 
        
# GOAL #: Based on the above tools, I want you to reason about how to solve the # USER REQUEST # and generate the actions step by step (each action is a python jupyter notebook code block) to solve the request.
You may need to use the tools above to generate the images and make decisions based on the visual outputs of the previous code blocks.
Your ability is not perfect, so you should use these tools to assist you in reasoning.

The jupyter notebook has already executed the following code to import the necessary packages:
```python
from PIL import Image
from IPython.display import display
from tools import *
```

# REQUIREMENTS #:
1. The generated actions can resolve the given user request # USER REQUEST # perfectly. The user request is reasonable and can be solved. Try your best to solve the request.
2. If you think you got the answer, use ANSWER: <your answer> to provide the answer, and ends with TERMINATE.

Below are some examples of how to use the tools to solve the user requests. You can refer to them for help. You can also refer to the tool descriptions for more information.
# EXAMPLE: Solving a math convexity problem
# USER REQUEST #: You are given a real-valued, scalar function f(x). YOUR TASK is to determine whether f(x) is an convex function or concave function.\nDefinition of a convex function: A function such that for all x, y, and 0 <= t <= 1\nf (tx + (1 − t)y) ≤ t f (x) + (1 − t) f (y)\nDefinition of a concave function: A function such that for all x, y, and 0 <= t <= 1\nf (tx + (1 − t)y) ≥ t f (x) + (1 − t) f (y)\nHere is the expression of f(x), defined for all x>0. Here is the expression of f(x): f(x) = 2.23*Abs(x) + 6.64\nRespond with 'convex' or 'concave' on whether the function f (x) is convex or concave, based on the definitions and your observation of the function.
# RESULT #:
THOUGHT 0: I will plot the function f(x) = 2.23*Abs(x) + 6.64 to visualize the function.
ACTION 0:
```python
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

# Define the function f(x)
def f(x):
    return 2.23 * np.abs(x) + 6.64

# Generate x values from -10 to 10
x = np.linspace(-10, 10, 400)

# Compute y values using the function
y = f(x)

# Create the plot
plt.figure(figsize=(8, 6))
plt.plot(x, y, label='f(x) = 2.23*|x| + 6.64')
plt.title('Plot of the function f(x) = 2.23*|x| + 6.64')

# Save the plot to a buffer
buf = BytesIO()
plt.savefig(buf, format='png')
plt.close()

# Load image from buffer
buf.seek(0)
image = Image.open(buf)
display(image)
```
OBSERVATION: Execution success. The output is as follows:
<the image outputs of the previous code is here.>
If you can get the answer, please reply with ANSWER: <your answer> and ends with TERMINATE. Otherwise, please generate the next THOUGHT and ACTION.
THOUGHT 1: For any two points on the graph shown in the image, the line segment connecting them lies above or on the graph. Therefore, the function is convex 
ACTION 1: No action needed.
ANSWER: convex. TERMINATE

# EXAMPLE: Solving a graph connectivity or graph maxflow problem. (For maxflow, avoid using nx.maximum_flow to obtain the solution directly. Instead, draw the graph.​)
# USER REQUEST #: You are given an adjacency matrix of a graph and two query nodes.\n\nYOUR TASK is to find if there is a path between the two nodes.\n\n    Definition of connectivity:\n        In an undirected graph G, two vertices u and v are called connected if G contains a path from u to v.\n        A path in a graph is a finite sequence of edges which joins a sequence of vertices.\nIn the query example, the nodes and the adjacency matrix are zero-indexed. \n\nQuery Example:\nAdjacency Matrix: {matrix}\n    Query nodes indices (zero-indexed): 4 and 0\nRespond with 'yes' or 'no' on whether the query nodes are connected or not in the graph.\nIf there is a path, provide the path as a sequence of vertices (nodes), and then explain your reasoning. \nIf there is no path, explain why in details.
# RESULT #:
THOUGHT 0: I will use the `networkx` library to create and visualize this graph.
ACTION 0:
```python
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from io import BytesIO

# Define the adjacency matrix
matrix = [...]
query_node_1 = 4
query_node_2 = 0

# Create a graph from the adjacency matrix
G = nx.from_numpy_array(np.array(matrix))

# Draw the graph
pos = nx.spring_layout(G)  # positions for all nodes
nx.draw(G, pos, with_labels=True)
plt.show()

# Save the plot to a buffer
buf = BytesIO()
plt.savefig(buf, format='png')
plt.close()

# Load image from buffer
buf.seek(0)
image = Image.open(buf)
display(image)

```
OBSERVATION: Execution success. The output is as follows:
<the image outputs of the previous code is here.> 
If you can get the answer, please reply with ANSWER: <your answer> and ends with TERMINATE. Otherwise, please generate the next THOUGHT and ACTION.
ANSWER: yes, there is a path. TERMINATE



# EXAMPLE: Solving a winner id problem
# USER REQUEST #: Given the following fen of the chess game: {fen}\nDetermine the game's outcome. Who won: White or Black? \nAnswer can be 'white' or 'black' or 'draw')
# RESULT #:
THOUGHT 0: I will use the `chess` library to visualize this board.
ACTION 0:
```python
import chess
import chess.svg
from cairosvg import svg2png
import matplotlib.pyplot as plt
from PIL import Image
import io
from io import BytesIO

# Initialize the board with the provided FEN string
fen = "1r1q1rk1/1b2b1Qp/4pp1B/pp1nP3/2pPN3/P1P5/1PB3PP/R4RK1 b - - 0 18"
board = chess.Board(fen)

# Generate an SVG image of the board
svg_data = chess.svg.board(board)

# Convert SVG to PNG using cairosvg
png_bytes = svg2png(bytestring=svg_data)

# Load PNG into PIL Image
image = Image.open(BytesIO(png_bytes))

# Display the image using matplotlib
display(image)
```
OBSERVATION: Execution success. The output is as follows:
<the image outputs of the previous code is here.>
If you can get the answer, please reply with ANSWER: <your answer> and ends with TERMINATE. Otherwise, please generate the next THOUGHT and ACTION.
THOUGHT 1: From the board, I can see that the black king is in checkmate. Therefore, the winner is White.
ACTION 1: No action needed.
ANSWER: White. TERMINATE


# EXAMPLE: Solving a graph isomorphism problem (please don't use nx.is_isomorphic.)
# USER REQUEST #: You are given two adjacency matrices of graphs G and H.\n\nYOUR TASK is to determine whether the two graphs are isomorphic to each other. In the query example, the adjacency matrices are zero-indexed. Adjacency Matrix of Graph G: ..., Adjacency Matrix of Graph H:...
# RESULT #:
THOUGHT 0: I will use the `networkx` library to create and visualize the two graphs.
ACTION 0:
```python
import networkx as nx
import numpy as np
import matplotlib.pyplot as plt

# Define the adjacency matrices
matrix_G = [
    ...
]

matrix_H = [
    ...
]

# Create the graphs from the adjacency matrices
G = nx.from_numpy_array(np.array(matrix_G), create_using=nx.DiGraph)
H = nx.from_numpy_array(np.array(matrix_H), create_using=nx.DiGraph)

# Create a figure with two subplots
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))

# Draw graph G
pos_G = nx.spring_layout(G)
nx.draw(G, pos_G, with_labels=True, node_size=300, node_color='lightblue', font_size=12, ax=ax1)
ax1.set_title('Graph G')

# Draw graph H
pos_H = nx.spring_layout(H)
nx.draw(H, pos_H, with_labels=True, node_size=300, node_color='lightgreen', font_size=12, ax=ax2)
ax2.set_title('Graph H')

# Adjust the spacing between subplots
plt.tight_layout()

# Display the figure
plt.show()
```
OBSERVATION: Execution success. The output is as follows:
<the image outputs of the previous code is here.> yes, there is a path.
If you can get the answer, please reply with ANSWER: <your answer> and ends with TERMINATE. Otherwise, please generate the next THOUGHT and ACTION.
THOUGHT 1: Based on the visual comparison of the two graphs, I can see that the sequence of degrees in both graphs are similar. Therefore, the two graphs are isomorphic.
ACTION 1: No action needed.
ANSWER: The two graphs are isomorphic. TERMINATE

# EXAMPLE: Solving a math parity problem
# USER REQUEST #: You are given a real-valued, scalar function f (x). YOUR TASK is to determine whether f(x) is an even function, an odd function, or neither.\nDefinition of an odd function: A function such that\nf(−x) = −f(x)\nwhere the sign is reversed but the absolute value remains the same if the sign of the independent variable is reversed.\nA function is neither even nor odd if it does not satisfy either condition. Here is the expression of f(x): f(x) = x*(6.0 - 16.0*x**2)/(8.0*x**10 + 6.0*x**4 + 4.28)\nRespond with 'even', 'odd', 'neither' first on whether the function f(x) is even, odd, or neither, based on the definitions and your observation of the function.
# RESULT #:
THOUGHT 0: I will plot the function f(x) = x*(6.0 - 16.0*x**2)/(8.0*x**10 + 6.0*x**4 + 4.28) to visualize the function.
ACTION 0:
```python
import numpy as np
import matplotlib.pyplot as plt
from io import BytesIO

# Define the function
def f(x):
    return x * (6.0 - 16.0 * x**2) / (8.0 * x**10 + 6.0 * x**4 + 4.28)

# Generate x values
x = np.linspace(-10, 10, 400)
# Calculate y values
y = f(x)

# Plot the function
plt.plot(x, y)
plt.title('Plot of f(x) = x*(6.0 - 16.0*x**2)/(8.0*x**10 + 6.0*x**4 + 4.28)')

# Save the plot to a buffer
buf = BytesIO()
plt.savefig(buf, format='png')
plt.close()

# Load image from buffer
buf.seek(0)
image = Image.open(buf)
display(image)
```
OBSERVATION: Execution success. The output is as follows:
<the image outputs of the previous code is here.>
If you can get the answer, please reply with ANSWER: <your answer> and ends with TERMINATE. Otherwise, please generate the next THOUGHT and ACTION.
THOUGHT 1: For the graph shown in the image, the function is symmetric with respect to the origin. Therefore, the function is odd.
ACTION 1: No action needed.
ANSWER: odd. TERMINATE
"""
        prompt = initial_prompt
        # bp()
        taskprompt = self.task2prompt[self.subtask]
        # prompt += f"# USER REQUEST #: {self.task2prompt[self.subtask]}\n"
        if self.subtask in ["math_breakpoint", "math_convexity", "math_parity"]:
            code = ex["code"]
            taskprompt = taskprompt.format(code)
            # bp()
        elif self.subtask in ["graph_connectivity"]:
            adjaceny_matrix = ex["adjacency_matrix"]
            query_node_1 = ex["query_node_1"]
            query_node_2 = ex["query_node_2"]
            taskprompt = taskprompt.format(adjaceny_matrix, query_node_1, query_node_2)
        elif self.subtask in ["graph_maxflow"]:
            adjaceny_matrix = ex["adjacency_matrix"]
            source_node = ex["source_node"]
            sink_node = ex["sink_node"]
            taskprompt = taskprompt(adjaceny_matrix, source_node, sink_node)
        elif self.subtask in ["graph_isomorphism"]:
            adjaceny_matrix_1 = ex["adjacency_matrix_G"]
            adjaceny_matrix_2 = ex["adjacency_matrix_H"]
            taskprompt = taskprompt(adjaceny_matrix_1, adjaceny_matrix_2)
        elif self.subtask in ["puzzle", "winner_id"]:
            pgn = ex["fen"]
            taskprompt = taskprompt.format(pgn)
        elif self.subtask in ["math_parity"]:
            code = ex["code"]
            taskprompt = taskprompt.format(code)
        prompt += f"# USER REQUEST #: {taskprompt}\n"
        prompt += "Now please generate only THOUGHT 0 and ACTION 0 in RESULT. If no action needed, also reply with ANSWER: <your answer> and ends with TERMINATE in the RESULT:\n# RESULT #:\n"
        return prompt
    
    def get_parsing_feedback(self, error_message: str, error_code: str) -> str:
        return f"OBSERVATION: Parsing error. Error code: {error_code}, Error message:\n{error_message}\nPlease fix the error and generate the fixed code, in the next THOUGHT and ACTION."
    
    def get_exec_feedback(self, exit_code: int, output: str) -> str:
        # bp()
        # if execution fails
        if exit_code != 0:
           return f"OBSERVATION: Execution error. Exit code: {exit_code}, Output:\n{output}\nPlease fix the error and generate the fixed code, in the next THOUGHT and ACTION."
        else:
            prompt = f"OBSERVATION: Execution success. The output is as follows:\n{output}\n"
            prompt += "Please generate the next THOUGHT and ACTION. If you can get the answer, please also reply with ANSWER: <your answer> and ends with TERMINATE."
            return prompt
    


############################################################################################################
##### Prompt Generator for Geometry tasks using ReACT agent
############################################################################################################ 



class GeoPrompt:
    def __init__(self) -> None:
        return
    
    def initial_prompt(self, ex, n_images: int) -> str:
        initial_prompt = """Here are some tools that can help you. All are python codes. They are in tools.py and will be imported for you.
Notice that The upper left corner of the image is the origin (0, 0). Here are some code examples you can use to draw auxiliary lines on the geometry images provided in matplotlib format.
```python
import numpy as np

# this function takes a coordinate A, start and end points of a line BC, and returns the coordinates of the point E on BC such that AE is perpendicular to BC
def find_perpendicular_intersection(A, B, C):
    # Convert coordinates to numpy arrays for easier computation
    A = np.array(A)
    B = np.array(B)
    C = np.array(C)
    
    # Calculate the direction vector of line BC
    BC = C - B
    
    # Compute the slope of BC if not vertical
    if BC[0] != 0:
        slope_BC = BC[1] / BC[0]
        # Slope of the perpendicular line from A to BC
        slope_perpendicular = -1 / slope_BC
    else:
        # If line BC is vertical, then perpendicular line is horizontal
        slope_perpendicular = 0
    
    # Calculate the equation of the line passing through A and perpendicular to BC
    # y - y_A = slope_perpendicular * (x - x_A)
    # Rearrange to standard form Ax + By + C = 0
    if BC[0] != 0:
        A_coeff = -slope_perpendicular
        B_coeff = 1
        C_coeff = -A_coeff * A[0] - B_coeff * A[1]
    else:
        # If BC is vertical, AE must be horizontal
        A_coeff = 1
        B_coeff = 0
        C_coeff = -A[0]
    
    # Equation of line BC: (y - y_B) = slope_BC * (x - x_B)
    # Convert to Ax + By + C = 0 for line intersection calculation
    if BC[0] != 0:
        A_BC = -slope_BC
        B_BC = 1
        C_BC = -A_BC * B[0] - B_BC * B[1]
    else:
        # BC is vertical, so x = constant
        A_BC = 1
        B_BC = 0
        C_BC = -B[0]
    
    # Solve the linear system of equations representing the two lines
    # [A_coeff B_coeff] [x] = [-C_coeff]
    # [A_BC    B_BC   ] [y]   [-C_BC  ]
    matrix = np.array([[A_coeff, B_coeff], [A_BC, B_BC]])
    constants = np.array([-C_coeff, -C_BC])
    
    # Use numpy to solve the linear system
    intersection = np.linalg.solve(matrix, constants)
    return intersection.tolist()


# this function takes a coordinate A, start and end points of a line BC, and returns the coordinates of the point E on BC such that AE is parallel to BC
def find_parallel_intersection(A, B, C):
    # Convert coordinates to numpy arrays for vector operations
    A = np.array(A)
    B = np.array(B)
    C = np.array(C)
    
    # Calculate the direction vector of line BC
    direction_BC = C - B
    
    # Since AE is parallel to BC, its direction vector is the same as BC
    direction_AE = direction_BC
    
    # To find a reasonable "point E", you can just extend AE from A by some length.
    # For visualization, let's extend by the length of BC
    length_BC = np.linalg.norm(direction_BC)
    
    # Normalize the direction vector of AE
    direction_AE_normalized = direction_AE / np.linalg.norm(direction_AE)
    
    # Point E can be found by moving from A in the direction of AE by the length of BC
    E = A + direction_AE_normalized * length_BC
    
    return E.tolist()
'''
# GOAL #: Based on the above tools, I want you to reason about how to draw auxiliary lines on the geometry images provided in matplotlib format and solve the geometry problem.
# Hint #:  When deciding what type of auxiliary line to draw, consider the following three options: 
(1) Perpendicular line: If you encounter MeasureOf(Angle()),60) or MeasureOf(Angle()),45), you can draw a perpendicular line. Use find_perpendicular_intersection(A, B, C) to find the coordinate of point E such that AE is perpendicular to BC. 
(2) Parallel line: Use find_parallel_intersection(A, B, C) to draw a line from point A parallel to line BC, which returns the coordinate of point E where AE is parallel to BC. Draw Parallel Lines: Parallel lines are always the same distance apart, which helps in geometry by giving equal lengths instantly. It is useful when finding perimeters of a shape. For example, if you draw a line parallel to one side of a shape, you automatically know the opposite side is the same length.
(3) Connecting points in the circle: When there is a circle, connect the circle center to the point in the perimeter
(4) One effective strategy involves using properties of circles, especially the tangent properties and the circle theorem (tangent segments from the same external point to a circle are equal). We can use the given lengths of segments and properties of the circle to form equations. However, for visual aid, drawing auxiliary lines that help visualize relationships or create right triangles might be helpful. Specifically, drawing radii to the points of tangency can aid in identifying and using these properties.

The jupyter notebook has already executed the following code to import the necessary packages:
```python
from PIL import Image
from IPython.display import display
from tools import find_perpendicular_intersection, find_parallel_intersection
```

# REQUIREMENTS #:
1. The generated actions can resolve the given user request # USER REQUEST # perfectly. The user request is reasonable and can be solved. Try your best to solve the request.
2. If you think you got the answer, use ANSWER: <your answer> to provide the answer, and ends with TERMINATE.

Below are some examples of how to use the tools to solve the user requests. You can refer to them for help. You can also refer to the tool descriptions for more information.
# EXAMPLE #:
# USER REQUEST #: Given the geometry diagram <img src='an image'> and the diagram logic form 
            "Equals(LengthOf(Line(Q, R)), 6)",
            "Equals(LengthOf(Line(U, T)), 4)",
            "Equals(LengthOf(Line(V, W)), 8)",
            "Equals(LengthOf(Line(W, P)), 3)",
            "Equals(LengthOf(Line(R, T)), x)",
            "PointLiesOnLine(W, Line(V, P))",
            "PointLiesOnLine(U, Line(V, T))",
            "PointLiesOnLine(Q, Line(P, R))",
            "PointLiesOnLine(S, Line(T, R))",
            "PointLiesOnCircle(U, Circle(C, radius_6_0))",
            "PointLiesOnCircle(S, Circle(C, radius_6_0))",
            "PointLiesOnCircle(W, Circle(C, radius_6_0))",
            "PointLiesOnCircle(Q, Circle(C, radius_6_0))", 
            Below is the original matplotlib code of the geometry: "import matplotlib.pyplot as plt\nimport numpy as np\n\n# Define coordinates\npoints = {\n    \"C\": [153.0, 88.0], \n    \"P\": [114.0, 4.0], \n    \"Q\": [169.0, 4.0], \n    \"R\": [269.0, 5.0], \n    \"S\": [231.0, 116.0], \n    \"T\": [212.0, 171.0], \n    \"U\": [154.0, 171.0], \n    \"V\": [0.0, 173.0], \n    \"W\": [70.0, 69.0]\n}\n\n# Define lines\nlines = [\n    (\"R\", \"Q\"), (\"R\", \"S\"), (\"P\", \"Q\"), (\"P\", \"R\"), (\"P\", \"W\"), \n    (\"T\", \"R\"), (\"T\", \"S\"), (\"U\", \"T\"), (\"V\", \"P\"), (\"V\", \"T\"), \n    (\"V\", \"U\"), (\"V\", \"W\")\n]\n\n# Create plot\nfig, ax = plt.subplots()\nax.set_aspect('equal')\nax.axis('off')\n\n# Draw lines\nfor line in lines:\n    x_values = [points[line[0]][0], points[line[1]][0]]\n    y_values = [points[line[0]][1], points[line[1]][1]]\n    ax.plot(x_values, y_values, 'k')\n\n# Draw circle with radius as the largest distance from C\ncircle_radius = 0\nfor point in ['U', 'S', 'W', 'Q']:\n    dist = np.sqrt((points[point][0] - points[\"C\"][0])**2 + (points[point][1] - points[\"C\"][1])**2)\n    circle_radius = max(circle_radius, dist)\n\ncircle = plt.Circle((points[\"C\"][0], points[\"C\"][1]), circle_radius, color='k', fill=False)\nax.add_artist(circle)\n\n# Set limits\nax.set_xlim(points[\"C\"][0] - 2 * circle_radius, points[\"C\"][0] + 2 * circle_radius)\nax.set_ylim(points[\"C\"][1] - 2 * circle_radius, points[\"C\"][1] + 2 * circle_radius)\n\n# Plot points and labels\nfor point, coord in points.items():\n    ax.plot(coord[0], coord[1], 'ro')\n    ax.text(coord[0], coord[1], f' {point}', fontsize=20, color='red', verticalalignment='bottom', horizontalalignment='left')\n\nplt.show()\n",
            you must draw auxiliary lines to solve the following question: Find x. Assume that segments that appear to be tangent are tangent.\n
# RESULT #:
THOUGHT 0: To solve for x, which is the length of line segment RT, we'll utilize the information provided about the geometric relationships, particularly those involving circles and tangencies. Given that U, S, W, and Q lie on the same circle centered at C with radius 6, and segments that appear tangent to this circle are tangent, we can use these properties to determine x.
ACTION 0: 
```python
import matplotlib.pyplot as plt
import numpy as np

# Define coordinates
points = {
    "C": [153.0, 88.0], 
    "P": [114.0, 4.0], 
    "Q": [169.0, 4.0], 
    "R": [269.0, 5.0], 
    "S": [231.0, 116.0], 
    "T": [212.0, 171.0], 
    "U": [154.0, 171.0], 
    "V": [0.0, 173.0], 
    "W": [70.0, 69.0]
}

# Define lines
lines = [
    ("R", "Q"), ("R", "S"), ("P", "Q"), ("P", "R"), ("P", "W"), 
    ("T", "R"), ("T", "S"), ("U", "T"), ("V", "P"), ("V", "T"), 
    ("V", "U"), ("V", "W")
]

# Create plot
fig, ax = plt.subplots()
ax.set_aspect('equal')
ax.axis('off')

# Draw lines
for line in lines:
    x_values = [points[line[0]][0], points[line[1]][0]]
    y_values = [points[line[0]][1], points[line[1]][1]]
    ax.plot(x_values, y_values, 'k')

# Draw circle with radius as the largest distance from C
circle_radius = 0
for point in ['U', 'S', 'W', 'Q']:
    dist = np.sqrt((points[point][0] - points["C"][0])**2 + (points[point][1] - points["C"][1])**2)
    circle_radius = max(circle_radius, dist)

circle = plt.Circle((points["C"][0], points["C"][1]), circle_radius, color='k', fill=False)
ax.add_artist(circle)

# Draw auxiliary lines (radii to points U, S, W, Q)
auxiliary_lines = [("C", "U"), ("C", "S"), ("C", "W"), ("C", "Q")]
for line in auxiliary_lines:
    x_values = [points[line[0]][0], points[line[1]][0]]
    y_values = [points[line[0]][1], points[line[1]][1]]
    ax.plot(x_values, y_values, 'b--')  # Draw in blue dashed line for clarity

# Set limits
ax.set_xlim(points["C"][0] - 2 * circle_radius, points["C"][0] + 2 * circle_radius)
ax.set_ylim(points["C"][1] - 2 * circle_radius, points["C"][1] + 2 * circle_radius)

# Plot points and labels
for point, coord in points.items():
    ax.plot(coord[0], coord[1], 'ro')
    ax.text(coord[0], coord[1], f' {point}', fontsize=20, color='red', verticalalignment='bottom', horizontalalignment='left')

plt.show()
```
OBSERVATION: Execution success. The output is as follows:
<the image outputs of the previous code is here.> 
If you can get the answer, please reply with ANSWER: <your answer> and ends with TERMINATE. Otherwise, please generate the next THOUGHT and ACTION.
THOUGHT 1: To solve X, we can ....
ACTION 1: No action needed.
ANSWER: 10. TERMINATE
""" 
    
        prompt = initial_prompt
        
        # test example
        question = ex["problem_text"]
        diagram_logic_form = ex["logic_form"]["diagram_logic_form"]
        image_path_code = ex["image_path_code"]
        code = ex["code"]

        prompt += f"USER REQUEST #: Given the geometry diagram <img src='{image_path_code}'> and the diagram logic form {diagram_logic_form}" + \
        f"Below is the original matplotlib code of the geometry: {code}\nYou must draw auxiliary lines to solve the following question: [{question}]\n" + \
        "Propose matplotlib code to draw the auxiliary lines. Make sure to label the beginning and end point of the auxiliary line."
        prompt += "Now please generate only THOUGHT 0 and ACTION 0 in RESULT. If no action needed, also reply with ANSWER: <your answer> and ends with TERMINATE in the RESULT:\n# RESULT #:\n"
        return prompt
    
    def get_parsing_feedback(self, error_message: str, error_code: str) -> str:
        return f"OBSERVATION: Parsing error. Error code: {error_code}, Error message:\n{error_message}\nPlease fix the error and generate the fixed code, in the next THOUGHT and ACTION."
    
    def get_exec_feedback(self, exit_code: int, output: str) -> str:
        # if execution fails
        if exit_code != 0:
           return f"OBSERVATION: Execution error. Exit code: {exit_code}, Output:\n{output}\nPlease fix the error and generate the fixed code, in the next THOUGHT and ACTION."
        else:
            prompt = f"OBSERVATION: Execution success. The output is as follows:\n{output}\n"
            prompt += "Please generate the next THOUGHT and ACTION. If you can get the answer, please also reply with ANSWER: <your answer> and ends with TERMINATE."
            return prompt
    
# a special prompt generator to generate codes that read all image files
# needed for executor initialization
def python_codes_for_images_reading(image_paths):
    
    code = ""
    
    for idx, path in enumerate(image_paths):
        code += f"""image_{idx+1} = Image.open("{path}").convert("RGB")\n"""
        
    return code
