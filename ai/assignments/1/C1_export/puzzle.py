from __future__ import division
from __future__ import print_function

import sys
import math
import time
import queue as Q
import resource

#### SKELETON CODE ####
## The Class that Represents the Puzzle
class PuzzleState(object):
    """
        The PuzzleState stores a board configuration and implements
        movement instructions to generate valid children.
    """
    def __init__(self, config, n, parent=None, action="Initial", cost=0):
        """
        :param config->List : Represents the n*n board, for e.g. [0,1,2,3,4,5,6,7,8] represents the goal state.
        :param n->int : Size of the board
        :param parent->PuzzleState
        :param action->string
        :param cost->int
        """
        if n*n != len(config) or n < 2:
            raise Exception("The length of config is not correct!")
        if set(config) != set(range(n*n)):
            raise Exception("Config contains invalid/duplicate entries : ", config)

        self.n        = n
        self.cost     = cost
        self.parent   = parent
        self.action   = action
        self.config   = config
        self.children = []

        # Get the index and (row, col) of empty block
        self.blank_index = self.config.index(0)

    def display(self):
        """ Display this Puzzle state as a n*n board """
        for i in range(self.n):
            print(self.config[self.n*i : self.n*(i+1)])

    def move_up(self):
        """ 
        Moves the blank tile one row up.
        :return a PuzzleState with the new configuration
        """
        
        move = [-1, 0] # x coordinates reduces by 1
        zero_index = self.blank_index
        
        zero_x = zero_index // self.n
        zero_y = zero_index % self.n
        
        new_x = zero_x + move[0]
        new_y = zero_y + move[1]
        
        if new_x >= self.n or new_x < 0:
            return None
        if new_y >= self.n or new_y < 0:
            return None
        
        new_board = list(self.config)
        new_index = (self.n) * new_x + new_y
        new_board[zero_index] = self.config[new_index]
        new_board[new_index] = self.config[zero_index]
        
        return PuzzleState(new_board, self.n, self, "Up", self.cost + 1)
      
    def move_down(self):
        """
        Moves the blank tile one row down.
        :return a PuzzleState with the new configuration
        """
        move = [1, 0] # x coordinates increases by 1
        zero_index = self.blank_index
        
        zero_x = zero_index // self.n
        zero_y = zero_index % self.n
        
        new_x = zero_x + move[0]
        new_y = zero_y + move[1]
        
        if new_x >= self.n or new_x < 0:
            return None
        if new_y >= self.n or new_y < 0:
            return None
        
        new_board = list(self.config)
        new_index = (self.n) * new_x + new_y
        new_board[zero_index] = self.config[new_index]
        new_board[new_index] = self.config[zero_index]
        
        return PuzzleState(new_board, self.n, self, "Down", self.cost + 1)
      
    def move_left(self):
        """
        Moves the blank tile one column to the left.
        :return a PuzzleState with the new configuration
        """
        move = [0, -1] # y coordinates decrease by 1
        zero_index = self.blank_index
                
        zero_x = zero_index // self.n
        zero_y = zero_index % self.n
                
        new_x = zero_x + move[0]
        new_y = zero_y + move[1]
                
        if new_x >= self.n or new_x < 0:
            return None
        if new_y >= self.n or new_y < 0:
            return None
                
        new_board = list(self.config)
        new_index = (self.n) * new_x + new_y
        new_board[zero_index] = self.config[new_index]
        new_board[new_index] = self.config[zero_index]
                
        return PuzzleState(new_board, self.n, self, "Left", self.cost + 1)

    def move_right(self):
        """
        Moves the blank tile one column to the right.
        :return a PuzzleState with the new configuration
        """
        move = [0, 1] # y coordinates increase by 1
        zero_index = self.blank_index
                        
        zero_x = zero_index // self.n
        zero_y = zero_index % self.n
                        
        new_x = zero_x + move[0]
        new_y = zero_y + move[1]
                        
        if new_x >= self.n or new_x < 0:
            return None
        if new_y >= self.n or new_y < 0:
            return None
                        
        new_board = list(self.config)
        new_index = (self.n) * new_x + new_y
        new_board[zero_index] = self.config[new_index]
        new_board[new_index] = self.config[zero_index]
                        
        return PuzzleState(new_board, self.n, self, "Right", self.cost + 1)
      
    def expand(self):
        """ Generate the child nodes of this node """
        
        # Node has already been expanded
        if len(self.children) != 0:
            return self.children
        
        # Add child nodes in order of UDLR
        children = [
            self.move_up(),
            self.move_down(),
            self.move_left(),
            self.move_right()]

        # Compose self.children of all non-None children states
        self.children = [state for state in children if state is not None]
        return self.children

# Function that Writes to output.txt

### Students need to change the method to have the corresponding parameters
def writeOutput(path_to_goal, cost_of_path, nodes_expanded, search_depth, max_search_depth, running_time, max_ram_usage):
    ### Student Code Goes here
    output_data = (
        f"path_to_goal: {path_to_goal}\n"
        f"cost_of_path: {cost_of_path}\n"
        f"nodes_expanded: {nodes_expanded}\n"
        f"search_depth: {search_depth}\n"
        f"max_search_depth: {max_search_depth}\n"
        f"running_time: {running_time:.8f}\n"
        f"max_ram_usage: {max_ram_usage:.8f}\n"
    )
        
    with open("output.txt", "w") as file:
        file.write(output_data)
    # print(output_data)
    

class Frontier(object):
    def __init__(self, mode: str):
        self.mode = mode
        
        if mode == "queue":
            self.queue = Q.Queue()
            self.frontier_set = set()
            
        elif mode == "stack":
            self.queue = []
            self.frontier_set = set()
            
        elif mode == "priority":
            self.queue = Q.PriorityQueue()
            self.frontier_set = {}
        
    def add(self, board_state, f=None, count=0):
        if self.mode == "queue":
            self.queue.put(board_state)
            self.frontier_set.add(tuple(board_state.config))
        
        elif self.mode == "stack":
            self.queue.append(board_state)
            self.frontier_set.add(tuple(board_state.config))
            
        elif self.mode == "priority":
            self.queue.put((f, count, board_state))
            self.frontier_set[tuple(board_state.config)] = f
        
    def pop(self):
        if self.mode == "queue":
            delete = self.queue.get()
            self.frontier_set.remove(tuple(delete.config))
            
        elif self.mode == "stack":
            delete = self.queue.pop()
            self.frontier_set.remove(tuple(delete.config))
        
        elif self.mode == "priority":
            delete = self.queue.get()[2]
            self.frontier_set.pop(tuple(delete.config), None)
            
        return delete
    
    def check(self, board_state):
        if tuple(board_state.config) in self.frontier_set:
            return True
        return False
    
    def getCost(self, board_state):
        return self.frontier_set[tuple(board_state.config)]
        
    def empty(self):
        if self.mode == "queue":
            return self.queue.empty()
        
        elif self.mode == "stack":
            return len(self.queue) == 0
        
        elif self.mode == "priority":
            return self.queue.empty()
        
        

def bfs_search(initial_state):
    """BFS search"""
    ### STUDENT CODE GOES HERE ###
    
    start_time = time.time()
    start_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    final_path = []
    final_cost = 0
    depth_goal = 0
    max_depth = 0
    nodes_expanded = 0
    
    frontier = Frontier("queue")
    frontier.add(initial_state)    
    
    explored = set()
    
    while not frontier.empty(): 
        current = frontier.pop()
        explored.add(tuple(current.config))
        
        if test_goal(current): 
            depth_goal = current.cost
            final_cost=current.cost
            temp = current
            
            while temp.parent != None:
                final_path.append(temp.action)
                temp = temp.parent
            
            final_path.reverse()
            break
            
        children = current.expand()
        nodes_expanded+=1
        for child in children: 
            if tuple(child.config) not in explored and not frontier.check(child): 
                frontier.add(child)
                max_depth = max(max_depth, child.cost)
    
    ram = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - start_ram)/(2**20)
    end_time = time.time()
    running_time = end_time - start_time
    
    writeOutput(final_path, final_cost, nodes_expanded, depth_goal, max_depth, running_time, ram)
    return
            
def dfs_search(initial_state):
    """DFS search"""
    ### STUDENT CODE GOES HERE ###
    
    start_time = time.time()
    start_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    final_path = []
    final_cost = 0
    depth_goal = 0
    max_depth = 0
    nodes_expanded = 0
        
    frontier = Frontier("stack")
    frontier.add(initial_state)    
        
    explored = set()
        
    while not frontier.empty(): 
        current = frontier.pop()
        explored.add(tuple(current.config))
            
        if test_goal(current): 
            depth_goal = current.cost
            final_cost=current.cost
            temp = current
                
            while temp.parent != None:
                final_path.append(temp.action)
                temp = temp.parent
                
            final_path.reverse()
            break
                
        children = current.expand()
        nodes_expanded+=1
        for child in reversed(children): 
            if tuple(child.config) not in explored and not frontier.check(child): 
                frontier.add(child)
                max_depth = max(max_depth, child.cost)
        
    ram = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - start_ram)/(2**20)
    end_time = time.time()
    running_time = end_time - start_time
        
    writeOutput(final_path, final_cost, nodes_expanded, depth_goal, max_depth, running_time, ram)
    pass

def A_star_search(initial_state):
    """A * search"""
    ### STUDENT CODE GOES HERE ###
    
    start_time = time.time()
    start_ram = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    final_path = []
    final_cost = 0
    depth_goal = 0
    max_depth = 0
    nodes_expanded = 0
        
    counter = 0
    
    frontier = Frontier("priority")
    counter+=1
    frontier.add(initial_state, calculate_total_cost(initial_state), counter)    
        
    explored = set()
        
    while not frontier.empty(): 
        current = frontier.pop()
        if tuple(current.config) in explored:
            continue
        explored.add(tuple(current.config))
            
        if test_goal(current): 
            depth_goal = current.cost
            final_cost=current.cost
            temp = current
                
            while temp.parent != None:
                final_path.append(temp.action)
                temp = temp.parent
                
            final_path.reverse()
            break
                
        children = current.expand()
        nodes_expanded+=1
        for child in children: 
            if tuple(child.config) not in explored and not frontier.check(child): 
                counter+=1
                frontier.add(child, calculate_total_cost(child), counter)
                max_depth = max(max_depth, child.cost)
            
            elif frontier.check(child):
                # check for better cost
                f = calculate_total_cost(child)
                if f < frontier.getCost(child):
                    counter+=1
                    frontier.add(child, f, counter)
        
    ram = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - start_ram)/(2**20)
    end_time = time.time()
    running_time = end_time - start_time
        
    writeOutput(final_path, final_cost, nodes_expanded, depth_goal, max_depth, running_time, ram)
    return

def calculate_total_cost(state):
    """calculate the total estimated cost of a state"""
    ### STUDENT CODE GOES HERE ###
    
    g = state.cost
    h = 0
    
    for index, val in enumerate(state.config):
        h+=calculate_manhattan_dist(index, val, state.n)
        
    return g + h

def calculate_manhattan_dist(idx, value, n):
    """calculate the manhattan distance of a tile"""
    ### STUDENT CODE GOES HERE ###
    if value == 0: 
        return 0
    
    goal_x, goal_y = value // n, value % n
    
    curr_x, curr_y = idx // n, idx % n
    dist = abs(curr_x - goal_x) + abs(curr_y - goal_y)
    return dist

def test_goal(puzzle_state):
    """test the state is the goal state or not"""
    ### STUDENT CODE GOES HERE ###
    goal_state = [0,1,2,3,4,5,6,7,8]
    if(puzzle_state.config == goal_state): 
        return True
    
    return False

# Main Function that reads in Input and Runs corresponding Algorithm
def main():
    search_mode = sys.argv[1].lower()
    begin_state = sys.argv[2].split(",")
    begin_state = list(map(int, begin_state))
    board_size  = int(math.sqrt(len(begin_state)))
    hard_state  = PuzzleState(begin_state, board_size)
    start_time  = time.time()
    
    # new = hard_state.move_up()
    # print(new.display())
    
    if   search_mode == "bfs": bfs_search(hard_state)
    elif search_mode == "dfs": dfs_search(hard_state)
    elif search_mode == "ast": A_star_search(hard_state)
    else: 
        print("Enter valid command arguments !")
        
    end_time = time.time()
    print("Program completed in %.3f second(s)"%(end_time-start_time))

if __name__ == '__main__':
    main()
