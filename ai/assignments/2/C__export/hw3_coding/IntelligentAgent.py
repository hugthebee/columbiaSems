# Sreeja Guduri sg4765

import random
from BaseAI import BaseAI
import math
import time

# DEPTH = 2
LOSS_VALUE = -1e9
TIME_BUDGET = 0.17

PREFERRED_ORDER = [3, 1, 2, 0]   
W_EMPTY = 3
W_MONOTONIC = 1
W_SMOOTH = 2  

class TimeUp(Exception): 
    pass

class IntelligentAgent(BaseAI):
    def getMove(self, grid):
        self.startTime = time.process_time()
        moves = grid.getAvailableMoves(PREFERRED_ORDER)
        self.finalDepth = 0
        
        if moves == []:
            return None

        bestDir = moves[0][0]         

        depth = 1
        while depth < 20:
            try:
                result = self.searchTree(moves, depth)
                bestDir = result   
                moves.sort(key=lambda m: m[0] != bestDir)
                self.finalDepth = depth
                depth += 1
            except TimeUp:
                break
        
        return bestDir
        
        # bestValue = -math.inf
        # bestDir   = None
        
        # for (direction, childGrid) in moves:
        #     value = self.CHANCE(childGrid, DEPTH - 1)
        #     if value > bestValue:
        #         bestValue = value
        #         bestDir   = direction
                
        # return bestDir

    def searchTree(self, moves, depth):
        if moves == []:
            return None
                
        bestValue = -math.inf
        bestDir   = None
                
        for (direction, childGrid) in moves:
            value = self.CHANCE(childGrid, depth - 1)
            if value > bestValue:
                bestValue = value
                bestDir   = direction
                        
        return bestDir
        

    def MAX(self, grid, depth, beta):
        
        if self.timeLimit():
            raise TimeUp

        if depth == 0:
            if grid.canMove():
                return self.evaluate(grid)

            else:
                return LOSS_VALUE
        
        moves = grid.getAvailableMoves(PREFERRED_ORDER)
        
        if depth >= 2:
            moves.sort(key=lambda m: self.evaluate(m[1]), reverse=True)

        alpha = -math.inf
        
        if moves == []:
            return LOSS_VALUE

        best = -math.inf
        for (direction, childGrid) in moves:
            best = max(best, self.CHANCE(childGrid, depth - 1))
            alpha = best
            
            if(alpha >= beta):
                break
        return best


    def CHANCE(self, grid, depth):
        total = 0
        for (value, prob) in [(2, 0.9), (4, 0.1)]:
            total += prob * self.MIN(grid, value, depth)
        return total


    def MIN(self, grid, tileValue, depth):
        cells = grid.getAvailableCells()
        if cells == []:
            return self.evaluate(grid)        

        best = math.inf
        for cell in cells:
            child = grid.clone()
            
            child.setCellValue(cell, tileValue)
            best = min(best, self.MAX(child, depth, beta=best))
        return best


    def evaluate(self, grid):
        empty = len(grid.getAvailableCells())
        
        return (W_EMPTY * empty - W_MONOTONIC * self.monotonic(grid) - W_SMOOTH * self.smoothness(grid))
    
    def timeLimit(self):
        return time.process_time() - self.startTime > TIME_BUDGET
    
    def monotonic(self, grid):
        n = grid.size
        penalty = 0

        for i in range(n):
            inc = 0
            dec = 0
            for j in range(n - 1):
                ra = self.rank(grid.getCellValue((i, j)))
                rb = self.rank(grid.getCellValue((i, j + 1)))
                if ra > rb:
                    dec += ra - rb
                else:
                    inc += rb - ra
            penalty += min(inc, dec)
        
        for j in range(n):
            inc = 0
            dec = 0
            for i in range(n - 1):
                ra = self.rank(grid.getCellValue((i, j)))
                rb = self.rank(grid.getCellValue((i + 1, j)))
                if ra > rb:
                    dec += ra - rb
                else:
                    inc += rb - ra
            penalty += min(inc, dec)

        return penalty 
    
    def rank(self, value):
        if value == 0: 
            return 0
        return math.log2(value)
    
    def smoothness(self, grid):
        n = grid.size
        penalty = 0

        for i in range(n):
            for j in range(n):
                value = grid.getCellValue((i, j))
                if value == 0:
                    continue

                rank = self.rank(value)
                right = grid.getCellValue((i, j + 1))
                if right:
                    penalty += abs(rank - self.rank(right))

                below = grid.getCellValue((i + 1, j))
                if below:
                    penalty += abs(rank - self.rank(below))

        return penalty