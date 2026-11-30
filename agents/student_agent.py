from __future__ import annotations

import time
import numpy as np
import math
from agents.agent import Agent
from helpers import (
    Move, LINES, random_move, check_move_validity,
    copy_state, execute_move, get_valid_moves, check_winner
)
from store import register_agent
import constants
from constants import (
    BOARD_SIZE, SMALL, MEDIUM, LARGE,
    PLAYER_1, PLAYER_2, OBSTACLE,
)

def after(board, reserves, player, move):
    """Return the position after `player` plays `move`. The original arrays are not changed.

    Takes:   board, reserves - the position before the move.
             player          - the player who moves, 1 or 2.
             move            - a legal Move for that player.
    Returns: (board, reserves), new arrays with the move played.
    Example: b2, r2 = after(board, reserves, 1, Move(None, (0, 0), LARGE))
    """
    b, r = copy_state(board, reserves)
    execute_move(b, r, player, move)
    return b, r

WIN_SCORE = 100000

@register_agent("student_agent")
class StudentAgent(Agent):

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.rng = np.random.default_rng(42)
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.win_length = int(constants.WIN_LENGTH)
        self.deadline = 0.0


    def step(self, board, reserves, player, opponent):
        """Pick a legal move using iterative deepening + alpha-beta."""
        self.deadline = time.perf_counter() + max(
            0.05, float(constants.STEP_TIME_LIMIT) - 0.10
        )

        root_moves = get_valid_moves(board, reserves, player)

        if not root_moves:
            return random_move(board, reserves, player, self.rng)

        # same as greedy agent, check instant win or lose
        safe_moves = []
        for mv in root_moves:
            b2, _ = after(board, reserves, player, mv)
            w = check_winner(b2, player)
            if w == player:
                return mv
            if w != opponent:
                safe_moves.append(mv)


        if safe_moves:
             search_moves = safe_moves
        else: 
             search_moves = root_moves

        best_move = search_moves[0]

        # IDS
        for depth in range(1, 10):

            if time.perf_counter() >= self.deadline:
                break
           
            ordered = [best_move] + [m for m in search_moves if m != best_move]

            iter_best_move = best_move
            iter_best_score = -math.inf
            alpha = -math.inf
            beta = math.inf

            # having alpha beta prunning
            try:
                for mv in ordered:
                    if time.perf_counter() >= self.deadline:
                        raise TimeoutError

                    b2, r2 = after(board, reserves, player, mv)

                    # check if win
                    w = check_winner(b2, player)
                    # if win the add score but if lose assign negative score
                    if w == player:
                        score = WIN_SCORE - 1
                    elif w == opponent:
                        score = -(WIN_SCORE - 1)
                    else:
                        # call alphabeta if not winning 
                        score = -self.alphabeta( b2, r2, opponent, player, depth - 1, -beta, -alpha, 1,)
                    
                    # check if having a better score, then update better move and better score
                    if score > iter_best_score:
                        iter_best_score = score
                        iter_best_move = mv
                    # update alpha
                    if score > alpha:
                        alpha = score
            except TimeoutError:
                break

            best_move = iter_best_move

            if iter_best_score >= WIN_SCORE - depth:
                break

        # To make sure this best move is legal, either subjectly give random move better then force to lose
        if check_move_validity(board, reserves, player, best_move):
            return best_move
        else: 
            return random_move(board, reserves, player, self.rng)                           



    def alphabeta(self, board, reserves, player, opponent, depth, alpha, beta, ply):
        
        # time check before eveything
        if time.perf_counter() >= self.deadline:
            raise TimeoutError

        moves = get_valid_moves(board, reserves, player)
        if not moves:
            if self.allow_moves == True:
                return -(WIN_SCORE - ply) 
            else:
                return 0

            
        if depth <= 0:
            return self.evaluate(board, reserves, player, opponent)

        best = -math.inf

        for mv in moves:
            if time.perf_counter() >= self.deadline:
                raise TimeoutError

            b2, r2 = after(board, reserves, player, mv)
            w = check_winner(b2, player)
            if w == player:
                score = WIN_SCORE - (ply + 1)
            elif w == opponent:
                score = -(WIN_SCORE - (ply + 1))
            else:
                score = -self.alphabeta(b2, r2, opponent, player, depth - 1, -beta, -alpha, ply + 1)

            # alpla beta part
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if alpha >= beta:
                break

        return best

    def evaluate(self, board, reserves, player, opponent):
        def evaluate(self, board, reserves, player, opponent):

        owners, sizes = top_view(board)

        weights = [0, 10, 100, 1000, 5000]
        size_weight = [5,50,100]

        score = 0

        for line in LINES[self.win_length]:

            my_count = 0
            opp_count = 0
            my_size = 0
            opp_size = 0
            blocked = False

            for r, c in line:
                owner = owners[r][c]
                size = int(sizes[r, c]);

                if owner == OBSTACLE:
                    blocked = True
                break

                if owner == 0:
                    continue

                if owner == player:
                    my_count += 1
                    if size == 0:
                        my_size += size_weight[size]
                    elif size == 1:
                        my_size += size_weight[size]
                    elif size == 2:
                        my_size += size_weight[size]
 
                elif owner == opponent:
                    opp_count += 1
                    if size == 0:
                        opp_size += size_weight[size]
                    elif size == 1:
                        opp_size += size_weight[size]
                    elif size == 2:
                        opp_size += size_weight[size]
         

        if blocked == True:
            continue

        if my_count == 0:
            score -= weights[opp_count] + opp_size

        if opp_count == 0:
            score += weights[my_count] + my_size


        return score
