"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view)
from constants import *
import numpy as np
import time

# precompute the bit shifts we'll use latter
POWERS = (1 << (15 - np.arange(16))).astype(np.int16)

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

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    margin = 0.5
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.ply = 0
        self.one_small = np.int16
        self.one_medium = np.int16
        self.one_large = np.int16
        self.two_small = np.int16
        self.two_medium = np.int16
        self.two_large = np.int16
        self.obstacle = np.int16

        self.rng = np.random.default_rng()

    # def check_move_validity(board, reserves, player, move, allow_move):
    #     return True

    # def execute_move(board: np.ndarray, reserves: np.ndarray, player: int, move: Move,
    #              allow_moves: bool | None = None) -> None:
    #     """Play `move` for `player`, changing `board` and `reserves` in place.

    #     A placement takes the piece from the reserve. A board move lifts the piece from src, which
    #     uncovers the piece under it, if any.
    #     Raises ValueError if the move is illegal; nothing is changed then.
    #     """
    #     if not check_move_validity(board, reserves, player, move, allow_moves):
    #         raise ValueError(f"illegal move for player {player}: {move!r}")
    #     if move.is_placement():
    #         reserves[player, move.size] -= 1
    #     else:
    #         r, c = move.src
    #         board[r, c, move.size] = EMPTY            # only this size's slot: the pieces under it stay
    #     r, c = move.dest
    #     board[r, c, move.size] = player
    #     return

    def register_obstacle(self, board):
        """store the index where the obstacle is on the
        flattened grid so do row = self.obs // 4, col = self.obs % 4 
        to recover the row and col 
        """
        reshaped_board = board.reshape((16, 3))
        self.obstacle = np.where(reshaped_board[:,0] == 3)[0].astype(np.int16)

    def convert_board_to_ints(self, board: np.array):
        """Return the Move you want to play.

        Takes: board (4, 4, 3) (row, col, layer), reserves (3, 3) (player, size)
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        
        """
        # reshape in a mask with each col a layer
        reshaped_board = board.reshape((16, 3))
        player_one = (reshaped_board == 1)
        player_two = (reshaped_board == 2)

        # matrix mult masks with the POWERS which effectivly gives the right binary rep of the grid
        self.one_small, self.one_medium, self.one_large = POWERS @ player_one
        self.two_small, self.two_medium, self.two_large = POWERS @ player_two

    def convert_ints_to_array(self):
        """convert our ints back to a numpy array to return the move"""
        indices = np.arange(16)
        board = np.zeros((16,3)).astype(np.int16)
        
        layers = [(1,self.one_small), (1,self.one_medium), (1,self.one_large),
                  (2,self.two_small), (2,self.two_medium), (2,self.two_large)]

        for i,layer in enumerate(layers):
            active = ((layer[1] >> (15 - indices)) & 1) * int(layer[0])
            board[:,i%3] += active 

        # # add the obstacle back
        row, col = self.obstacle // 4, self.obstacle % 4
        board[row, col, :] = 3
        print(board.reshape(4,4,3)[0])
        
        return board.reshape(4,4,3)

    def step(self, board, reserves, player, opponent):
        """Return the Move you want to play.

        Takes: board, reserves - your own copies of the current position.
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        """
        start = time.perf_counter()
        # ALLOW_MOVES and WIN_LENGTH (from constants) are the rule flags of this game.
        # helpers.get_valid_moves / check_winner already respect them; your own
        # move generator and evaluation function must too.
        # TODO: replace with your search. Keep (time.perf_counter() - start) < STEP_TIME_LIMIT - margin.
        moves = get_valid_moves(board, reserves, player)
        # print(f'valid moves: {len(moves)}') 
        # print(board)
        self.convert_board_to_ints(board)
        print(board[0])
        print(1)

        board2 = self.convert_ints_to_array()


        # print(moves)
        safe = []                                   # moves after which the opponent cannot win at once
        for mv in moves:
            b, r = after(board, reserves, player, mv)
            w = check_winner(b, player)
            if w == player:
                return mv                           # this move wins the game now
            if w == opponent:
                continue                            # lifting this piece uncovers the opponent's line
            # Keep the move only if no reply of the opponent wins at once.
            opponent_wins = any(check_winner(after(b, r, opponent, om)[0], opponent) == opponent
                                for om in get_valid_moves(b, r, opponent))
            if not opponent_wins:
                safe.append(mv)
        pool = safe or moves                        # every move loses at once: play any of them
        return pool[int(self.rng.integers(len(pool)))]
