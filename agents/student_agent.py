"""Student agent: edit ONLY this file."""
from agents.agent import Agent
from store import register_agent
from helpers import (Move, get_valid_moves, execute_move, check_winner,
                     check_endgame, random_move, copy_state, top_view, LINES, check_move_validity)
from constants import *
import numpy as np
import time

# precompute the bit shifts we'll use latter
INDICES = np.arange(16)
POWERS = [1 << (15 - i) for i in range(16)]
BOARD_MASK = 0b1111111111111111
WIN_SCORE = 100000

#Constants added for z hashing: 
# Bitmasks for center squares (indices 5, 6, 9, 10) and corner squares (0, 3, 12, 15)
CENTER_MASK = sum(POWERS[i] for i in (5, 6, 9, 10))
CORNER_MASK = sum(POWERS[i] for i in (0, 3, 12, 15))
INF = 1_000_000

# Transposition table bound flags and maximum cache size
TT_EXACT, TT_LOWER, TT_UPPER = 0, 1, 2
MAX_TT = 600_000 # one entry is (depth: int, best: int, flag: int, best_mv: 3tuple of ints) = 6 ints 
MAX_DEPTH = 12

# weights        
OPEN = (None, (10,1,1), (50,50,10), (1000,500,10)) # OPEN[n][size] = weights (per size) for a player to have n pieces on an uncontested line
GOB_S, GOB_M = 500, 400
# the potential to gobble a small is high, you need just a medium or large
# the potential to gobble a medium is lower, you need a large
RES = (10, 100, 0) 
# small pieces can't go many places if they stay in reserve too long.
# medium pieces in reserve can gobble a small and keeps freedom (whereas on the board it could be gobbled and stuck)
# large pieces should be played first for control, don't keep in reserve.

def make_win_table(winning_lines):
    """WIN[top_mask] is 1 when the top view mask contains a full line"""
    win = bytearray(1 << 16) # compact array with 2**16 byte slots next to eachother in memory (all 0 right now)

    # we want to set win[anything | winning_line] = 1
    for line in winning_lines:
        rest = 0xFFFF ^ line # squares not on the line
        subset = rest

        # loop through all the possible top_masks that contain line
        while subset:
            win[subset | line] = 1
            subset = (subset - 1) & rest # iterate to the next subset -> 0

        win[line] = 1

    return win

def after(state, src, dest, size, player):
    """returns the state (tuple of 6 int) after the move specified is done. 
       Assumes mv is valid.

    Takes:  state - 6 tuple of ints representing the board
            src  - None for a placement; otherwise the int mask that the piece is lifted from
            dest - the int mask where the piece goes to
            size - SMALL, MEDIUM or LARGE (0, 1 or 2)
            player - 1 or 2
    """ 
    mv_mask = src | dest
    
    current_state = list(state)
    current_state[((player - 1) * 3) + size] ^= mv_mask

    return tuple(current_state)

@register_agent("student_agent")          # do not change this string
class StudentAgent(Agent):
    margin = 0.5
    def __init__(self):
        """Set up your agent. This runs once per game, before the first move, and must finish
        within INIT_TIME_LIMIT seconds."""
        super().__init__()
        self.name = "StudentAgent"
        self.ply = 0
        # to access [player, size]: state[(player - 1) * 3 + size]
        # eg. [1, MEDIUM]: state[(1-1) * 3 + 1] = state[1] check
        #     [2, LARGE]: state[(2-1) * 3 + 2] = state[5] check
        self.state = (0,)*6
        # copy of player 2's reserve after move 1 so it has all pieces
        # eg. [2, 3, 3]
        self.reserve = None
        self.reserve_ints = None
        self.obstacle_mask = None
        self.free = None
        self.obstacle_index = None
        self.initialized = False
        self.win_table = None
        self.name = "StudentAgent"
        self.allow_moves = bool(ALLOW_MOVES)
        self.win_length = int(WIN_LENGTH)
        self.deadline = 0.0

        self.rng = np.random.default_rng(67)

        # For z hashing, table 
        # Precompute random 64-bit Zobrist keys for each [layer (0..5)][cell (0..15)] and turn
        self.nodes = 0
        z_rng = np.random.default_rng(2026)
        self.z_table = z_rng.integers(1, 1 << 63, size=(6, 16), dtype=np.uint64).tolist() # (6, 16) for the 6 sizes and 16 squares
        self.z_turn = int(z_rng.integers(1, 1 << 63, dtype=np.uint64))
        # Cache mapping Zobrist hash -> (depth, score, bound_flag, best_move)
        self.tt = {}

    def register_obstacle(self, board):
        """store the index where the obstacle is on the
        flattened grid so do row = self.obs // 4, col = self.obs % 4 
        to recover the row and col 
        """
        reshaped_board = board.reshape((16, 3))
        self.obstacle_index = np.where(reshaped_board[:,0] == 3)[0][0]
        self.obstacle_mask = POWERS[self.obstacle_index]
        self.free = ~self.obstacle_mask & BOARD_MASK
        
        self.initialized = True

    def check_winner(self, state: int, last_mover: int):
        """returns the winning player's number or 0 if no winners"""
        s1, m1, l1, s2, m2, l2 = state
        
        one_top = l1 | (m1 & ~l2) | (s1 & ~(l2 | m2))
        two_top = l2 | (m2 & ~l1) | (s2 & ~(l1 | m1))

        if last_mover == PLAYER_1: # then check player 2 first
            if self.win_table[two_top]:
                return 2
            if self.win_table[one_top]:
                return 1

        elif last_mover == PLAYER_2: # then check player 1 first
            if self.win_table[one_top]:
                return 1
            if self.win_table[two_top]:
                return 2

        # if nothing returned at this point, then no lines detected (no winners)
        return 0

    def convert_board_to_ints(self, board: np.array):
        """Return the Move you want to play.

        Takes: board (4, 4, 3) (row, col, layer), reserves (3, 3) (player, size)
               player, opponent - your player number (1 or 2) and the other one.
        Agent.step in agents/agent.py explains each argument and the time limit.
        
        """
        s = [0,]*6
        for size, layer in enumerate(board.reshape(16,3).T.tolist()):
            for i, cell in enumerate(layer):
                if cell == 1:
                    s[size] |= POWERS[i]
                if cell == 2:
                    s[3 + size] |= POWERS[i]

        self.state = tuple(s)

    def convert_ints_to_array(self):
        """convert our ints back to a numpy array to return the move"""
        board = np.zeros((16,3)).astype(int)
        s1, m1, l1, s2, m2, l2 = self.state
        
        layers = [(1,s1), (1,m1), (1,l1),
                  (2,s2), (2,m2), (2,l2)]

        for i,layer in enumerate(layers):
            active = ((layer[1] >> (15 - INDICES)) & 1) * int(layer[0])
            board[:,i%3] += active 

        # add the obstacle back
        board[self.obstacle_index, :] = OBSTACLE
        
        return board.reshape(4,4,3)

    def register_lines(self, lines):
        """translates the tuple of tuples of tuples into a tuple of int masks
        
        eg. LINES[4] = (((0,0),(1,0),(2,0),(3,0)), ((0,0), (0,1), ... )
            self.lines = (2^16 | 2^12 | 2^8 | 2^4, 2^16 | 2^15 | 2^14 | 2^13, ...)

        remember index = row * 4 + col
        """
        indicies_lines = []
        for line in lines:
            line_mask = 0
            for row, col in line:
                line_mask |= POWERS[row * 4 + col]
            if not (self.obstacle_mask & line_mask):
                indicies_lines.append(line_mask)

        self.lines = indicies_lines
        self.win_table = make_win_table(self.lines)

    def get_valid_moves(self, state, player):
        """returns a list of the legal moves in int mask format
        
        the output is a list of 3-tuple (src, dest, size)
        """
        s1, m1, l1, s2, m2, l2 = state
        # slots with a large piece
        L = l1 | l2
        # slots with a large or medium
        M = m1 | m2 | L
        # slots with any piece
        S = s1 | s2 | M

        open_for = (self.free & ~S, self.free & ~M, self.free & ~L)
        # open_for[size] is a mask of the open slots for a piece of size `size`

        i = (player - 1) * 3 # indexing of the state tuple
        player = state[i:i+3] # this holds the player's 3 layers ints
        
        moves = []

        for size in (SMALL, MEDIUM, LARGE):
            if self.reserve[size] - player[size].bit_count() > 0:
                destinations = open_for[size] #            eg. 0001 1111 1111 1100
                while destinations: # ie. while d != 0                         ^
                    b = destinations & -destinations # find lowest set bit     | this uses the fact that -d = ~d + 1 so d & -d = d & (~d + 1) =  0001 1111 1111 1100 & (1110 0000 0000 0011 + 1) 
                                                                                                                                            # =  0001 1111 1111 1100 & (1110 0000 0000 0100) = 0000 0000 0000 0100 
                    moves.append((0, b, size))  # src 0 mean placement
                    destinations ^= b # remove it             0001 1111 1111 1110 we see that this will remove all the 1s and so eventually we'll be out the loop

        if ALLOW_MOVES:
            player_tops = (player[0] & ~M, player[1] & ~L, player[2]) # player_tops[size] is `player`'s top piece of size `size`. Not counted if it's covered since covered pieces can't be moved                  
            for size in (SMALL, MEDIUM, LARGE):
                src = player_tops[size] # eg. 0000 1000 0001 0000
                while src:
                    source_bit = src & -src # 0000 0000 0001 0000 using the eg.

                    # then it's the same process as the placement; find all the places it can go
                    destinations = open_for[size] 
                    while destinations:
                        destination_bit = destinations & -destinations

                        moves.append((source_bit, destination_bit, size))
                        destinations ^= destination_bit

                    src ^= source_bit # remove the used source_bit -> eg. 0000 1000 0000 0000

        return moves

    def convert_to_move(self, src: int, dest: int, size: int):
        """Return a Move object from bit representation of a move for final move"""
        if src == 0: src = None 
        else: 
            index = 16 - src.bit_length() # .bit_length() returns the number of bits needed to make src
            src = divmod(index, 4) # divmod returns (quotient, remainder) = (index // 4, index % 4) which is what i want

        index = 16 - dest.bit_length()
        dest = divmod(index, 4)

        return Move(src, dest, size)


    def step(self, board, reserves, player, opponent):
        """Pick a legal move using iterative deepening + alpha-beta."""
        self.deadline = time.perf_counter() + max(
            0.05, float(STEP_TIME_LIMIT) - 0.10
        )

        # set the history to empty table, we've seen no cutoff at this point
        self.hist = {}
        # run the transposition table size check once per step (avoids going ovre 500MB)
        if len(self.tt) >= MAX_TT:
            self.tt = {}

        if not self.initialized:
            # Look at player 2's reserve as that always has all pieces on the first move
            self.ply = player - 1
            self.reserve = reserves[2].copy()
            self.rs, self.rm, self.rl = (int(x) for x in self.reserve)
            self.register_obstacle(board)
            self.register_lines(LINES[WIN_LENGTH])
        
        self.convert_board_to_ints(board)

        root_moves = self.get_valid_moves(self.state, player)

        if not root_moves:
            return random_move(board, reserves, player, self.rng)

        # same as greedy agent, check instant win or lose
        safe_moves = []
        for mv in root_moves:
            b2 = after(self.state, mv[0], mv[1], mv[2], player)
            w = self.check_winner(b2, player)
            if w == player:
                # print("WIN!")
                return self.convert_to_move(*mv)
            if w != opponent:
                safe_moves.append(mv)


        if safe_moves:
             search_moves = safe_moves
        else: 
             search_moves = root_moves

        best_move = search_moves[0]

        # compute the hash for the current game state
        h0 = self.compute_hash(self.state, player)

        # IDS
        for depth in range(1, MAX_DEPTH + 1):
            self.depth = depth

            if time.perf_counter() >= self.deadline:
                break
           
            ordered = [best_move] + [m for m in search_moves if m != best_move]

            iter_best_move = best_move
            iter_best_score = -INF
            alpha = -INF
            beta = INF

            # having alpha beta prunning
            try:
                for mv in ordered:
                    if time.perf_counter() >= self.deadline:
                        raise TimeoutError

                    b2 = after(self.state, mv[0], mv[1], mv[2], player)

                    # check if win
                    w = self.check_winner(b2, player)
                    # if win the add score but if lose assign negative score
                    if w == player:
                        score = WIN_SCORE - 1
                    elif w == opponent:
                        score = -(WIN_SCORE - 1)
                    else:
                        # call alphabeta if not winning 
                        score = -self.alphabeta( b2, opponent, player, depth - 1, -beta, -alpha, 1, self.update_hash(h0, mv[0], mv[1], mv[2], player))
                    
                    # check if having a better score, then update better move and better score
                    if score > iter_best_score:
                        iter_best_score = score
                        iter_best_move = mv
                    # update alpha
                    if score > alpha:
                        alpha = score
            except TimeoutError:
                # print(f'final depth {self.depth}')
                break

            best_move = iter_best_move

            if iter_best_score >= WIN_SCORE - depth:
                break

        best_move = self.convert_to_move(*best_move)
        # To make sure this best move is legal, either subjectly give random move better then force to lose
        if check_move_validity(board, reserves, player, best_move):
            return best_move
        else: 
            return random_move(board, reserves, player, self.rng)                           



    def alphabeta(self, state, player, opponent, depth, alpha, beta, ply, h):
        self.nodes += 1
        # time check every 1000 nodes to not do it every
        if self.nodes % 1000 == 0 and time.perf_counter() >= self.deadline:
            raise TimeoutError 

        # check leaf
        if depth <= 0:
            return self.evaluate(state, player, opponent)

        # transposition table look up
        alphai = alpha
        tt_entry = self.tt.get(h) # 4 tuple (depth, best, flag, best_mv), use get(h_) instead of dict[h] to get None if the entry isn't registered yet
        if tt_entry is not None:
            entry_depth, entry_best, entry_flag, entry_best_mv = tt_entry
            # an entry is only valid if its depth is >= the depth we are currently searching at
            if entry_depth >= depth:

                # when we know the exact value return it
                if entry_flag == TT_EXACT:
                    return entry_best
                
                # when we have a lower bound, set our alpha to it (if it increases alpha, thats why max)
                if entry_flag == TT_LOWER:
                    alpha = max(entry_best, alpha)

                # when we have an upper bound, set our beta to it (if it decreases beta, thats why min)
                else:
                    beta = min(entry_best, beta)

                # alpha beta condition might already be satified in which case we can return the stored best score
                if alpha >= beta:
                    return entry_best

        # generate moves + initialize search vars
        best = -np.inf
        moves = self.get_valid_moves(state, player) 
        moves.sort(key=lambda m: self.hist.get(m, 0), reverse = True) # O(b ~ 50) but allows better pruning

        if not moves:
            if self.allow_moves == True:
                return -(WIN_SCORE - ply) 
            else:
                return 0

        # use our stored best move, this means placing it at the front of our moves list
        if tt_entry is not None and entry_best_mv in moves:
            moves.remove(entry_best_mv)
            moves.insert(0, entry_best_mv)
        
        best_mv = moves[0]

        # iterate through the children
        for mv in moves:
            # excute the move (creates a new board)
            b2 = after(state, mv[0], mv[1], mv[2], player)
            w = self.check_winner(b2, player)
            # if the move creates a winner
            if w == player:
                score = WIN_SCORE - (ply + 1)
            elif w == opponent:
                score = -(WIN_SCORE - (ply + 1))
            # if the move doesn't create a direct winner do alpha beta
            else:
                # compute updated hash only if the children needs it (ie if its not a leaf)
                h1 = None
                if depth - 1 > 0:
                    h1 = self.update_hash(h, mv[0], mv[1], mv[2], player)
                score = -self.alphabeta(b2, opponent, player, depth - 1, -beta, -alpha, ply + 1, h1)

            # alpla beta part
            if score > best:
                best = score
                # update best move when best improves
                best_mv = mv
            if score > alpha:
                alpha = score
            if alpha >= beta:
                self.hist[mv] = self.hist.get(mv, 0) + depth * depth
                break


        if best <= alphai: # best is an upper bound, we found no better
            flag = TT_UPPER

        elif best >= beta: # best is a low bound, we found greater than beta
            flag = TT_LOWER

        else: # if alpha < best < beta then best is exact  
            flag = TT_EXACT

        # update our transposition table with the best found move for this node
        self.tt[h] = (depth, best, flag, best_mv)

        return best

    # z hashing
    def compute_hash(self, state, player):
        """Compute the full Zobrist hash from scratch for the given state and player to move."""
        # XOR turn key if it is Player 2's turn
        h = self.z_turn if player == PLAYER_2 else 0
        for layer, mask in enumerate(state):
            zt = self.z_table[layer]
            # Iterate through each set bit (occupied square) in this layer
            while mask:
                b = mask & -mask
                h ^= zt[16 - b.bit_length()]
                mask ^= b
        return h

    def update_hash(self, h, src, dest, size, player):
        """Incrementally update Zobrist hash after a move without rescanning the board."""
        zt = self.z_table[(player - 1) * 3 + size]
        # Toggle side-to-move and XOR in the destination square
        h ^= self.z_turn ^ zt[16 - dest.bit_length()]
        # If this was a board move (src != 0), XOR out the source square
        return h ^ zt[16 - src.bit_length()] if src else h
      
    def evaluate(self, state, player, opponent):
        """Eval function that takes into account size of the pieces"""
        if player == PLAYER_1:
            ms, mm, ml, ts, tm, tl = state
        else:
            ts, tm, tl, ms, mm, ml = state
        # general size masks
        L = ml | tl
        M = L | mm | tm
        # top pieces per size
        mine_size = (ms & ~M, mm & ~L, ml)
        theirs_size = (ts & ~M, tm & ~L, tl)
        # general top pieces
        mine = mine_size[0] | mine_size[1] | mine_size[2]
        theirs = theirs_size[0] | theirs_size[1] | theirs_size[2]
        
        score = 0.0
        for line in self.lines:              # already excludes obstacle lines
            # check how many pieces each player has on the line
            a, b = (mine & line).bit_count(), (theirs & line).bit_count()
            sz = 0
            # if opponent has pieces in the line while a doesn't
            if a == 0 and b:
                # weights per size for opponent with open line
                w = OPEN[b]
                score -= w[0] * (theirs_size[SMALL] & line).bit_count() + w[1] * (theirs_size[MEDIUM] & line).bit_count() + w[2] * (theirs_size[LARGE] & line).bit_count()
            # same but switch roles
            elif b == 0 and a:
                w = OPEN[a]
                score += w[0] * (mine_size[SMALL] & line).bit_count() + w[1] * (mine_size[MEDIUM] & line).bit_count() + w[2] * (mine_size[LARGE] & line).bit_count()


            # weights for lines at risk of being gobled
            elif a == 3:
                if theirs_size[SMALL] & line:
                    score += GOB_S
                if theirs_size[MEDIUM] & line:
                    score += GOB_M

            elif b == 3:
                if mine_size[SMALL] & line:
                    score -= GOB_S
                if mine_size[MEDIUM] & line:
                    score -= GOB_M

        # reserve weights calculation, opponent weights = - player weights r{size} - {player}size.bit_count() is the number of pieces of a given size that the {player} has in reserve (# in reserves intial - # on board current) = # in reserve current
        return score - (self.rs - (ts.bit_count())) * RES[SMALL] - (self.rm - (tm.bit_count())) * RES[MEDIUM] - (self.rl - (tl.bit_count())) * RES[LARGE] + (self.rs - (ms.bit_count())) * RES[SMALL] + (self.rm - (mm.bit_count())) * RES[MEDIUM] + (self.rl - (ml.bit_count())) * RES[LARGE]

    def features(self, state, player):
        """Eval function that takes into account size of the pieces"""
        k=14 # weights
        f = [0] * k
        if player == PLAYER_1:
            ms, mm, ml, ts, tm, tl = state
        else:
            ts, tm, tl, ms, mm, ml = state
        # general size masks
        L = ml | tl
        M = L | mm | tm
        # top pieces per size
        mine_size = (ms & ~M, mm & ~L, ml)
        theirs_size = (ts & ~M, tm & ~L, tl)
        # general top pieces
        mine = mine_size[0] | mine_size[1] | mine_size[2]
        theirs = theirs_size[0] | theirs_size[1] | theirs_size[2]
        
        score = 0.0
        for line in self.lines:              # already excludes obstacle lines
            # check how many pieces each player has on the line
            a, b = (mine & line).bit_count(), (theirs & line).bit_count()
            sz = 0
            # if opponent has pieces in the line while a doesn't
            if a == 0 and b:
                # weights per size for opponent with open line
                w = OPEN[b]
                score -= w[0] * (theirs_size[SMALL] & line).bit_count() + w[1] * (theirs_size[MEDIUM] & line).bit_count() + w[2] * (theirs_size[LARGE] & line).bit_count()
            # same but switch roles
            elif b == 0 and a:
                w = OPEN[a]
                score += w[0] * (mine_size[SMALL] & line).bit_count() + w[1] * (mine_size[MEDIUM] & line).bit_count() + w[2] * (mine_size[LARGE] & line).bit_count()


            # weights for lines at risk of being gobled
            elif a == 3:
                if theirs_size[SMALL] & line:
                    score += GOB_S
                if theirs_size[MEDIUM] & line:
                    score += GOB_M

            elif b == 3:
                if mine_size[SMALL] & line:
                    score -= GOB_S
                if mine_size[MEDIUM] & line:
                    score -= GOB_M

        # reserve weights calculation, opponent weights = - player weights r{size} - {player}size.bit_count() is the number of pieces of a given size that the {player} has in reserve (# in reserves intial - # on board current) = # in reserve current
        return score - (self.rs - (ts.bit_count())) * RES[SMALL] - (self.rm - (tm.bit_count())) * RES[MEDIUM] - (self.rl - (tl.bit_count())) * RES[LARGE] + (self.rs - (ms.bit_count())) * RES[SMALL] + (self.rm - (mm.bit_count())) * RES[MEDIUM] + (self.rl - (ml.bit_count())) * RES[LARGE]
