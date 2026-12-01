"""
INF8175 - Projet Quoridor - Agent V5
Matricules : 2149806, 2151731

Minimax with alpha-beta pruning, transposition table and iterative deepening (V2-V4),
with the V5 additions:
  - heuristic: higher value of walls kept in hand, detection of decided races,
    penalty for going back to a position already played (no endless shuffling);
  - move ordering: walls sorted by their real gain (opponent's path lengthening minus ours);
  - speed: custom shortest-path and wall-legality computations (about 10 times faster
    than the engine's, and checked to give the same results);
  - time management: a less cautious estimate of the moves left, and a panic mode.

The engine stays the referee: the action returned is always taken from
current_state.generate_possible_stateless_actions().
"""
import time
from collections import deque

from actions_quoridor import Orientation, Wall
from game_state_quoridor import GameStateQuoridor
from player_quoridor import PlayerQuoridor
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction

# =============================================================================
# Parameters
# =============================================================================

# --- Search ---
CACHE_LIMIT = 100_000      # entries of the transposition table and of the preferred actions
# Walls are sorted by their real gain (two path computations per wall) only in nodes with
# at least this remaining depth, where a good order saves the most work.
GAIN_ORDERING_MIN_DEPTH = 2

# Transposition table flags: what a cached value means relative to the true minimax value
EXACT = 0         # the cached value is the true value
LOWER_BOUND = 1   # true value >= cached value (search failed high: beta cutoff)
UPPER_BOUND = 2   # true value <= cached value (search failed low: no move beat alpha)

# --- Time management (the whole game has a 15 min budget per player) ---
TIME_SAFETY = 0.3          # margin for the last node evaluation + communication with the master
TIME_RESERVE = 20.0        # seconds kept aside for emergencies, never planned for a move...
RESERVE_SHARE = 0.1        # ... but never more than this share of the remaining time
MAX_SHARE_PER_MOVE = 0.2   # a single move never uses more than this share of the remaining time
# Below this remaining time, no search at all: each turn has a fixed cost (~0.25 s for the
# engine's full action list), so the agent plays the fastest safe move (see _panic_move)
PANIC_TIME = 5.0

# --- Heuristic (one step of path difference = STEP_VALUE points) ---
WIN_SCORE = 100_000
STEP_VALUE = 10
WALL_VALUE = 6             # one wall kept in hand
TEMPO_BONUS = 5            # the player to move is half a step ahead in a race
# Race decided: the player behind has no wall left to slow the other one down.
# Large, but far below WIN_SCORE (pawn jumps can still change the race by one step).
RACE_SCORE = 500
# Going back to a position already played in this game costs us 1.5 steps:
# the agent no longer shuffles back and forth unless every other move is worse.
REPETITION_PENALTY = 15


class SearchTimeout(Exception):
    """Raised inside the search when the time budget of the current move is exhausted."""


class MyPlayer(PlayerQuoridor):
    """
    Quoridor agent V5 (see the module docstring for the main ideas).

    Attributes prefixed with "_" are search memory (hidden from the JSON exported by Abyss):
        _transposition_table: (state key, depth, maximizing) -> (value, flag)
        _preferred_actions:   state key -> best action key found in that state
        _killers, _history:   move-ordering memory of the current turn (see _on_cutoff)
        _game_history:        keys of the positions already met in this game
        _blocked_cache:       wall configuration -> blocked steps (see _blocked_steps)
        _last_search, _stats: statistics of the last move (analysis only)
    """

    def __init__(self, piece_type: str, goal_row: int = 0, name: str = "bob", *args, **kwargs) -> None:
        """
        Args:
            piece_type (str): Type of the player's game piece
            goal_row (int): The row the player wants to reach
            name (str, optional): Name of the player (default is "bob")
        """
        super().__init__(piece_type, goal_row, name)
        self._transposition_table = {}
        self._preferred_actions = {}
        self._killers = {}   # depth -> [action keys that recently produced a cutoff]
        self._history = {}   # action key -> cutoff score
        self._game_history = set()
        self._blocked_cache = {}
        self._last_search = {}
        # Positions searched, beta cutoffs, and cutoffs produced by the first action tried
        # (measures the quality of the move ordering)
        self._stats = {"nodes": 0, "cutoffs": 0, "first_cutoffs": 0}

    # =========================================================================
    # Entry point
    # =========================================================================

    def compute_action(self, current_state: GameStateQuoridor, remaining_time: float = 15 * 60,
                       **kwargs) -> Action:
        """
        Choose the action to play with an iterative-deepening alpha-beta search.

        Args:
            current_state (GameStateQuoridor): The current game state.
            remaining_time (float): Seconds left on our clock for the rest of the game.

        Returns:
            Action: The best action found, always one of the engine's legal actions.
        """
        start_time = time.monotonic()

        # Almost out of time: play immediately (never lose on time)
        if remaining_time < PANIC_TIME:
            return self._panic_move(current_state)

        self._stats = {"nodes": 0, "cutoffs": 0, "first_cutoffs": 0}
        self._killers = {}
        self._history = {}

        # The engine's full list is the ground truth: only these actions may be returned.
        # It is expensive (every wall is validated), so it is computed once per turn, here only.
        legal_actions = tuple(current_state.generate_possible_stateless_actions())
        if not legal_actions:
            raise RuntimeError("No legal action available.")
        legal_keys = {self._action_key(a) for a in legal_actions}

        # Remember the position the opponent just left us (see REPETITION_PENALTY)
        root_key = self._state_key(current_state)
        self._game_history.add(root_key)

        # Search only the pruned candidates (see _candidate_actions), restricted to legal ones
        candidates = tuple(a for a in self._candidate_actions(current_state)
                           if self._action_key(a) in legal_keys)
        actions = self._order_actions(current_state, candidates or legal_actions)

        # Always keep a legal fallback action
        best_action = actions[0]

        # Only one legal action: no need to think, save the time for later moves
        if len(actions) == 1:
            return best_action

        time_budget = self._compute_time_budget(current_state, remaining_time)
        deadline = start_time + max(0.0, time_budget - TIME_SAFETY)

        # Score of every root action from the last (possibly partial) iteration.
        # Used to order the root so the most promising actions are searched first,
        # which makes an iteration interrupted by the timer still useful.
        root_scores = {}

        # Durations of the completed iterations, used to predict the cost of the next one
        iteration_times = []

        # Iterative deepening: go deeper until the time budget is exhausted
        for depth in range(1, 31):   # 30 plies: a ceiling never reached in practice
            if depth > 1 and not self._worth_next_iteration(iteration_times, start_time, time_budget):
                break

            iteration_start = time.monotonic()
            best_value = float("-inf")
            iteration_best = None
            alpha, beta = float("-inf"), float("inf")
            timed_out = False

            for action in self._order_root_actions(actions, root_scores, best_action):
                try:
                    child = current_state.apply_action(action)
                    value = self._search(child, depth - 1, False, alpha, beta, deadline)
                except SearchTimeout:
                    timed_out = True
                    break

                root_scores[self._action_key(action)] = value
                if value > best_value:
                    best_value = value
                    iteration_best = action
                alpha = max(alpha, best_value)

            # Keep the result of this iteration, even a partial one: the root is searched
            # with an open upper bound, so any move that beat the previous best was proven
            # to be at least as good at this deeper depth. The previous best is searched
            # first, so a partial iteration never forgets it.
            if iteration_best is not None:
                best_action = iteration_best
                self._bounded_store(self._preferred_actions, root_key,
                                    self._action_key(best_action), CACHE_LIMIT)

            if timed_out:
                self._record_search(depth - 1, depth, start_time, time_budget)
                break

            iteration_times.append(time.monotonic() - iteration_start)
            self._record_search(depth, None, start_time, time_budget)

            # Forced win or loss found: searching deeper cannot change the decision
            if abs(best_value) >= WIN_SCORE:
                break

        # Remember the position we are about to create (see REPETITION_PENALTY)
        self._game_history.add(self._state_key(current_state.apply_action(best_action)))
        return best_action

    def _panic_move(self, state: GameStateQuoridor) -> Action:
        """
        Fastest safe action, used when the clock is almost empty: the pawn move that
        shortens our path the most. Pawn moves from the engine's _legal_moves are always
        legal, and moving along the shortest path makes progress (no endless shuffling).
        The engine's own _shortest_path is used on purpose: this safety net does not
        depend on the custom path computations.
        """
        me = state.active_player
        best_action, best_dist = None, None
        for action in state._legal_moves():
            dist = state.apply_action(action)._shortest_path(me)
            if dist is not None and (best_dist is None or dist < best_dist):
                best_action, best_dist = action, dist
        if best_action is None:   # cannot happen (a pawn always has a move), but stay safe
            best_action = next(iter(state.generate_possible_stateless_actions()))
        return best_action

    def _record_search(self, depth: int, partial_depth, start_time: float, time_budget: float) -> None:
        """Statistics of the current move (analysis only)."""
        self._last_search = {"depth": depth, "partial_depth": partial_depth,
                             "time": time.monotonic() - start_time, "budget": time_budget,
                             **self._stats}

    # =========================================================================
    # Time management
    # =========================================================================

    def _compute_time_budget(self, state: GameStateQuoridor, remaining_time: float) -> float:
        """
        Decide how many seconds to spend on the current move.

        The remaining time (minus a reserve) is split evenly over an estimate of how many
        moves we still have to play: our distance to the goal, about one extra move per
        opponent wall (it may lengthen our path), and one move for every second wall of
        ours (we rarely place all of them). V4 counted 2 per opponent wall and 1 per own
        wall, which was too cautious: games ended with 7 to 11 minutes left unused.
        Critical positions (someone close to the goal) get extra time, while quiet
        opening moves get less.
        """
        me, opp = self._me_and_opponent(state)
        my_dist = self._path_length(state, me) or 0
        opp_dist = self._path_length(state, opp) or 0
        my_walls = state.rep.remaining_walls[me.get_id()]
        opp_walls = state.rep.remaining_walls[opp.get_id()]

        # Bounded: never fewer than 8 (avoids blowing the clock), never more than 30
        # (avoids starving each move)
        moves_left = max(8, min(30, my_dist + opp_walls + my_walls // 2))

        reserve = min(TIME_RESERVE, RESERVE_SHARE * remaining_time)
        usable_time = remaining_time - reserve
        if usable_time <= 0:
            # Already in the reserve: play fast with whatever is left
            return max(0.05, remaining_time / 16)

        budget = usable_time / moves_left
        if not state.rep.walls and state.get_step() < 6:
            budget *= 0.5   # opening: both pawns simply walk forward, deep search brings little
        elif min(my_dist, opp_dist) <= 4:
            budget *= 1.5   # someone close to the goal: a mistake here usually decides the game

        # never less than 0.05 s, never more than MAX_SHARE_PER_MOVE of the clock
        return max(0.05, min(budget, MAX_SHARE_PER_MOVE * remaining_time))

    @staticmethod
    def _worth_next_iteration(iteration_times: list, start_time: float, time_budget: float) -> bool:
        """
        Decide whether to start one more iterative-deepening iteration.

        The cost of the next iteration is predicted from the last one, multiplied by the
        observed growth factor between the last two iterations (how much more one extra
        ply costs in this position). The next iteration is started if at least 40% of its
        predicted cost fits in the time left: the previous best move is searched first, so
        even a partial iteration confirms it or finds a better one (but a tiny fraction of
        one is useless).
        Otherwise the time is saved for later moves (the budget of the next moves is
        recomputed from the remaining time, so unused seconds are not lost).
        """
        if not iteration_times:
            return True
        if len(iteration_times) >= 2 and iteration_times[-2] > 0:
            # measured growth, bounded to [2, 10] (very short iterations give noisy ratios)
            growth = max(2.0, min(10.0, iteration_times[-1] / iteration_times[-2]))
        else:
            growth = 5.0   # typical cost ratio between two depths, before it can be measured
        predicted = iteration_times[-1] * growth
        time_left = time_budget - (time.monotonic() - start_time)
        return time_left >= 0.4 * predicted

    # =========================================================================
    # Search
    # =========================================================================

    def _search(self, state: GameStateQuoridor, depth: int, maximizing: bool,
                alpha: float, beta: float, deadline: float) -> float:
        """
        Minimax value of `state` (from our point of view) searched `depth` plies deep,
        with alpha-beta pruning. `maximizing` is True when it is our turn in `state`.

        Raises:
            SearchTimeout: when the deadline of the current move is reached.
        """
        if time.monotonic() >= deadline:
            raise SearchTimeout()
        self._stats["nodes"] += 1

        if depth == 0 or state.is_done():
            return self._evaluate(state)

        state_key = self._state_key(state)

        # Back to a position already played in this game: penalised (see REPETITION_PENALTY)
        if state_key in self._game_history:
            return -REPETITION_PENALTY

        # A cached bound may answer directly, or at least narrow the alpha-beta window
        cache_key = (state_key, depth, maximizing)
        cached = self._transposition_table.get(cache_key)
        if cached is not None:
            cached_value, flag = cached
            if flag == EXACT:
                return cached_value
            if flag == LOWER_BOUND:
                alpha = max(alpha, cached_value)
            else:
                beta = min(beta, cached_value)
            if alpha >= beta:
                return cached_value

        # Window actually used for this search, needed to classify the result below
        # (alpha/beta are modified inside the loop)
        search_alpha, search_beta = alpha, beta

        # Children already built while sorting the walls by gain, reused below
        children = {}
        actions = self._order_actions(state, self._candidate_actions(state),
                                      state_key=state_key, depth=depth, children=children)
        if not actions:
            return self._evaluate(state)

        best_action = None
        value = float("-inf") if maximizing else float("inf")
        for index, action in enumerate(actions):
            child = children.get(self._action_key(action)) or state.apply_action(action)
            child_value = self._search(child, depth - 1, not maximizing, alpha, beta, deadline)

            if maximizing:
                if child_value > value:
                    value, best_action = child_value, action
                alpha = max(alpha, value)
            else:
                if child_value < value:
                    value, best_action = child_value, action
                beta = min(beta, value)

            if alpha >= beta:
                self._on_cutoff(action, depth, index)
                break

        if best_action is not None:
            self._bounded_store(self._preferred_actions, state_key,
                                self._action_key(best_action), CACHE_LIMIT)

        # A value outside the search window is only a bound, not the true value
        if value <= search_alpha:
            flag = UPPER_BOUND
        elif value >= search_beta:
            flag = LOWER_BOUND
        else:
            flag = EXACT
        self._bounded_store(self._transposition_table, cache_key, (value, flag), CACHE_LIMIT)
        return value

    def _on_cutoff(self, action, depth: int, index: int) -> None:
        """
        Called when `action` (the index-th action tried) produced an alpha-beta cutoff.
        The action is remembered for move ordering:
          - killer moves: the last 2 cutoff actions at this depth, tried
            early in sibling positions (a good wall often stays good in nearby variations);
          - history: a score per action, increased by depth^2 (cutoffs near the root count more).
        """
        self._stats["cutoffs"] += 1
        if index == 0:
            self._stats["first_cutoffs"] += 1

        key = self._action_key(action)
        killers = self._killers.setdefault(depth, [])
        if key not in killers:
            killers.insert(0, key)
            del killers[2:]   # keep the 2 most recent killer moves per depth
        self._history[key] = self._history.get(key, 0) + depth * depth

    # =========================================================================
    # Move generation and ordering
    # =========================================================================

    def _candidate_actions(self, state: GameStateQuoridor) -> tuple:
        """
        Actions worth searching for the active player (a pruned version of
        generate_possible_stateless_actions, which validates ~130 walls and is too slow).

        - Every pawn move is kept (engine's _legal_moves, cheap).
        - Walls: a wall can only lengthen the opponent's path if it blocks a step of
          their shortest route, so only the walls blocking one step of that route are
          considered (engine's _candidate_blocking_walls), and each one is validated
          with _is_wall_legal_fast (same rules as the engine's _is_wall_legal, faster).
        """
        actions = list(state._legal_moves())

        player = state.active_player
        if state.rep.remaining_walls[player.get_id()] == 0:
            return tuple(actions)

        route = self._shortest_route(state, state._opponent(player))
        seen = set()
        for start, end in zip(route, route[1:]):
            for wall in state._candidate_blocking_walls(start, end):
                if wall in seen:
                    continue
                seen.add(wall)
                if self._is_wall_legal_fast(state, wall):
                    wall_type = "vertical" if wall.orientation == Orientation.VERTICAL else "horizontal"
                    actions.append(StatelessAction({"type": wall_type, "destination": (wall.row, wall.col)}))

        return tuple(actions)

    def _order_actions(self, state: GameStateQuoridor, actions: tuple, state_key: tuple = None,
                       depth: int = None, children: dict = None) -> tuple:
        """
        Order likely useful actions before less promising ones (better alpha-beta cutoffs):
          1. the best action previously found in this position (_preferred_actions);
          2. the killer moves of this depth (recent cutoff actions, see _on_cutoff);
          3. pawn moves getting closer to the goal row;
          4. walls, by real gain (see _wall_gains) when depth >= GAIN_ORDERING_MIN_DEPTH,
             then by history score (actions that often produced cutoffs first);
          5. other pawn moves (sideways or backwards, rarely the best).

        If `children` is given, the states built to measure wall gains are stored in it
        (action key -> state), so that the search does not build them a second time.
        """
        active_player = state.active_player
        goal_row = active_player.get_goal_row()
        current_distance = abs(state.rep.pawn_positions[active_player.get_id()][0] - goal_row)
        forward_moves, other_moves, wall_actions = [], [], []

        for action in actions:
            if action.data["type"] != "move":
                wall_actions.append(action)
                continue
            distance_to_goal = abs(action.data["destination"][0] - goal_row)
            if distance_to_goal < current_distance:
                forward_moves.append((distance_to_goal, action))
            else:
                other_moves.append((distance_to_goal, action))

        forward_moves.sort(key=lambda item: item[0])
        other_moves.sort(key=lambda item: item[0])

        # sort is stable: walls with equal scores keep their order along the opponent's path
        def history(action) -> int:
            return self._history.get(self._action_key(action), 0)

        if wall_actions and depth is not None and depth >= GAIN_ORDERING_MIN_DEPTH:
            gains = self._wall_gains(state, wall_actions, children)
            wall_actions.sort(key=lambda a: (gains[self._action_key(a)], history(a)), reverse=True)
        else:
            wall_actions.sort(key=history, reverse=True)

        ordered_actions = ([action for _, action in forward_moves] + wall_actions
                           + [action for _, action in other_moves])

        # Priority actions, moved to the front: preferred action first, then killers
        if state_key is None:
            state_key = self._state_key(state)
        priority_keys = [self._preferred_actions.get(state_key)]
        if depth is not None:
            priority_keys += self._killers.get(depth, [])

        front = []
        for key in priority_keys:
            if key is None:
                continue
            for index, action in enumerate(ordered_actions):
                if self._action_key(action) == key:
                    front.append(ordered_actions.pop(index))
                    break

        return tuple(front + ordered_actions)

    def _order_root_actions(self, actions: tuple, root_scores: dict, best_action) -> tuple:
        """
        Order root actions for the next iteration:
          1. the best action of the previous iteration, always first;
          2. the other scored actions, by their score from the previous iteration;
          3. actions never scored, in their heuristic order (from _order_actions).

        The best action must be forced first: with alpha-beta, rejected actions get an
        upper bound as score, which is often EQUAL to the best score. Sorting by score
        alone could then put a rejected action first, and a partial iteration would
        return an action that was never compared with the real best one.
        """
        if not root_scores:
            return actions
        best_key = self._action_key(best_action)
        others = [a for a in actions if self._action_key(a) != best_key]
        scored = [a for a in others if self._action_key(a) in root_scores]
        unscored = [a for a in others if self._action_key(a) not in root_scores]
        # sort is stable, so equal scores keep the heuristic order
        scored.sort(key=lambda a: root_scores[self._action_key(a)], reverse=True)
        return tuple([best_action] + scored + unscored)

    def _wall_gains(self, state: GameStateQuoridor, wall_actions: list, children: dict = None) -> dict:
        """
        Real gain of each wall for the player placing it:
            (opponent's path length after - before) - (own path length after - before).
        A wall that lengthens the opponent's path by 3 steps is worth more than one that
        only adds 1, and a wall that also lengthens our own path is worth less.
        """
        player = state.active_player
        opponent = state._opponent(player)
        own_before = self._path_length(state, player)
        opp_before = self._path_length(state, opponent)
        gains = {}
        for action in wall_actions:
            child = state.apply_action(action)
            key = self._action_key(action)
            if children is not None:
                children[key] = child
            gains[key] = ((self._path_length(child, opponent) - opp_before)
                          - (self._path_length(child, player) - own_before))
        return gains

    # =========================================================================
    # Custom path and wall computations (faster than the engine's)
    # =========================================================================
    #
    # The engine's _shortest_path calls _blocked_by_wall for every neighbour of every
    # visited cell, which builds one or two Wall objects each time, and its _is_wall_legal
    # builds a whole new state and runs two of those searches for every wall tested.
    # Here the walls are read ONCE per wall configuration: they are turned into a set of
    # blocked steps (pairs of adjacent cells separated by a wall), and the searches only
    # look this set up. Same rules as the engine: pawns are ignored, only walls block.
    # Equivalence with the engine was checked on thousands of random positions.

    def _path_length(self, state: GameStateQuoridor, player, blocked: set = None):
        """
        Length of the player's shortest path to its goal row, or None if there is none.
        Same result as the engine's state._shortest_path(player).

        Breadth-first search level by level: `frontier` holds the cells at distance
        `distance` from the pawn; the first level touching the goal row gives the answer.
        `blocked` defaults to the steps blocked by the state's walls; a different set can
        be given to test a wall before placing it (see _is_wall_legal_fast).
        """
        start = state.rep.pawn_positions[player.get_id()]
        goal_row = player.get_goal_row()
        if start[0] == goal_row:
            return 0

        size = state.rep.dimension
        if blocked is None:
            blocked = self._blocked_steps(state.rep.walls)
        visited = {start}
        frontier = [start]
        distance = 0

        while frontier:
            distance += 1
            next_frontier = []
            for position in frontier:
                for neighbour in self._open_neighbours(position, size, blocked):
                    if neighbour in visited:
                        continue
                    if neighbour[0] == goal_row:
                        return distance
                    visited.add(neighbour)
                    next_frontier.append(neighbour)
            frontier = next_frontier

        return None

    def _shortest_route(self, state: GameStateQuoridor, player) -> list:
        """
        Cells of one shortest route from the player's pawn to its goal row (pawn included).
        Same search as _path_length, but remembers parents to rebuild the route.
        """
        start = state.rep.pawn_positions[player.get_id()]
        goal_row = player.get_goal_row()
        size = state.rep.dimension
        blocked = self._blocked_steps(state.rep.walls)
        parents = {start: None}
        queue = deque([start])

        while queue:
            position = queue.popleft()
            if position[0] == goal_row:
                route = []
                while position is not None:
                    route.append(position)
                    position = parents[position]
                return route[::-1]

            for neighbour in self._open_neighbours(position, size, blocked):
                if neighbour not in parents:
                    parents[neighbour] = position
                    queue.append(neighbour)

        return [start]  # no route (cannot happen in a legal position)

    def _is_wall_legal_fast(self, state: GameStateQuoridor, wall: Wall) -> bool:
        """
        Same answer as the engine's state._is_wall_legal(wall), faster.

        The four rules of the engine are checked in the same order:
          1. the active player still has a wall;
          2. the wall is inside the board;
          3. it neither overlaps nor crosses a wall already placed;
          4. both players still have a path once the wall is added.
        Only used inside the search: the action finally played is always taken from the
        engine's own list of legal actions.
        """
        # 1. A wall left to place
        if state.rep.remaining_walls[state.active_player.get_id()] == 0:
            return False

        size = state.rep.dimension
        r, c = wall.row, wall.col
        walls = state.rep.walls

        if wall.orientation == Orientation.HORIZONTAL:
            # 2. Inside the board (a horizontal wall spans columns c and c+1)
            if not 0 <= c < size - 1:
                return False
            # 3. Same slot, overlap with the horizontal walls on each side, and the
            #    vertical wall crossing it at its middle point
            conflicts = (wall,
                         Wall(r, c + 1, Orientation.HORIZONTAL),
                         Wall(r, c - 1, Orientation.HORIZONTAL),
                         Wall(r - 1, c + 1, Orientation.VERTICAL))
        else:
            # 2. Inside the board (a vertical wall spans rows r and r+1)
            if not 0 <= r < size - 1:
                return False
            # 3. Same slot, overlap with the vertical walls above and below, and the
            #    horizontal wall crossing it at its middle point
            conflicts = (wall,
                         Wall(r - 1, c, Orientation.VERTICAL),
                         Wall(r + 1, c, Orientation.VERTICAL),
                         Wall(r + 1, c - 1, Orientation.HORIZONTAL))
        if any(other in walls for other in conflicts):
            return False

        # 4. Both players still have a path with the wall added (pawns ignored)
        blocked = self._blocked_steps(walls) | set(self._wall_steps(wall))
        return all(self._path_length(state, player, blocked) is not None for player in state.players)

    def _blocked_steps(self, walls: frozenset) -> set:
        """
        Set of the steps (cell_a, cell_b) blocked by the walls, in both directions.
        Many positions of the search share the same walls (only the pawns differ),
        so the result is cached by wall configuration.
        """
        blocked = self._blocked_cache.get(walls)
        if blocked is None:
            blocked = set()
            for wall in walls:
                blocked.update(self._wall_steps(wall))
            self._bounded_store(self._blocked_cache, walls, blocked, CACHE_LIMIT // 2)
        return blocked

    @staticmethod
    def _wall_steps(wall: Wall) -> tuple:
        """
        The four steps blocked by one wall (two pairs of cells, in both directions).

        Engine convention (see GameStateQuoridor._candidate_blocking_walls):
          - horizontal wall (r, c): between rows r-1 and r, at columns c and c+1;
          - vertical wall (r, c): between columns c-1 and c, at rows r and r+1.
        """
        r, c = wall.row, wall.col
        if wall.orientation == Orientation.HORIZONTAL:
            pairs = (((r - 1, c), (r, c)), ((r - 1, c + 1), (r, c + 1)))
        else:
            pairs = (((r, c - 1), (r, c)), ((r + 1, c - 1), (r + 1, c)))
        return tuple(step for a, b in pairs for step in ((a, b), (b, a)))

    @staticmethod
    def _open_neighbours(position: tuple, size: int, blocked: set) -> list:
        """Neighbouring cells reachable in one step (inside the board, no wall in between),
        in the same direction order as the engine (up, down, left, right)."""
        r, c = position
        neighbours = []
        for nr, nc in ((r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)):
            if 0 <= nr < size and 0 <= nc < size and (position, (nr, nc)) not in blocked:
                neighbours.append((nr, nc))
        return neighbours

    # =========================================================================
    # Evaluation
    # =========================================================================

    def _evaluate(self, state: GameStateQuoridor) -> float:
        """
        Heuristic value of the state from our point of view (positive = good for us):
          - path-length difference (the main term);
          - decided race: the player behind has no wall left (see RACE_SCORE);
          - walls kept in hand (worth less when someone is about to arrive);
          - urgency when a player is 1 or 2 steps from the goal;
          - tempo: the player to move is half a step ahead.
        """
        me, opp = self._me_and_opponent(state)
        my_dist = self._path_length(state, me)
        opp_dist = self._path_length(state, opp)
        # No path (cannot happen in a legal position): treat as very far
        if my_dist is None:
            my_dist = 100
        if opp_dist is None:
            opp_dist = 100

        # Terminal states
        if my_dist == 0:
            return WIN_SCORE
        if opp_dist == 0:
            return -WIN_SCORE

        distance_score = STEP_VALUE * (opp_dist - my_dist)
        my_walls = state.rep.remaining_walls[me.get_id()]
        opp_walls = state.rep.remaining_walls[opp.get_id()]
        my_turn = state.active_player.get_id() == self.get_id()

        # Race decided: the player who is behind has no wall left to slow the other down,
        # so the result is known. With equal distances, the player to move arrives first.
        i_win_race = my_dist <= opp_dist if my_turn else my_dist < opp_dist
        if i_win_race and opp_walls == 0:
            return RACE_SCORE + distance_score
        if not i_win_race and my_walls == 0:
            return -RACE_SCORE + distance_score

        # Walls kept in hand: a threat the opponent must respect. When someone is 2 steps
        # or less from the goal there is no time left to use them: a quarter of the value.
        wall_score = WALL_VALUE * (my_walls - opp_walls)
        if my_dist <= 2 or opp_dist <= 2:
            wall_score *= 0.25

        # Victory proximity: bonus when we are 1 or 2 steps from the goal, larger malus
        # when the opponent is (stopping them is urgent)
        urgency_score = {1: 40, 2: 15}.get(my_dist, 0) - {1: 50, 2: 20}.get(opp_dist, 0)

        # Side to move: in a race, the player to move is effectively half a step ahead
        # (with equal distances, whoever moves first arrives first). Without this term the
        # score is biased against us at even depths and in our favour at odd depths.
        tempo_score = TEMPO_BONUS if my_turn else -TEMPO_BONUS

        return distance_score + wall_score + urgency_score + tempo_score

    # =========================================================================
    # Helpers
    # =========================================================================

    def _me_and_opponent(self, state: GameStateQuoridor) -> tuple:
        """Our player object and the opponent's, in this state."""
        me = next(p for p in state.players if p.get_id() == self.get_id())
        opp = next(p for p in state.players if p.get_id() != self.get_id())
        return me, opp

    @staticmethod
    def _state_key(state: GameStateQuoridor) -> tuple:
        """Hashable key identifying a position (player to move, pawns, walls left, walls)."""
        return (
            state.active_player.get_id(),
            frozenset(state.rep.pawn_positions.items()),
            frozenset(state.rep.remaining_walls.items()),
            state.rep.walls,
        )

    @staticmethod
    def _action_key(action) -> tuple:
        """Hashable key identifying an action: (type, destination)."""
        return action.data["type"], tuple(action.data["destination"])

    @staticmethod
    def _bounded_store(table: dict, key, value, limit: int) -> None:
        """Store key -> value, evicting the oldest entry when the table is full."""
        if key not in table and len(table) >= limit:
            table.pop(next(iter(table)))
        table[key] = value
