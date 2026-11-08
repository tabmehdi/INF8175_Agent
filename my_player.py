from collections import deque
from player_quoridor import PlayerQuoridor
from seahorse.game.action import Action
from seahorse.game.stateless_action import StatelessAction
from game_state_quoridor import GameStateQuoridor
from actions_quoridor import Orientation
import time

MAX_DEPTH = 30          # hard ceiling for iterative deepening (practically never reached)
CACHE_LIMIT = 100_000

# --- Time management (the whole game has a 15 min budget per player) ---
TIME_SAFETY = 0.3       # margin for the last node evaluation + process communication overhead
TIME_RESERVE = 20.0     # seconds kept aside for emergencies; only spent when nothing else is left
MIN_MOVES_LEFT = 10     # never assume fewer remaining moves than this (avoids blowing the budget)
MAX_MOVES_LEFT = 40     # never assume more remaining moves than this (avoids starving each move)
MAX_SHARE_PER_MOVE = 0.2  # a single move may never use more than this share of the remaining time
# A deeper iteration is started only if at least this share of its predicted cost fits in
# the time left (a partial iteration is still useful, a tiny fraction of one is not)
PARTIAL_ITERATION_RATIO = 0.4
DEFAULT_GROWTH = 5.0    # predicted cost ratio between two consecutive depths, before it can be measured
MIN_GROWTH = 2.0        # bounds on the measured ratio (very short iterations give noisy measures)
MAX_GROWTH = 10.0

WIN_SCORE = 100_000

# Move ordering: number of killer moves remembered per depth
KILLERS_PER_DEPTH = 2

# Heuristic bonus for the player to move: half a move (one move = 10 points of distance score)
TEMPO_BONUS = 5


# Transposition table flags: what a cached value means relative to the true minimax value.
EXACT = 0         # the cached value is the true value
LOWER_BOUND = 1   # true value >= cached value (search failed high: beta cutoff)
UPPER_BOUND = 2   # true value <= cached value (search failed low: no move beat alpha)


class SearchTimeout(Exception):
    pass

class MyPlayer(PlayerQuoridor):
    """
    Player class for Quoridor game

    V1: DFS 

    Attributes:
        piece_type (str): piece type of the player
    """

    def __init__(self, piece_type: str, goal_row: int=0, name: str = "bob", *args, **kwargs) -> None:
        """
        Initialize the PlayerQuoridor instance.

        Args:
            piece_type (str): Type of the player's game piece
            goal_row (int): The row the player wants to reach
            name (str, optional): Name of the player (default is "bob")
        """
        super().__init__(piece_type, goal_row, name)
        self._transposition_table = {}
        self._preferred_actions = {}
        # Statistics of the last search (depth reached, time used), for analysis only
        self._last_search = {}
        # Search counters of the current turn, for analysis only: positions searched,
        # beta cutoffs, and cutoffs produced by the first action tried (move-ordering quality)
        self._stats = {"nodes": 0, "cutoffs": 0, "first_cutoffs": 0}
        # Move-ordering memory, reset at each turn (see _on_cutoff)
        self._killers = {}   # depth -> [action keys that recently produced a cutoff]
        self._history = {}   # action key -> cutoff score


    def compute_action(self, current_state: GameStateQuoridor, remaining_time: float = 15*60, **kwargs) -> Action:
        """
        Use the minimax algorithm to choose the best action based on the heuristic evaluation of game states.

        Args:
            current_state (GameStateQuoridor): The current game state.

        Returns:
            Action: The best action as determined by minimax.
        """

        start_time = time.monotonic()
        self._stats = {"nodes": 0, "cutoffs": 0, "first_cutoffs": 0}
        self._killers = {}
        self._history = {}

        # The engine's full list is the ground truth: only these actions may be returned.
        # It is expensive (every wall is validated), so it is computed once per turn, here only.
        legal_actions = tuple(current_state.generate_possible_stateless_actions())
        if not legal_actions:
            raise RuntimeError("No legal action available.")
        legal_keys = {self._action_key(a) for a in legal_actions}

        # Search only the pruned candidates (see _candidate_actions), restricted to legal ones
        candidates = tuple(a for a in self._candidate_actions(current_state)
                           if self._action_key(a) in legal_keys)
        actions = self._order_actions(
            current_state,
            candidates if candidates else legal_actions,
            maximizing=True
        )

        # Always keep a legal fallback action
        best_action = actions[0]

        # Only one legal action: no need to think, save the time for later moves
        if len(actions) == 1:
            return best_action

        time_budget = self._compute_time_budget(current_state, remaining_time)
        deadline = start_time + max(0.0, time_budget - TIME_SAFETY)

        root_key = self._state_key(current_state)

        # Score of every root action from the last (possibly partial) iteration.
        # Used to order the root so the most promising actions are searched first,
        # which makes an iteration interrupted by the timer still useful.
        root_scores = {}

        # Durations of the completed iterations, used to predict the cost of the next one
        iteration_times = []

        # Iterative deepening: go deeper until the time budget is exhausted
        for depth in range(1, MAX_DEPTH + 1):

            if depth > 1 and not self._worth_next_iteration(iteration_times, start_time, time_budget):
                break

            iteration_start = time.monotonic()
            ordered_actions = self._order_root_actions(actions, root_scores, best_action)

            best_value = float("-inf")
            iteration_best = None
            alpha = float("-inf")
            beta = float("inf")
            timed_out = False

            for action in ordered_actions:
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
                self._remember_preferred(root_key, self._action_key(best_action))

            if timed_out:
                self._last_search = {"depth": depth - 1, "partial_depth": depth,
                                     "time": time.monotonic() - start_time, "budget": time_budget,
                                     **self._stats}
                break

            iteration_times.append(time.monotonic() - iteration_start)
            self._last_search = {"depth": depth, "partial_depth": None,
                                 "time": time.monotonic() - start_time, "budget": time_budget,
                                 **self._stats}

            # Forced win or loss found: searching deeper cannot change the decision
            if abs(best_value) >= WIN_SCORE:
                break

        return best_action

    def _worth_next_iteration(self, iteration_times: list, start_time: float, time_budget: float) -> bool:
        """
        Decide whether to start one more iterative-deepening iteration.

        The cost of the next iteration is predicted from the last one, multiplied by the
        observed growth factor between the last two iterations (how much more one extra
        ply costs in this position). The next iteration is started if:
          - it should finish within the budget, or
          - at least PARTIAL_ITERATION_RATIO of it can be done: the previous best move is
            searched first, so a partial iteration still confirms it or finds a better one.
        Otherwise the time is saved for later moves (the budget of the next moves is
        recomputed from the remaining time, so unused seconds are not lost).
        """
        if not iteration_times:
            return True
        last = iteration_times[-1]
        if len(iteration_times) >= 2 and iteration_times[-2] > 0:
            growth = iteration_times[-1] / iteration_times[-2]
            growth = max(MIN_GROWTH, min(MAX_GROWTH, growth))
        else:
            growth = DEFAULT_GROWTH
        predicted = last * growth
        time_left = time_budget - (time.monotonic() - start_time)
        return time_left >= PARTIAL_ITERATION_RATIO * predicted

    def _compute_time_budget(self, state: GameStateQuoridor, remaining_time: float) -> float:
        """
        Decide how many seconds to spend on the current move.

        The remaining time (minus a reserve) is split evenly over an estimate of how many
        moves we still have to play. The estimate grows with our distance to the goal and
        with the walls still in play (each opponent wall may lengthen our path, each of our
        walls costs us a turn to place). Critical positions (someone close to the goal)
        get extra time, while quiet opening moves get less.
        """
        me = next(p for p in state.players if p.get_id() == self.get_id())
        opp = next(p for p in state.players if p.get_id() != self.get_id())

        my_dist = state._shortest_path(me) or 0
        opp_dist = state._shortest_path(opp) or 0
        my_walls = state.rep.remaining_walls[me.get_id()]
        opp_walls = state.rep.remaining_walls[opp.get_id()]

        moves_left = my_dist + 2 * opp_walls + my_walls
        moves_left = max(MIN_MOVES_LEFT, min(MAX_MOVES_LEFT, moves_left))

        usable_time = remaining_time - TIME_RESERVE
        if usable_time <= 0:
            # Already in the reserve: play fast with whatever is left
            return max(0.05, remaining_time / (2 * MIN_MOVES_LEFT))

        budget = usable_time / moves_left

        if not state.rep.walls and state.get_step() < 6:
            # Opening: both pawns simply walk forward, deep search brings little
            budget *= 0.5
        elif min(my_dist, opp_dist) <= 4:
            # Endgame race: a mistake here usually decides the game
            budget *= 1.5

        return max(0.05, min(budget, MAX_SHARE_PER_MOVE * remaining_time))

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
        scored = [a for a in actions if self._action_key(a) in root_scores and self._action_key(a) != best_key]
        unscored = [a for a in actions if self._action_key(a) not in root_scores and self._action_key(a) != best_key]
        # sort is stable, so equal scores keep the heuristic order
        scored.sort(key=lambda a: root_scores[self._action_key(a)], reverse=True)
        return tuple([best_action] + scored + unscored)

    def _remember_preferred(self, state_key: tuple, action_key: tuple) -> None:
        """Store the best action found in a state, bounded like the transposition table."""
        if state_key not in self._preferred_actions and len(self._preferred_actions) >= CACHE_LIMIT:
            self._preferred_actions.pop(next(iter(self._preferred_actions)))
        self._preferred_actions[state_key] = action_key

    def _search(self, state: GameStateQuoridor, depth: int, maximizing: bool, alpha: float, beta: float,  deadline: float) -> float:

        # Stop searching if time budget is exceeded
        if time.monotonic() >= deadline:
            raise SearchTimeout()
        self._stats["nodes"] += 1

        if depth == 0 or state.is_done():
            return self._evaluate(state)

        # state key is computed once and reused
        state_key = self._state_key(state)
        cache_key = (state_key, depth, maximizing)

        # A cached bound may answer directly, or at least narrow the alpha-beta window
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

        actions = self._order_actions(
            state,
            self._candidate_actions(state),
            maximizing=maximizing,
            state_key=state_key,
            depth=depth,
        )
        if not actions:
            return self._evaluate(state)

        best_action = None
        if maximizing:
            value = float("-inf")
            for index, action in enumerate(actions):

                if time.monotonic() >= deadline:
                    raise SearchTimeout()

                child = state.apply_action(action)
                child_value = self._search(child, depth - 1, False, alpha, beta, deadline)
                if child_value > value:
                    value = child_value
                    best_action = action
                alpha = max(alpha, value)
                if alpha >= beta:
                    self._on_cutoff(action, depth, index)
                    break
        else:
            value = float("inf")
            for index, action in enumerate(actions):

                if time.monotonic() >= deadline:
                    raise SearchTimeout()

                child = state.apply_action(action)
                child_value = self._search(child, depth - 1, True, alpha, beta, deadline)
                if child_value < value:
                    value = child_value
                    best_action = action
                beta = min(beta, value)
                if alpha >= beta:
                    self._on_cutoff(action, depth, index)
                    break

        if best_action is not None:
            self._remember_preferred(state_key, self._action_key(best_action))

        # A value outside the search window is only a bound, not the true value
        if value <= search_alpha:
            flag = UPPER_BOUND
        elif value >= search_beta:
            flag = LOWER_BOUND
        else:
            flag = EXACT
        self._store_cache(cache_key, (value, flag))
        return value

    def _on_cutoff(self, action, depth: int, index: int) -> None:
        """
        Called when `action` (the index-th action tried) produced an alpha-beta cutoff.
        The action is remembered for move ordering:
          - killer moves: the last KILLERS_PER_DEPTH cutoff actions at this depth, tried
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
            del killers[KILLERS_PER_DEPTH:]
        self._history[key] = self._history.get(key, 0) + depth * depth

    def _candidate_actions(self, state: GameStateQuoridor) -> tuple:
        """
        Actions worth searching for the active player (a pruned version of
        generate_possible_stateless_actions, which validates ~130 walls and is too slow).

        - Every pawn move is kept (engine's _legal_moves, cheap).
        - Walls: a wall can only lengthen the opponent's path if it blocks a step of
          their shortest route, so only the walls blocking one step of that route are
          considered (engine's _candidate_blocking_walls), and each one is validated
          with the engine's own _is_wall_legal.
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
                if state._is_wall_legal(wall):
                    wall_type = "vertical" if wall.orientation == Orientation.VERTICAL else "horizontal"
                    actions.append(StatelessAction({"type": wall_type, "destination": (wall.row, wall.col)}))

        return tuple(actions)

    def _shortest_route(self, state: GameStateQuoridor, player) -> list:
        """
        Cells of one shortest route from the player's pawn to its goal row (pawn included).
        Same BFS as the engine's _shortest_path, but remembers parents to rebuild the route.
        """
        start = state.rep.pawn_positions[player.get_id()]
        goal_row = player.get_goal_row()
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

            for neighbour in state._reachable_neighbours(position):
                if neighbour not in parents:
                    parents[neighbour] = position
                    queue.append(neighbour)

        return [start]  # no route (cannot happen in a legal position)

    def _order_actions(self, state: GameStateQuoridor, actions: tuple,
                       maximizing: bool, state_key: tuple = None, depth: int = None) -> tuple:
        """
        Order likely useful actions before less promising ones (better alpha-beta cutoffs):
          1. the best action previously found in this position (_preferred_actions);
          2. the killer moves of this depth (recent cutoff actions, see _on_cutoff);
          3. pawn moves getting closer to the goal row;
          4. walls, by history score (actions that often produced cutoffs first);
          5. other pawn moves (sideways or backwards, rarely the best).
        """
        active_player = state.active_player
        goal_row = active_player.get_goal_row()
        current_distance = abs(state.rep.pawn_positions[active_player.get_id()][0] - goal_row)
        forward_moves = []
        other_moves = []
        wall_actions = []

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
        # sort is stable: walls with equal history keep their order along the opponent's path
        wall_actions.sort(key=lambda a: self._history.get(self._action_key(a), 0), reverse=True)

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

    def _state_key(self, state: GameStateQuoridor) -> tuple:
        return (
            state.active_player.get_id(),
            frozenset(state.rep.pawn_positions.items()),
            frozenset(state.rep.remaining_walls.items()),
            state.rep.walls,
        )

    def _action_key(self, action) -> tuple:
        return action.data["type"], tuple(action.data["destination"])

    def _store_cache(self, key: tuple, value: tuple) -> None:
        """Store (value, flag) for key, evicting the oldest entry when the table is full."""
        if len(self._transposition_table) >= CACHE_LIMIT:
            self._transposition_table.pop(next(iter(self._transposition_table)))
        self._transposition_table[key] = value

    def _evaluate(self, state: GameStateQuoridor) -> float:
        me = next(p for p in state.players if p.get_id() == self.get_id())
        opp = next(p for p in state.players if p.get_id() != self.get_id())

        my_dist = state._shortest_path(me)
        opp_dist = state._shortest_path(opp)

        if my_dist is None:
            my_dist = 100
        if opp_dist is None:
            opp_dist = 100
        # Terminal states
        if my_dist == 0:
            return WIN_SCORE

        if opp_dist == 0:
            return -WIN_SCORE

        # Distance difference 
        distance_score = 10 * (opp_dist - my_dist)

        # Remaining walls
        my_walls = state.rep.remaining_walls[me.get_id()]
        opp_walls = state.rep.remaining_walls[opp.get_id()]

        wall_score = 2 * (my_walls - opp_walls)

        # Walls less important near end of the game
        if my_dist <= 2 or opp_dist <= 2:
            wall_score *= 0.25

        # Victory proximity
        urgency_score = 0

        if my_dist == 1:
            urgency_score += 40

        elif my_dist == 2:
            urgency_score += 15

        if opp_dist == 1:
            urgency_score -= 50

        elif opp_dist == 2:
            urgency_score -= 20

        # Side to move: in a race, the player to move is effectively half a move ahead
        # (with equal distances, whoever moves first arrives first). Without this term the
        # score is biased against us at even depths and in our favour at odd depths.
        tempo_score = TEMPO_BONUS if state.active_player.get_id() == self.get_id() else -TEMPO_BONUS

        return distance_score + wall_score + urgency_score + tempo_score
