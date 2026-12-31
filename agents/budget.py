from time import perf_counter

DEFAULT_SIMULATIONS = 200


class Budget:
    """Search limit: a number of simulations OR a time in seconds.

    Time is only checked between simulations, so a search can last slightly
    longer than its limit. At least one simulation is always allowed, so
    that there is always a move to play.
    """

    def __init__(self, n_simulations=None, time_limit=None):
        if n_simulations is not None and time_limit is not None:
            raise ValueError("give n_simulations or time_limit, not both")
        if n_simulations is None and time_limit is None:
            n_simulations = DEFAULT_SIMULATIONS
        if n_simulations is not None and n_simulations < 1:
            raise ValueError("n_simulations must be at least 1")
        if time_limit is not None and time_limit <= 0:
            raise ValueError("time_limit must be positive")
        self.n_simulations = n_simulations
        self.time_limit = time_limit
        self.start()

    def start(self):
        """Call this first in every search."""
        self.simulations = 0
        self._start_time = perf_counter()

    def elapsed(self):
        return perf_counter() - self._start_time

    def next_simulation(self):
        """Count one more simulation and return True, or return False if the
        budget is used up.
        """
        if self.simulations > 0:
            if self.n_simulations is not None:
                if self.simulations >= self.n_simulations:
                    return False
            elif self.elapsed() >= self.time_limit:
                return False
        self.simulations += 1
        return True
