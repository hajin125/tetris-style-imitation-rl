"""Park–Miller RNG and the v19 7-bag queue (six RNG draws per shuffle)."""
import math
from .pieces import PieceType


class TetrIORNG:
    def __init__(self, seed):
        self.seed = int(seed) % 2147483647
        if self.seed <= 0:
            self.seed += 2147483646

    def next(self):
        self.seed = (self.seed * 16807) % 2147483647
        return self.seed

    def next_float(self):
        return (self.next() - 1) / 2147483646.0

    def shuffle(self, arr):
        arr = list(arr)
        for i in range(len(arr) - 1, 0, -1):
            j = math.floor(self.next_float() * (i + 1))
            arr[i], arr[j] = arr[j], arr[i]
        return arr


class BagGenerator:
    ALL_PIECES = [PieceType.Z, PieceType.L, PieceType.O, PieceType.S,
                  PieceType.I, PieceType.J, PieceType.T]

    def __init__(self, seed, no_szo=False):
        self.rng = TetrIORNG(seed)
        self.queue = []
        self.bag_count = 0
        self._refill_bag()
        # The client rotates the first bag; it does not reshuffle it.
        if no_szo:
            while self.queue[0] in (PieceType.S, PieceType.Z, PieceType.O):
                self.queue.append(self.queue.pop(0))

    def _refill_bag(self):
        self.queue.extend(self.rng.shuffle(self.ALL_PIECES))
        self.bag_count += 1

    def next_piece(self):
        while len(self.queue) < 14:
            self._refill_bag()
        return self.queue.pop(0)

    def peek_next(self, count=5):
        if count < 0:
            raise ValueError('count must be nonnegative')
        while len(self.queue) < count:
            self._refill_bag()
        return self.queue[:count]
