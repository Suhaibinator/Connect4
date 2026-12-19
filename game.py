"""Connect 4 rules, with no user interface (see play.py for the pygame window)."""

from enum import Enum

import numpy as np

ROWS = 6
COLUMNS = 7
CONNECT = 4

EMPTY = 0
PLAYER1 = 1
PLAYER2 = 2

# (row step, column step) for horizontal, vertical and both diagonals.
_DIRECTIONS = ((0, 1), (1, 0), (1, 1), (1, -1))

# Each player's chips are also kept as the bits of one integer ("bitboard"), which
# makes checking for four in a row a handful of bit operations. Bit
# column * _COLUMN_BITS + height is the cell `height` chips up from the bottom of
# `column`. Each column has one spare bit on top, so lines can't wrap into the next column.
_COLUMN_BITS = ROWS + 1
# Bit distance between neighbouring cells: up a column, along a row, and both diagonals.
_SHIFTS = (1, _COLUMN_BITS, _COLUMN_BITS - 1, _COLUMN_BITS + 1)


def _has_four(bits: int) -> bool:
    """Whether a bitboard contains four in a row in any direction."""
    for shift in _SHIFTS:
        pairs = bits & (bits >> shift)  # cells whose neighbour is also set
        if pairs & (pairs >> 2 * shift):  # two such pairs back to back = four in a row
            return True
    return False


class MoveResult(Enum):
    MOVE_MADE = 1
    PLAYER1_WON = 2
    PLAYER2_WON = 3
    INVALID_MOVE = 4
    DRAW = 5


class Game:
    """A game of Connect 4. Player 1 moves first; row 0 is the top of the board."""

    def __init__(self) -> None:
        self.board = np.zeros((ROWS, COLUMNS), dtype=np.int8)
        self.column_heights = [0] * COLUMNS
        self.player1_moves = 0
        self.player2_moves = 0
        self.result: MoveResult | None = None  # set once the game has ended
        self.winning_cells: list[tuple[int, int]] = []
        self.last_move: tuple[int, int] | None = None
        self._bits = [0, 0, 0]  # bitboard per player, indexed by PLAYER1 / PLAYER2

    @property
    def num_moves(self) -> int:
        return self.player1_moves + self.player2_moves

    @property
    def current_player(self) -> int:
        return PLAYER1 if self.player1_moves == self.player2_moves else PLAYER2

    @property
    def is_over(self) -> bool:
        return self.result is not None

    def is_valid_move(self, column: int) -> bool:
        return 0 <= column < COLUMNS and self.column_heights[column] < ROWS

    def valid_moves(self) -> list[int]:
        return [c for c in range(COLUMNS) if self.is_valid_move(c)]

    def would_win(self, column: int, player: int) -> bool:
        """Whether `player` dropping a chip in `column` would complete a line of four."""
        if not self.is_valid_move(column):
            return False
        cell = 1 << (column * _COLUMN_BITS + self.column_heights[column])
        return _has_four(self._bits[player] | cell)

    def winning_moves(self, player: int) -> list[int]:
        """The columns where `player` dropping a chip would complete a line of four."""
        bits, heights = self._bits[player], self.column_heights
        return [
            column
            for column in range(COLUMNS)
            if heights[column] < ROWS and _has_four(bits | 1 << (column * _COLUMN_BITS + heights[column]))
        ]

    def vectorize_board(self) -> np.ndarray:
        """The board as 42 floats, row by row from the top: 0 empty, 1 player 1, 2 player 2."""
        return self.board.astype(np.float32).ravel()

    def play(self, column: int) -> MoveResult:
        """Drop the current player's chip into `column` (0-6).

        A full column returns INVALID_MOVE and leaves the turn unchanged.
        """
        if self.is_over:
            raise RuntimeError("The game is already over")
        if not 0 <= column < COLUMNS:
            raise ValueError(f"Column must be between 0 and {COLUMNS - 1}, got {column}")
        if self.column_heights[column] == ROWS:
            return MoveResult.INVALID_MOVE

        player = self.current_player
        height = self.column_heights[column]
        row = ROWS - 1 - height
        self.board[row, column] = player
        self._bits[player] |= 1 << (column * _COLUMN_BITS + height)
        self.column_heights[column] += 1
        if player == PLAYER1:
            self.player1_moves += 1
        else:
            self.player2_moves += 1
        self.last_move = (row, column)

        if _has_four(self._bits[player]):
            self.winning_cells = self._winning_line(row, column)
            self.result = MoveResult.PLAYER1_WON if player == PLAYER1 else MoveResult.PLAYER2_WON
        elif self.num_moves == ROWS * COLUMNS:
            self.result = MoveResult.DRAW
        return self.result if self.result is not None else MoveResult.MOVE_MADE

    def player1_move(self, column: int) -> MoveResult:
        return self._play_as(PLAYER1, column)

    def player2_move(self, column: int) -> MoveResult:
        return self._play_as(PLAYER2, column)

    def _play_as(self, player: int, column: int) -> MoveResult:
        if self.current_player != player:
            raise RuntimeError(f"It's player {self.current_player}'s turn")
        return self.play(column)

    def _winning_line(self, row: int, column: int) -> list[tuple[int, int]]:
        """The cells of a line of 4+ through (row, column), or [] if there isn't one."""
        player = self.board[row, column]
        for dr, dc in _DIRECTIONS:
            line = [(row, column)]
            for sign in (1, -1):
                r, c = row + dr * sign, column + dc * sign
                while 0 <= r < ROWS and 0 <= c < COLUMNS and self.board[r, c] == player:
                    line.append((r, c))
                    r, c = r + dr * sign, c + dc * sign
            if len(line) >= CONNECT:
                return line
        return []


if __name__ == "__main__":
    from play import main

    main()
